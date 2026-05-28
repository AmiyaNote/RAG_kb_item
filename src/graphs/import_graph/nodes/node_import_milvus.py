import logging
from typing import Any, Dict, List

from src.config.db.milvus_config import milvus_config
from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import Chunk, ImportGraphState
from src.observation.exceptions import MilvusError, StateFieldError
from src.repositories.milvus_repo import (
    clear_chunks_by_file_title,
    ensure_chunks_collection,
    get_milvus_client,
    insert_chunks,
)

logger = logging.getLogger(__name__)


class NodeImportMilvus(BaseNode):
    name: str = "node_import_milvus"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        chunks, vector_dimension = self._step_1_check_input(state)
        file_title = chunks[0].get("file_title") if chunks else None
        logger.info(
            "node=%s action=start file_title=%s chunk_count=%s vector_dim=%s collection=%s",
            self.name,
            file_title,
            len(chunks) if chunks else 0,
            vector_dimension,
            milvus_config.chunks_collection,
        )
        client = self._step_2_prepare_collection(vector_dimension)
        deleted_count = self._step_3_clean_old_data(client, chunks)
        inserted_chunks = self._step_4_insert_chunks(client, chunks)
        logger.info(
            "node=%s action=milvus_insert collection=%s file_title=%s insert_count=%s deleted_count=%s",
            self.name,
            milvus_config.chunks_collection,
            file_title,
            len(inserted_chunks) if inserted_chunks else 0,
            deleted_count,
        )
        state["chunks"] = inserted_chunks
        return state

    def _step_1_check_input(self, state: ImportGraphState) -> tuple[List[Chunk], int]:
        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        dense_vector = chunks[0].get("dense_vector") if isinstance(chunks[0], dict) else None
        if not dense_vector:
            raise StateFieldError(field_name="dense_vector", message="dense_vector不能为空", expected_type=list)

        vector_dimension = len(dense_vector)
        return chunks, vector_dimension

    def _step_2_prepare_collection(self, vector_dimension: int):
        try:
            client = get_milvus_client()
            ensure_chunks_collection(client=client, vector_dimension=vector_dimension, collection_name=milvus_config.chunks_collection)
            return client
        except Exception as e:
            raise MilvusError(message=f"Milvus集合准备失败: {e}") from e

    def _step_3_clean_old_data(self, client, chunks: List[Chunk]) -> int | None:
        file_title = chunks[0].get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="file_title不能为空", expected_type=str)

        deleted_res = clear_chunks_by_file_title(
            client=client,
            file_title=file_title,
            collection_name=milvus_config.chunks_collection,
        )

        deleted_count: int | None = None
        if isinstance(deleted_res, int):
            deleted_count = deleted_res
        elif isinstance(deleted_res, dict):
            for key in ("delete_count", "deleted_count", "count"):
                if key in deleted_res and isinstance(deleted_res.get(key), int):
                    deleted_count = int(deleted_res[key])
                    break

        logger.info(
            "node=%s action=milvus_delete collection=%s file_title=%s deleted_count=%s",
            self.name,
            milvus_config.chunks_collection,
            file_title,
            deleted_count,
        )
        return deleted_count

    def _step_4_insert_chunks(self, client, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            return insert_chunks(client=client, chunks=chunks, collection_name=milvus_config.chunks_collection)
        except Exception as e:
            raise MilvusError(message=f"Milvus批量插入失败: {e}") from e

