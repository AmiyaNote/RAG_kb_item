import logging
from typing import Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pymilvus import DataType

from src.config.db.milvus_config import milvus_config
from src.config.vo.lm_config import lm_config
from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import Chunk, ImportGraphState
from src.observation.exceptions import StateFieldError
from src.observation.logger import setup_logging
from src.providers.embedding_provider import generate_embeddings
from src.repositories.milvus_repo import escape_milvus_string, get_milvus_client


class NodeItemNameRecognition(BaseNode):
    name: str = "node_item_name_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        file_title, chunks = self._step_1_get_inputs(state)
        self.logger.info(
            "node=%s action=start file_title=%s chunk_count=%s chunk_k=%s chunk_size=%s",
            self.name,
            file_title,
            len(chunks) if chunks else 0,
            getattr(self.config, "item_name_chunk_k", None),
            getattr(self.config, "item_name_chunk_size", None),
        )
        context = self._step_2_build_context(chunks)
        item_name = self._step_3_call_llm(file_title, context)
        self._step_4_update_chunks(state, chunks, item_name)
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)
        save_metrics = self._step_6_save_to_milvus(file_title, item_name, dense_vector, sparse_vector)
        self.logger.info(
            "node=%s action=done file_title=%s item_name=%s milvus_insert_count=%s milvus_deleted_count=%s",
            self.name,
            file_title,
            item_name,
            save_metrics.get("insert_count"),
            save_metrics.get("deleted_count"),
        )
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, List[Chunk]]:
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)
        chunks: List[Chunk] = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)
        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)
        return file_title, chunks

    def _step_2_build_context(self, chunks: List[Chunk]) -> str:
        parts: List[str] = []
        total_chars = 0
        for chunk in chunks[: self.config.item_name_chunk_k]:
            title = chunk.get("title", "").strip()
            content = chunk.get("content", "").strip()
            if not content:
                continue
            block = f"{title}\n{content}" if title else content
            total_chars += len(block)
            if total_chars > self.config.item_name_chunk_size:
                break
            parts.append(block)
        return "\n\n".join(parts)

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        prompt = f"""你是一个严谨的商品型号识别助手。
请根据“文件标题”和“内容片段”识别出商品/产品的标准型号名称，只输出型号名称本身，不要输出任何多余内容。

文件标题：{file_title}

内容片段：
{context}
"""
        client = ChatOpenAI(
            model=lm_config.llm_model,
            temperature=0,
            api_key=lm_config.api_key,
            base_url=lm_config.base_url,
        )
        messages = [SystemMessage(content="只输出型号名称"), HumanMessage(content=prompt)]
        res = client.invoke(messages)
        item_name = (res.content or "").strip()
        if not item_name:
            item_name = file_title
        return item_name

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: List[Chunk], item_name: str) -> None:
        state["item_name"] = item_name
        for c in chunks:
            c["item_name"] = item_name

    def _step_5_generate_vectors(self, item_name: str):
        vectors = generate_embeddings([item_name])
        return vectors["dense"][0], vectors["sparse"][0]

    def _step_6_save_to_milvus(self, file_title: str, item_name: str, dense_vector, sparse_vector) -> Dict[str, int | None]:
        metrics: Dict[str, int | None] = {"insert_count": None, "deleted_count": None}
        try:
            milvus_client = get_milvus_client()
            if not milvus_client:
                self.logger.warning("无法获取 Milvus 客户端（连接失败），跳过数据保存")
                return metrics

            collection_name = milvus_config.item_name_collection
            if not milvus_client.has_collection(collection_name):
                self._create_item_name_collection(collection_name, milvus_client)

            safe_item_name = escape_milvus_string(item_name)
            filter_expr = f'item_name==\"{safe_item_name}\"'
            delete_res = milvus_client.delete(collection_name=collection_name, filter=filter_expr)
            deleted_count = None
            if isinstance(delete_res, int):
                deleted_count = delete_res
            elif isinstance(delete_res, dict):
                for key in ("delete_count", "deleted_count", "count"):
                    if key in delete_res and isinstance(delete_res.get(key), int):
                        deleted_count = int(delete_res[key])
                        break
            metrics["deleted_count"] = deleted_count
            self.logger.info(
                "node=%s action=milvus_delete collection=%s file_title=%s item_name=%s deleted_count=%s",
                self.name,
                collection_name,
                file_title,
                item_name,
                deleted_count,
            )

            data = {
                "file_title": file_title,
                "item_name": item_name,
                "dense_vector": dense_vector,
                "sparse_vector": sparse_vector,
            }
            insert_res = milvus_client.insert(collection_name=collection_name, data=[data])
            insert_count = 1
            if isinstance(insert_res, dict):
                for key in ("insert_count", "count", "num_inserted"):
                    if key in insert_res and isinstance(insert_res.get(key), int):
                        insert_count = int(insert_res[key])
                        break
            metrics["insert_count"] = insert_count
            self.logger.info(
                "node=%s action=milvus_insert collection=%s file_title=%s item_name=%s insert_count=%s",
                self.name,
                collection_name,
                file_title,
                item_name,
                insert_count,
            )
            return metrics
        except Exception as e:
            self.logger.warning(f"【数据存入Milvus失败】，原因：{str(e)}", exc_info=True)
            return metrics

    def _create_item_name_collection(self, collection_name, milvus_client):
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)

        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_inverted_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
        )

        milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)



