from typing import Dict, List

from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import Chunk, ImportGraphState
from src.observation.exceptions import StateFieldError
from src.providers.embedding_provider import generate_embeddings


class NodeBGEEmbedding(BaseNode):
    name: str = "node_bge_embedding"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        chunks = self._step_1_validate_input(state)
        output_data = self._step_2_generate_embeddings(chunks)
        state["chunks"] = output_data
        return state

    def _step_1_validate_input(self, state: ImportGraphState) -> List[Dict]:
        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return chunks

    def _step_2_generate_embeddings(self, chunks: List[Chunk]) -> List[Chunk]:
        output_data: List[Chunk] = []
        batch_size = 5

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            input_texts = [
                f"{doc['item_name']}\n{doc['content']}" if doc.get("item_name") else doc["content"]
                for doc in batch
            ]

            docs_embeddings = generate_embeddings(input_texts)

            for j, doc in enumerate(batch):
                item = doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item)

            self.logger.info(
                f"【Chunks切片向量化】第 {i + 1}-{min(i + len(batch), len(chunks))} 项向量生成完成"
            )

        self.logger.info(f"【Chunks切片向量化】全部向量生成完成：{len(chunks)} 个")
        return output_data

