# processor/import_processor/nodes/node_bge_embedding.py

import json
from typing import List, Dict

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState, Chunk
from utils.embedding_utils import generate_embeddings


class NodeBGEEmbedding(BaseNode):
    name: str = "node_bge_embedding"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        LangGraph核心节点：BGE-M3文本向量化处理
        """
        chunks = self._step_1_validate_input(state)

        output_data = self._step_2_generate_embeddings(chunks)

        state['chunks'] = output_data
        return state

    def _step_1_validate_input(self, state: ImportGraphState) -> List[Dict]:

        chunks = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return chunks

    def _step_2_generate_embeddings(self, chunks: List[Chunk]) -> List[Chunk]:
        """批量为 chunk 生成 BGE-M3 稠密+稀疏双向量，item_name 作为文本前缀增强语义"""

        output_data : List[Chunk] = []
        batch_size = 5

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # input_text = item_name + content 。拼接成模型输入文本
            # 列表
            input_texts = [
                f"{doc['item_name']}\n{doc['content']}" if doc.get("item_name") else doc["content"]
                for doc in batch
            ]

            # 批量生成稠密+稀疏向量  ，列表
            docs_embeddings = generate_embeddings(input_texts)

            # 向量回填到原 chunk
            for j, doc in enumerate(batch):
                item = doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item)

            self.logger.info(f"【Chunks切片向量化】第 {i + 1}-{min(i + len(batch), len(chunks))} 项向量生成完成")

        self.logger.info(f"【Chunks切片向量化】全部向量生成完成：{len(chunks)} 个")
        return output_data
        '''
        原先代码：
            input_texts = []
            for doc in batch_texts:
                item_name = doc["item_name"]
                content = doc["content"]
                input_texts.append(f"{item_name}\n{content}" if item_name else content)
        '''


