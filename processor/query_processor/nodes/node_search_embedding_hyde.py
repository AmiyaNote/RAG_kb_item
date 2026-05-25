# processor/query_processor/nodes/node_search_embedding_hyde.py
import json

from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from utils.task_utils import add_done_task


class NodeSearchEmbeddingHyde(NodeBase):
    """
    HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    解决语义稀疏问题，语义稀疏的本质：用户说的话太少，向量模型"猜不准"真实意图。
    HyDE的核心在于：利用LLM生成一个“虚构但相关”的文档，用该文档的向量去检索真实的文档，
    从而缓解短查询（Query）与长文档（Document）在语义空间不匹配的问题。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:

        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        try:

            hyde_doc = self._step_1_create_hyde_doc(rewritten_query)

            res = self._step_2_search_embedding_hyde(
                rewritten_query=rewritten_query,
                hyde_doc=hyde_doc,
                item_names=item_names
            )
            add_done_task(state.get("session_id"), self.name, state.get("is_stream"))
            return {
                "hyde_embedding_chunks": res,
                "hyde_doc": hyde_doc,
            }

        except Exception as e:
            self.logger.exception(f"假设性文档向量搜索失败: {e}")
            return {}

    def _step_1_create_hyde_doc(self, rewritten_query: str) -> str:

        self.logger.info("开始生成假设性文档")

        try:
            llm = get_llm_client()
            hyde_prompt = HYDE_PROMPT.format(rewritten_query=rewritten_query)
            hyde_doc = llm.invoke(hyde_prompt).content
            return hyde_doc

        except Exception as e:
            self.self.logger.exception(f"生成假设文档失败: {e}")
            raise e

    def _step_2_search_embedding_hyde(
            self,
            rewritten_query: str,
            hyde_doc: str,
            item_names=None
    ):

        try:
            combined_text = rewritten_query + " " + hyde_doc

            embeddings = generate_embeddings([combined_text])
            dense_vec = embeddings.get("dense")[0]
            sparse_vec = embeddings.get("sparse")[0]

            # 处理 item_names 中的引号，防止注入或语法错误
            expr = None
            if item_names:
                expr = f'item_name in {item_names}'
                self.logger.info(f"过滤条件: {expr}")
            else:
                self.logger.info("未指定商品名过滤，将全库检索")

            reqs = create_hybrid_search_requests(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                expr=expr,
                limit=5  # 底层检索返回数量（后续会再过滤为5，预留更多结果做重排序）
            )

            self.logger.info("假设文档向量，开始执行 Milvus 混合检索...")
            client = get_milvus_client()
            res = hybrid_search(
                client=client,
                collection_name=milvus_config.chunks_collection,
                reqs=reqs,
                ranker_weights=(0.8, 0.2),
                output_fields=["chunk_id", "content", "item_name"],
            )

            return res[0] if res else []

        except Exception as e:
            self.logger.error(f"假设文档 检索过程发生异常: {e}")
            raise e
