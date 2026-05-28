import json

from src.config.db.milvus_config import milvus_config
from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.prompt.search_embedding_hyde import HYDE_PROMPT
from src.graphs.query_graph.state import QueryGraphState
from src.providers.embedding_provider import generate_embeddings
from src.providers.llm_provider import get_llm_client
from src.repositories.milvus_repo import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)


class NodeSearchEmbeddingHyde(NodeBase):
    name: str = "node_search_embedding_hyde"
    degrade_on_error: bool = True
    default_patch = {"hyde_embedding_chunks": [], "hyde_doc": ""}

    def process(self, state: QueryGraphState) -> QueryGraphState:
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")

        hyde_doc = self._step_1_create_hyde_doc(rewritten_query)
        self.logger.info(
            "node=%s action=hyde_created rewritten_query_len=%s hyde_doc_len=%s has_item_names=%s",
            self.name,
            len(rewritten_query or ""),
            len(hyde_doc or ""),
            bool(item_names),
        )

        res = self._step_2_search_embedding_hyde(
            rewritten_query=rewritten_query,
            hyde_doc=hyde_doc,
            item_names=item_names,
        )
        self.logger.info(
            "node=%s action=milvus_search collection=%s result_count=%s",
            self.name,
            milvus_config.chunks_collection,
            len(res) if res else 0,
        )
        return {"hyde_embedding_chunks": res, "hyde_doc": hyde_doc}

    def _step_1_create_hyde_doc(self, rewritten_query: str) -> str:
        llm = get_llm_client()
        hyde_prompt = HYDE_PROMPT.format(rewritten_query=rewritten_query)
        hyde_doc = llm.invoke(hyde_prompt).content
        return hyde_doc

    def _step_2_search_embedding_hyde(self, rewritten_query: str, hyde_doc: str, item_names=None):
        combined_text = rewritten_query + " " + hyde_doc
        embeddings = generate_embeddings([combined_text])
        dense_vec = embeddings.get("dense")[0]
        sparse_vec = embeddings.get("sparse")[0]

        expr = None
        if item_names:
            expr = f"item_name in {item_names}"

        reqs = create_hybrid_search_requests(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            expr=expr,
            limit=5,
        )

        client = get_milvus_client()
        res = hybrid_search(
            client=client,
            collection_name=milvus_config.chunks_collection,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            output_fields=["chunk_id", "content", "item_name"],
        )

        return res[0] if res else []
