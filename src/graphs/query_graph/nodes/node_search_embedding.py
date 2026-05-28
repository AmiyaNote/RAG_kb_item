from src.config.db.milvus_config import milvus_config
from src.graphs.query_graph.basenode import NodeBase, T
from src.graphs.query_graph.state import QueryGraphState
from src.providers.embedding_provider import generate_embeddings
from src.repositories.milvus_repo import create_hybrid_search_requests, get_milvus_client, hybrid_search


class NodeSearchEmbedding(NodeBase):
    name: str = "node_search_embedding"
    degrade_on_error: bool = True
    default_patch = {"embedding_chunks": []}

    def process(self, state: QueryGraphState) -> QueryGraphState:
        query = state.get("rewritten_query")
        item_names = state.get("item_names")
        self.logger.info(
            "node=%s action=start query_len=%s has_item_names=%s limit=%s",
            self.name,
            len(query or ""),
            bool(item_names),
            milvus_config.search_limit,
        )

        embeddings = generate_embeddings([query])
        dense_vector = embeddings["dense"][0]
        sparse_vector = embeddings["sparse"][0]

        expr = None
        if item_names:
            safe = item_names[0].replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")
            expr = f'item_name == "{safe}"'

        reqs = create_hybrid_search_requests(dense_vector, sparse_vector, expr=expr, limit=milvus_config.search_limit)
        client = get_milvus_client()
        res = hybrid_search(
            client=client,
            collection_name=milvus_config.chunks_collection,
            reqs=reqs,
            limit=milvus_config.search_limit,
            output_fields=["content", "title", "parent_title", "file_title", "item_name", "chunk_id"],
        )

        chunks = res[0] if res else []
        self.logger.info(
            "node=%s action=milvus_search collection=%s result_count=%s expr=%s",
            self.name,
            milvus_config.chunks_collection,
            len(chunks),
            expr,
        )
        return {"embedding_chunks": chunks}

