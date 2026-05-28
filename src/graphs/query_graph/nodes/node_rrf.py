from typing import Any, Dict, List, Tuple

from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.state import QueryGraphState
from src.utils.json_utils import serialize_json


class NodeRrf(NodeBase):
    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        embedding_search_list = [
            doc.get("entity") for doc in (state.get("embedding_chunks") or []) if isinstance(doc, dict)
        ]
        hyde_embedding_search_list = [
            doc.get("entity") for doc in (state.get("hyde_embedding_chunks") or []) if isinstance(doc, dict)
        ]

        rrf_inputs = [
            (embedding_search_list, 1.0),
            (hyde_embedding_search_list, 1.0),
        ]

        rrf_merge_results = self._rrf_merge(rrf_inputs)
        rrf_chunks = [doc for doc, _ in rrf_merge_results]
        state["rrf_chunks"] = rrf_chunks
        self.logger.info(
            "node=%s action=rrf_merge embedding_count=%s hyde_count=%s out_count=%s",
            self.name,
            len(embedding_search_list),
            len(hyde_embedding_search_list),
            len(rrf_chunks),
        )

        return state

    def _rrf_merge(self, rrf_inputs, k: int = 60, max_results: int = None) -> List[Tuple[Dict[str, Any], float]]:
        chunk_scores = {}
        chunk_data = {}

        for rrf_input, weight in rrf_inputs:
            for rank, doc in enumerate(rrf_input, start=1):
                chunk_id = doc.get("chunk_id")
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
                chunk_data.setdefault(chunk_id, doc)

        unsorted_results = [(chunk_data[cid], score) for cid, score in chunk_scores.items()]
        sorted_results = sorted(unsorted_results, key=lambda x: x[1], reverse=True)
        return sorted_results[:max_results] if max_results else sorted_results


if __name__ == "__main__":
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#3"}},
        ],
    }

    node_rrf = NodeRrf()
    result = node_rrf(mock_state)
