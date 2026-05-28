from typing import Any, Dict, List

from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.state import QueryGraphState
from src.providers.reranker_provider import rerank_documents

RERANK_MAX_TOPK: int = 10
RERANK_MIN_TOPK: int = 3
RERANK_GAP_ABS: float = 0.5
RERANK_GAP_RATIO: float = 0.25


class NodeRerank(NodeBase):
    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        merged_multi_docs: List[Dict[str, Any]] = self._step_1_merge_multi_source_docs(state)
        self.logger.info(
            "node=%s action=merge_docs local_count=%s web_count=%s merged_count=%s",
            self.name,
            len(state.get("rrf_chunks") or []),
            len(state.get("web_search_docs") or []),
            len(merged_multi_docs),
        )
        reranked_docs: List[Dict[str, Any]] = self._step_2_rerank_merged_docs(state, merged_multi_docs)
        cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)
        self.logger.info(
            "node=%s action=rerank_cutoff reranked_count=%s out_count=%s",
            self.name,
            len(reranked_docs) if reranked_docs else 0,
            len(cutoff_docs) if cutoff_docs else 0,
        )
        state["reranked_docs"] = cutoff_docs
        return state

    def _step_1_merge_multi_source_docs(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        final_docs = []

        for rrf_doc in state.get("rrf_chunks") or []:
            format_rrf_doc = {
                "content": rrf_doc.get("content"),
                "title": rrf_doc.get("title"),
                "chunk_id": rrf_doc.get("chunk_id"),
                "url": None,
                "source": "local",
            }
            final_docs.append(format_rrf_doc)

        for web_doc in state.get("web_search_docs") or []:
            format_web_doc = {
                "content": web_doc.get("snippet"),
                "title": web_doc.get("title"),
                "chunk_id": None,
                "url": web_doc.get("url"),
                "source": "web",
            }
            final_docs.append(format_web_doc)

        return final_docs

    def _step_2_rerank_merged_docs(self, state: QueryGraphState, merged_multi_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            user_query = state.get("rewritten_query")
            contents = [doc.get("content") for doc in merged_multi_docs]
            rerank_scores = rerank_documents(user_query, contents)

            scored_docs = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_scores)]
            sorted_score_docs = sorted(scored_docs, key=lambda x: x["score"], reverse=True)
            return sorted_score_docs

        except Exception as e:
            self.logger.error(f"Rerank 重排序失败: {str(e)}")
            return [{**merged_multi_docs, "score": None}]

    def _step_3_cliff_cutoff(self, ranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not ranked_docs:
            return []

        upper_bound = min(RERANK_MAX_TOPK, len(ranked_docs))
        lower_bound = min(RERANK_MIN_TOPK, upper_bound)
        cutoff_pos = upper_bound

        for idx in range(lower_bound - 1, upper_bound - 1):
            current_score = ranked_docs[idx].get("score")
            next_score = ranked_docs[idx + 1].get("score")

            if current_score is None or next_score is None:
                continue

            abs_gap = current_score - next_score
            rel_gap = abs_gap / (abs(current_score) + 1e-6)

            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1
                self.logger.debug(f"断崖检测: 位置 {idx + 1}, abs_gap={abs_gap:.4f}, rel_gap={rel_gap:.4f}")
                break

        return ranked_docs[:cutoff_pos]
