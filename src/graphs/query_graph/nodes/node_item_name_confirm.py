import json
from typing import Dict, List, Tuple

from src.config.db.milvus_config import milvus_config
from src.config.vo.lm_config import lm_config
from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.prompt.item_name_confirm import (
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT,
    ITEM_NAME_EXTRACT_TEMPLATE,
)
from src.graphs.query_graph.state import QueryGraphState
from src.providers.embedding_provider import generate_embeddings
from src.repositories.milvus_repo import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)
from src.repositories.mongo_repo import (
    get_recent_messages,
    save_chat_message,
    update_message_item_names,
)


class NodeItemNameConfirm(NodeBase):
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        session_id, original_query = self._step_1_validate_param(state)

        history = get_recent_messages(session_id)
        self.logger.info(
            "node=%s action=mongo_read_history session_id=%s history_count=%s",
            self.name,
            session_id,
            len(history) if history else 0,
        )

        message_id = save_chat_message(session_id, "user", original_query)
        self.logger.info(
            "node=%s action=mongo_write_message session_id=%s role=%s count=%s message_id=%s",
            self.name,
            session_id,
            "user",
            1,
            message_id,
        )

        extract_res = self._step_4_extract_info(original_query, history)
        item_names = extract_res.get("item_names")
        rewritten_query = extract_res.get("rewritten_query", original_query)

        state["history"] = history
        state["rewritten_query"] = rewritten_query

        align_result = {}
        if len(item_names) > 0:
            query_results = self._step_5_vectorize_and_query(item_names)
            align_result = self._step_6_align_item_names(query_results)
        else:
            self.logger.info("node=%s action=skip reason=no_item_names session_id=%s", self.name, session_id)

        state = self._step_7_check_confirmation(state, align_result, history)
        self._step_8_write_history(state, session_id, rewritten_query, message_id)

        return state

    def _step_1_validate_param(self, state: QueryGraphState) -> Tuple[str, str]:
        session_id = state.get("session_id")
        if not session_id:
            raise ValueError("核心参数session_id缺失")

        original_query = state.get("original_query")
        if not original_query:
            raise ValueError("核心参数original_query缺失")

        return session_id, original_query

    def _step_4_extract_info(self, query, history) -> Dict[str, List[str]]:
        try:
            from langchain.messages import HumanMessage, SystemMessage  # type: ignore
            from langchain_openai import ChatOpenAI  # type: ignore

            chat_model = ChatOpenAI(
                model=lm_config.llm_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                model_kwargs={"response_format": {"type": "json_object"}},
            )
            history_text = ""
            for msg in history:
                role = msg.get("role")
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text=history_text,
                query=query,
            )

            messages = [
                SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]

            response = chat_model.invoke(messages)
            content = response.content
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            result = json.loads(content)
            if "item_names" not in result:
                result["item_names"] = []
            if "rewritten_query" not in result:
                result["rewritten_query"] = query

            result["item_names"] = [
                name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")
                for name in result["item_names"]
            ]
            self.logger.info(
                "node=%s action=extract_item_names item_name_count=%s rewritten_query_len=%s",
                self.name,
                len(result["item_names"]),
                len(result["rewritten_query"] or ""),
            )

            return result

        except Exception as e:
            self.logger.error(f"大模型调用异常：{e}")
            return {"item_names": [], "rewritten_query": query}

    def _step_5_vectorize_and_query(self, item_names) -> List[Dict]:
        results = []
        client = get_milvus_client()

        if not client:
            self.logger.error("连接 Milvus 失败")
            return results

        collection_name = milvus_config.item_name_collection
        embeddings = generate_embeddings(item_names)
        dense_vectors = embeddings.get("dense")
        sparse_vectors = embeddings.get("sparse")

        for i in range(len(item_names)):
            try:
                dense_vector = dense_vectors[i]
                sparse_vector = sparse_vectors[i]

                reqs = create_hybrid_search_requests(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=5,
                )

                search_res = hybrid_search(
                    client=client,
                    collection_name=collection_name,
                    reqs=reqs,
                    ranker_weights=(0.8, 0.2),
                    limit=5,
                    norm_score=True,
                    output_fields=["item_name"],
                )

                matches = []
                if search_res and len(search_res) > 0:
                    for hit in search_res[0]:
                        matches.append(
                            {
                                "item_name": hit.get("entity", {}).get("item_name"),
                                "score": hit.get("distance"),
                            }
                        )

                results.append(
                    {
                        "extracted_name": item_names[i],
                        "matches": matches,
                    }
                )

            except Exception as e:
                self.logger.error(f"查询商品名 '{item_names[i]}' 时出错: {e}")

        self.logger.info(f"获得Milvus,Top5匹配结果: {results}")
        return results

    def _step_6_align_item_names(self, query_results) -> dict:
        confirmed_item_names = set()
        options = set()

        for res in query_results:
            matches = res.get("matches", []) or []
            if not matches:
                continue

            high = [m for m in matches if m.get("score", 0) > 0.85]
            mid = [m for m in matches if 0.6 <= m.get("score", 0) <= 0.85]

            if len(high) > 0:
                for m in high:
                    confirmed_item_names.add(m.get("item_name"))
                continue

            if len(mid) > 0:
                for m in mid[:3]:
                    options.add(m.get("item_name"))

        return {
            "confirmed_item_names": list(confirmed_item_names),
            "options": list(options),
        }

    def _step_7_check_confirmation(self, state, align_result, history):
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])

        if confirmed:
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):
                    mid = msg.get("_id")
                    if mid:
                        ids_to_update.append(str(mid))

            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)
                self.logger.info(
                    "node=%s action=mongo_update_item_names update_message_count=%s confirmed_item_name_count=%s",
                    self.name,
                    len(ids_to_update),
                    len(confirmed),
                )

            state["item_names"] = confirmed
            return state

        if options:
            options_str = "、".join(options)
            answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            state["answer"] = answer
            state["item_names"] = []
            return state

        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        write_count = 0
        # NOTE:
        # - 本节点可能会提前产出 `state["answer"]`（如：未命中商品/需要用户确认型号）。
        # - assistant 的最终落库统一由 `node_answer_output` 负责，避免重复写入（history 出现 2 条相同回复）。
        save_chat_message(
            session_id=session_id,
            role="user",
            text=state["original_query"],
            rewritten_query=rewritten_query,
            item_names=state.get("item_names", []),
            message_id=message_id,
        )
        write_count += 1

        self.logger.info(
            "node=%s action=mongo_write_message session_id=%s count=%s assistant_written=%s",
            self.name,
            session_id,
            write_count,
            0,
        )

        return state


if __name__ == "__main__":
    from src.observation.logger import setup_logging
    from bson import json_util  # type: ignore

    setup_logging()
    init_state = {
        "original_query": "介绍一下HUAWEI的产品？",
        "session_id": "test_session_003",
    }

    node_item_name_confirm = NodeItemNameConfirm()
    result = node_item_name_confirm(init_state)
    json_state = json_util.dumps(result, ensure_ascii=False, indent=4)
    print(json_state)
