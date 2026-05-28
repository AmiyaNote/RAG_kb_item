import logging
import re
from typing import Dict, List, Tuple

from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.prompt.answer_prompt import ANSWER_PROMPT
from src.graphs.query_graph.state import QueryGraphState
from src.observation.logger import setup_logging
from src.observation.task_tracker import (
    TASK_STATUS_COMPLETED,
    set_task_result,
    update_task_status,
)
from src.providers.llm_provider import get_llm_client
from src.repositories.mongo_repo import save_chat_message
from src.utils.sse import SSEEvent, push_to_session

MAX_CONTEXT_CHARS = 2000


class NodeAnswerOutput(NodeBase):
    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        answer_exists = self._step_1_check_answer(state)

        if not answer_exists:
            prompt = self._step_2_construct_prompt(state)
            state["prompt"] = prompt
            self._step_3_generate_response(state, prompt)

        reranked_count = len(state.get("reranked_docs") or [])
        image_urls = self._extract_images_from_docs(state.get("reranked_docs") or [])
        self.logger.info(
            "node=%s action=prepare_output session_id=%s is_stream=%s reranked_docs_count=%s image_count=%s answer_len=%s",
            self.name,
            state.get("session_id"),
            bool(state.get("is_stream")),
            reranked_count,
            len(image_urls),
            len((state.get("answer") or "").strip()),
        )

        if state.get("answer"):
            self._step_4_write_history(state, image_urls=image_urls)

        if state.get("is_stream"):
            push_to_session(
                state["session_id"],
                SSEEvent.FINAL,
                {"answer": state["answer"], "status": "completed", "image_urls": image_urls},
            )

        return state

    def _step_1_check_answer(self, state) -> bool:
        answer = state.get("answer")
        is_stream = state.get("is_stream")
        if answer:
            if is_stream:
                push_to_session(state["session_id"], SSEEvent.DELTA, {"delta": answer})
            else:
                set_task_result(state["session_id"], "answer", answer)
            return True
        return False

    def _step_2_construct_prompt(self, state: QueryGraphState) -> str:
        char_budget = MAX_CONTEXT_CHARS
        question = state.get("rewritten_query") or state.get("original_query", "")
        item_names = state["item_names"]

        context_str, char_budget = self._format_reranked_docs(state.get("reranked_docs") or [], char_budget)
        history_str, char_budget = self._format_chat_history(state.get("history") or [], char_budget)
        item_names_str = ", ".join(item_names) if item_names else "无指定商品"

        prompt = ANSWER_PROMPT.format(
            context=context_str or "无参考内容",
            history=history_str if history_str else "暂无历史对话",
            item_names=item_names_str,
            question=question,
        )
        return prompt

    def _format_reranked_docs(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0

        for idx, doc in enumerate(reranked_docs, start=1):
            content = doc.get("content")
            meta_tags = [f"[{idx}]"]
            for field, template in [
                ("source", "[source={}]"),
                ("chunk_id", "[chunk_id={}]"),
                ("url", "[url={}]"),
                ("title", "[title={}]"),
            ]:
                field_value = str(doc.get(field)).strip()
                if field_value:
                    meta_tags.append(template.format(field_value))

            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={float(relevance_score):.4f}]")

            doc_entry = " ".join(meta_tags) + "\n" + content

            if used_chars + len(doc_entry) > char_budget:
                break

            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0
        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue

            formatted_line = f"{role_label_map[role]}: {text}"
            used_chars += len(formatted_line) + 1

            if used_chars > char_budget:
                return "\n".join(formatted_lines), char_budget - used_chars

            formatted_lines.append(formatted_line)

        return "\n".join(formatted_lines), char_budget - used_chars

    def _step_3_generate_response(self, state: QueryGraphState, prompt: str) -> QueryGraphState:
        llm = get_llm_client()
        session_id = state.get("session_id")
        is_stream = state.get("is_stream")

        if is_stream:
            final_text = ""
            try:
                for chunk in llm.stream(prompt):
                    delta = getattr(chunk, "content", "") or ""
                    if delta:
                        final_text += delta
                        push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
                update_task_status(session_id, TASK_STATUS_COMPLETED, is_stream)

            except Exception as e:
                self.logger.error(f"流式生成出错: {e}", exc_info=True)
                push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})

            state["answer"] = final_text
        else:
            try:
                response = llm.invoke(prompt)
                content = response.content
                state["answer"] = content
                set_task_result(session_id, "answer", content)
            except Exception as e:
                self.logger.error(f"生成回答出错: {e}", exc_info=True)
                state["answer"] = "抱歉，生成回答时出现错误。"

        return state

    def _extract_images_from_docs(self, docs):
        images = []
        seen = set()
        if not docs:
            return []
        md_img_pattern = re.compile(r"!\[.*?\]\((.*?)\)")

        for i, doc in enumerate(docs):
            url = (doc.get("url") or "").strip()
            if url and url.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg")):
                if url not in seen:
                    seen.add(url)
                    images.append(url)

            text = (doc.get("content") or "").strip()
            if text:
                matches = md_img_pattern.findall(text)
                for img_url in matches:
                    img_url = img_url.strip()
                    if img_url and img_url not in seen:
                        seen.add(img_url)
                        images.append(img_url)

        return images

    def _step_4_write_history(self, state: QueryGraphState, image_urls=None) -> QueryGraphState:
        session_id = state.get("session_id", "default")
        answer = (state.get("answer") or "").strip()
        item_names = state.get("item_names") or []

        try:
            if answer:
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=answer,
                    rewritten_query="",
                    item_names=item_names,
                    image_urls=image_urls,
                    message_id=None,
                )
                self.logger.info(
                    "node=%s action=mongo_write_message session_id=%s role=%s count=%s image_count=%s item_name_count=%s",
                    self.name,
                    session_id,
                    "assistant",
                    1,
                    len(image_urls or []),
                    len(item_names),
                )
        except Exception as e:
            self.logger.error(f"写入Mongo历史记录失败: {e}")

        return state
