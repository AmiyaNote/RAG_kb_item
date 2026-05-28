import json
import os
import re
from typing import Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import ImportGraphState
from src.observation.exceptions import StateFieldError

DEFAULT_MAX_CONTENT_LENGTH = 2000
MIN_CONTENT_LENGTH = 500


class NodeDocumentSplit(BaseNode):
    name: str = "node_document_split"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        content, file_title = self._step_1_get_inputs(state)
        sections, title_count, lines_count = self._step_2_split_by_titles(content, file_title)
        sections = self._step_3_handle_no_title(content, sections, title_count, file_title)
        sections = self._step_4_refine_chunks(sections)
        self._step_5_print_stats(lines_count, sections)
        self._step_6_backup(state, sections)
        state["chunks"] = sections
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, str]:
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path", message="MD路径不能为空", expected_type=str)

        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(field_name="md_content", message="文件内容不能为空", expected_type=str)

        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
        return md_content, file_title

    def _step_2_split_by_titles(self, content: str, file_title: str) -> Tuple[List[Dict[str, str]], int, int]:
        title_pattern = r"\s*#{1,6}\s+.+"
        sections: List[Dict[str, str]] = []
        title_count = 0
        current_title = ""
        current_lines: List[str] = []
        in_code_block = False
        code_block_start_marker = None

        def _flush_section():
            if not current_lines:
                return
            sections.append(
                {
                    "title": current_title,
                    "content": "\n".join(current_lines),
                    "file_title": file_title,
                }
            )

        lines = content.split("\n")
        for line in lines:
            stripped_line = line.strip()

            code_block_marker_match = re.match(r"^(`{3,}|~{3,})$", stripped_line)
            if code_block_marker_match:
                marker = code_block_marker_match.group(1)

                if not in_code_block:
                    in_code_block = True
                    code_block_start_marker = marker
                elif in_code_block and stripped_line == code_block_start_marker:
                    in_code_block = False
                    code_block_start_marker = None

                current_lines.append(line)
                continue

            is_valid_title = (not in_code_block) and re.match(title_pattern, line)
            if is_valid_title:
                _flush_section()
                current_title = stripped_line
                current_lines = [current_title]
                title_count += 1
                self.logger.info(f"识别标题：{current_title}")
            else:
                current_lines.append(line)

        _flush_section()
        self.logger.info(
            f"【文档切分】按标题切分完成，共{len(sections)}个章节，标题数量是{title_count}，文本共有{len(lines)}行"
        )
        return sections, title_count, len(lines)

    def _step_3_handle_no_title(
        self, content: str, sections: List[Dict[str, str]], title_count: int, file_title: str
    ) -> List[Dict[str, str]]:
        if title_count == 0:
            self.logger.warning(f"未识别到任何MD标题，将全文作为单个章节处理：{file_title}")
            return [{"title": "无标题", "content": content, "file_title": file_title}]
        return sections

    def _step_4_refine_chunks(self, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
        refined_split: List[Dict[str, str]] = []
        for section in sections:
            refined_split.extend(self._split_long_section(section))
        self.logger.info(f"【文档切分】超长章节切分完成，共生成{len(refined_split)}个初始子Chunk")

        final_sections = self._merge_short_sections(refined_split)
        self.logger.info(f"【文档切分】过短章节合并完成，最终得到{len(final_sections)}个Chunk")

        for sec in final_sections:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title") or ""

        return final_sections

    def _split_long_section(self, section: Dict[str, str]) -> List[Dict[str, str]]:
        content = section.get("content", "")
        if len(content) <= self.config.max_content_length:
            return [section]

        title = section.get("title", "")
        prefix = f"{title}\n\n" if title else ""
        available_len = self.config.max_content_length - len(prefix)
        if available_len <= 0:
            self.logger.warning(f"【文档切分】章节标题过长，无法切分：{title[:20]}...")
            return [section]

        body = content
        if title and body.lstrip().startswith(title):
            body = body[body.find(title) + len(title) :].lstrip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_len,
            chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )

        sub_sections = []
        for idx, chunk in enumerate(splitter.split_text(body), start=1):
            sub_sections.append(
                {
                    "title": title,
                    "parent_title": title,
                    "part": idx,
                    "content": prefix + chunk,
                    "file_title": section.get("file_title", ""),
                }
            )
        return sub_sections

    def _merge_short_sections(self, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
        merged: List[Dict[str, str]] = []
        buffer: Dict[str, str] | None = None

        def flush():
            nonlocal buffer
            if buffer:
                merged.append(buffer)
                buffer = None

        for sec in sections:
            if buffer is None:
                buffer = sec.copy()
                continue

            same_parent = sec.get("parent_title") == buffer.get("parent_title")
            if same_parent and len(buffer.get("content", "")) < self.config.min_content_length:
                buffer["content"] = f"{buffer.get('content','')}\n{sec.get('content','')}"
            else:
                flush()
                buffer = sec.copy()

        flush()
        return merged

    def _step_5_print_stats(self, lines_count: int, sections: List[Dict[str, str]]) -> None:
        self.logger.info(f"【文档切分】原始行数: {lines_count}，最终chunks数量: {len(sections)}")

    def _step_6_backup(self, state: ImportGraphState, sections: List[Dict[str, str]]) -> None:
        file_dir = state.get("file_dir") or ""
        if not file_dir:
            return

        # 小范围改动：chunks.json 改放到“商品名文件夹”下
        # 优先使用 state.item_name（如果上游已给出），否则用 file_title 兜底
        item_folder = (state.get("item_name") or state.get("file_title") or "unknown").strip()
        # Windows 非法字符替换，避免创建目录失败
        safe_folder = re.sub(r'[\\\\/:*?"<>|]+', "_", item_folder).strip() or "unknown"

        try:
            out_dir = os.path.join(file_dir, safe_folder)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "chunks.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"chunks.json 备份失败: {e}")

