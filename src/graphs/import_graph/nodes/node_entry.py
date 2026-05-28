import json
from pathlib import Path

from src.graphs.import_graph.basenode import BaseNode
from src.graphs.import_graph.state import ImportGraphState
from src.observation.exceptions import FileProcessingError, StateFieldError, ValidationError


class NodeEntry(BaseNode):
    name = "node_entry"

    def process(self, state: ImportGraphState):
        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", expected_type=str)

        import_file_path_obj = Path(import_file_path)
        if not import_file_path_obj.exists():
            raise FileProcessingError(message=f"文件{import_file_path_obj.name}不存在")

        if import_file_path_obj.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif import_file_path_obj.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(message=f"该文件的后缀格式{import_file_path_obj.suffix}不支持")

        state["file_title"] = import_file_path_obj.stem
        self.logger.info(
            "node=%s action=detect_input import_file_path=%s suffix=%s is_pdf_read_enabled=%s is_md_read_enabled=%s file_title=%s",
            self.name,
            import_file_path,
            import_file_path_obj.suffix,
            bool(state.get("is_pdf_read_enabled")),
            bool(state.get("is_md_read_enabled")),
            state.get("file_title"),
        )
        return state


