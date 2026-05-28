import copy
from typing import List, NotRequired, TypedDict


class Chunk(TypedDict):
    title: str
    content: str
    file_title: str
    parent_title: NotRequired[str]
    part: NotRequired[int]
    item_name: NotRequired[str]


class ImportGraphState(TypedDict):
    task_id: str

    is_md_read_enabled: bool
    is_pdf_read_enabled: bool

    import_file_path: str
    file_dir: str
    pdf_path: str
    md_path: str

    file_title: str
    item_name: str

    md_content: str
    chunks: List[Chunk]


GRAPH_DEFAULT_STATE: ImportGraphState = {
    "task_id": "",
    "is_pdf_read_enabled": False,
    "is_md_read_enabled": False,
    "file_dir": "",
    "import_file_path": "",
    "pdf_path": "",
    "md_path": "",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "item_name": "",
}


def get_default_state() -> ImportGraphState:
    return copy.deepcopy(GRAPH_DEFAULT_STATE)

