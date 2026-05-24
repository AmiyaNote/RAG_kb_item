import copy
from typing import TypedDict, List, NotRequired

'''
# TypedDict定义字典结构，静态类型检查
# # dict 天生就有 .get() 方法.
state["import_file_path"]            # key 不存在 → 直接报 KeyError
state.get("import_file_path")        # key 不存在 → 返回 None，不报错

'''


class Chunk(TypedDict):
    """文档切片结构"""
    title: str  # 切片标题
    content: str  # 切片正文内容
    file_title: str  # 所属文件标题
    parent_title: NotRequired[str]  # 父章节标题（长切后出现）
    part: NotRequired[int]  # 子切片序号（长切后出现，短合后不一定连续）
    item_name: NotRequired[str]  # 商品名称（主体识别后回填）

# 导入状态state
class ImportGraphState(TypedDict):
    # ==================== 任务标识 ====================
    task_id: str  # 任务 ID，用于任务追踪

    # ==================== 控制标志 ====================
    is_md_read_enabled: bool  # 是否启用 MD 读取
    is_pdf_read_enabled: bool  # 是否启用 PDF 读取

    # ==================== 路径信息 ====================
    import_file_path: str  # 导入文件路径（原始输入）
    file_dir: str  # 导入(出)文件目录
    pdf_path: str  # PDF 文件路径
    md_path: str  # 转换后 Markdown 文件路径

    # ==================== 文件信息 ====================
    file_title: str  # 文件标题（不含扩展名）
    item_name: str  # 识别出的商品/产品名称

    # ==================== 处理中间数据 ====================
    md_content: str  # Markdown 文档内容
    chunks: List[Chunk]  # 文档切片列表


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


# deepcopy，每次调用都返回一个完全独立的新字典。dict是可变类型，共享内存。避免修改 原内存地址的数据。
def get_default_state() -> ImportGraphState:
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
