import json
from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import ValidationError, StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
from tool.logger import setup_logging


class NodeEntry(BaseNode):

    name = "node_entry"

    def process(self, state: ImportGraphState):

        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(
                field_name='import_file_path', expected_type=str)

        import_file_path_obj = Path(import_file_path)
        if not import_file_path_obj.exists():
            raise FileProcessingError(
                message=f"文件{import_file_path_obj.name}不存在")

        if import_file_path_obj.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif import_file_path_obj.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(
                message=f"该文件的后缀格式{import_file_path_obj.suffix}不支持")

        state["file_title"] = import_file_path_obj.stem
        return state


if __name__ == "__main__":
    '''    
    tips:
        NodeEntry().process(init_state)   NodeEntry()触发 __init__()实例化， 跳过__call__()，直接调用process(init_state)
        node=NodeEntry()触发了 __init__()， node(init_state) 触发__call__()
        在 Python 中，当你对一个对象使用括号 () 进行调用时，会自动触发该对象的 __call__() 方法

    # 没有打印logger info
    setup_logging()
    init_state : ImportGraphState = {"import_file_path": r"C:\3PyProject\ZgzkS1\doc\HUAWEI MateBook B3-420 用户指南-(NDZ,Windows11_01,zh-cn).pdf"}
    print(json.dumps(NodeEntry().process(init_state), ensure_ascii=False, indent=0))
    '''

    # 打印logger info
    setup_logging()
    init_state: ImportGraphState = {
        "import_file_path": r"C:\3PyProject\ZgzkS1\doc\HUAWEI MateBook B3-420 用户指南-(NDZ,Windows11_01,zh-cn).pdf"}
    node = NodeEntry()
    print(json.dumps(node(init_state), ensure_ascii=False, indent=0))
