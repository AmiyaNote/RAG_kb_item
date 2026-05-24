import logging

from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from processor.import_processor.nodes.node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.node_md_img import NodeMDImg
from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD
from processor.import_processor.state import ImportGraphState
from tool.logger import setup_logging


class KBImportWorkflow:
    """知识库导入工作流"""

    def __init__(self):
        self.__compiled_graph = None

    # @property 只读，无法修改。普通属性 obj.x = -50 可修改。
    @property
    def graph(self):
        """懒加载：只在第一次使用时编译图"""
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()
        return self.__compiled_graph

    # @staticmethod java的静态方法，类方法
    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:

        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            return END

    def build_graph(self):

        # 1. 初始化LangGraph状态图
        graph = StateGraph(ImportGraphState)

        # 2. 注册节点到工作流
        graph.add_node("node_entry", NodeEntry())
        graph.add_node("node_pdf_to_md", NodePDFToMD())
        graph.add_node("node_md_img", NodeMDImg())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        # 3. 设置入口节点
        graph.set_entry_point("node_entry")

        # 4. 注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {
                # 灯的指令 → 实际的下一站
                "node_md_img": "node_md_img",
                "node_pdf_to_md": "node_pdf_to_md",
                END: END
            }
        )

        # 5. 注册顺序边
        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)

        # 6. 编译工作流
        return graph.compile()

    # -> dict[str, Any]也可，提示。
    def run(self, state: ImportGraphState, stream: bool = False) -> "ImportGraphState":

        if stream:
            # return self.graph.stream(state, stream_mode="values")  #测试时使用
            return self.graph.stream(state)
        else:
            return self.graph.invoke(state)


if __name__ == "__main__":

    '''
    # 
    setup_logging(logging.INFO)     # 启用日志
    import_file_path: str           # 导入文件路径（原始输入）
    file_dir: str                   # 导入(出)文件目录
    '''
    setup_logging(logging.INFO)
    init_state: ImportGraphState = {
        "import_file_path": r"C:\3PyProject\items1\doc\华为显示器 B3-271Q 用户指南-(XWU-CBA,02,zh-cn).pdf",
        "file_dir": r"C:\3PyProject\items1\doc\out"
    }
    workflow = KBImportWorkflow()

    # 方式1：实例化后使用（推荐方式，可复用）
    for event in workflow.run(init_state, stream=True):
        pass

        # 方式2：非流式执行
    # final_state = workflow.run(init_state, stream=False)
    # print(json.dumps(final_state, ensure_ascii=False, indent=4))

    # 打印编译后的图结构
    # workflow.graph.get_graph().print_ascii()
