import logging

from langgraph.constants import END
from langgraph.graph import StateGraph

from src.graphs.import_graph.nodes.node_bge_embedding import NodeBGEEmbedding
from src.graphs.import_graph.nodes.node_document_split import NodeDocumentSplit
from src.graphs.import_graph.nodes.node_entry import NodeEntry
from src.graphs.import_graph.nodes.node_import_milvus import NodeImportMilvus
from src.graphs.import_graph.nodes.node_item_name_recognition import NodeItemNameRecognition
from src.graphs.import_graph.nodes.node_md_img import NodeMDImg
from src.graphs.import_graph.nodes.node_pdf_to_md import NodePDFToMD
from src.graphs.import_graph.state import ImportGraphState
from src.observation.logger import setup_logging


class KBImportWorkflow:
    def __init__(self):
        self.__compiled_graph = None

    @property
    def graph(self):
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()
        return self.__compiled_graph

    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        if state.get("is_md_read_enabled"):
            return "node_md_img"
        return END

    def build_graph(self):
        graph = StateGraph(ImportGraphState)

        graph.add_node("node_entry", NodeEntry())
        graph.add_node("node_pdf_to_md", NodePDFToMD())
        graph.add_node("node_md_img", NodeMDImg())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        graph.set_entry_point("node_entry")

        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {"node_md_img": "node_md_img", "node_pdf_to_md": "node_pdf_to_md", END: END},
        )

        graph.add_edge("node_pdf_to_md", "node_md_img")
        graph.add_edge("node_md_img", "node_document_split")
        graph.add_edge("node_document_split", "node_item_name_recognition")
        graph.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)

        return graph.compile()

    def run(self, state: ImportGraphState, stream: bool = False) -> "ImportGraphState":
        if stream:
            return self.graph.stream(state)
        return self.graph.invoke(state)


if __name__ == "__main__":
    setup_logging(logging.INFO)
    init_state: ImportGraphState = {
        "import_file_path": r"C:\3PyProject\items1\doc\华为显示器 B3-271Q 用户指南-(XWU-CBA,02,zh-cn).pdf",
        "file_dir": r"C:\3PyProject\items1\doc\out",
    }
    workflow = KBImportWorkflow()
    for _event in workflow.run(init_state, stream=True):
        pass

