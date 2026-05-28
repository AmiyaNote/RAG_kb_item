import asyncio
import json

from src.graphs.query_graph.basenode import NodeBase
from src.graphs.query_graph.state import QueryGraphState
from src.providers.bailian_mcp_provider import bailian_web_search
from src.utils.json_utils import serialize_json


class NodeWebSearchMcp(NodeBase):
    name: str = "node_web_search_mcp"
    degrade_on_error: bool = True
    default_patch = {"web_search_docs": []}

    def process(self, state: QueryGraphState) -> QueryGraphState:
        query = state.get("rewritten_query")
        result = asyncio.run(bailian_web_search(query, count=2))
        web_docs = []
        if result and getattr(result, "content", None):
            json_str = result.content[0].text
            pages = json.loads(json_str).get("pages", [])
            for item in pages:
                snippet = item.get("snippet")
                url = item.get("url")
                title = item.get("title")
                web_docs.append({"title": title, "url": url, "snippet": snippet})

        self.logger.info(
            "node=%s action=web_search query_len=%s result_count=%s",
            self.name,
            len(query or ""),
            len(web_docs),
        )
        return {"web_search_docs": web_docs}


if __name__ == "__main__":
    init_state = {"rewritten_query": "语义稀疏含义"}
    node_web_search_mcp = NodeWebSearchMcp()
    result = node_web_search_mcp(init_state)
    print(serialize_json(result, indent=4))
