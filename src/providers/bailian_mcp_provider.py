from src.config.vo.bailian_mcp_config import mcp_config


async def bailian_web_search(query: str, count: int = 2):
    try:
        from agents.mcp import MCPServerStreamableHttp  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Missing dependency 'agents'. Install it to enable Bailian MCP web search."
        ) from e

    mcp_client = MCPServerStreamableHttp(
        name="Streamable HTTP Python Server",
        params={
            "url": mcp_config.mcp_base_url,
            "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
            "timeout": 10,
        },
        cache_tools_list=True,
        max_retry_attempts=3,
    )

    try:
        await mcp_client.connect()
        return await mcp_client.call_tool(
            tool_name="bailian_web_search",
            arguments={"query": query, "count": count},
        )
    finally:
        await mcp_client.cleanup()

