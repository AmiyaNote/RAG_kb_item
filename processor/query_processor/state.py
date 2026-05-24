"""
执行流程：
  START
  → 1. node_item_name_confirm（商品名确认）
  → 2. node_multi_search（虚拟节点：分叉）
  → 3. 并发执行（node_search_embedding / node_search_embedding_hyde / node_web_search_mcp）
  → 4. node_join（虚拟节点：合并）
  → 5. node_rrf（RRF 融合排序）
  → 6. node_rerank（重排序）
  → 7. node_answer_output（答案生成）
  → END
"""

from typing import TypedDict, List


class QueryGraphState(TypedDict):

    # ==================== 入口参数（用户输入） ====================
    session_id: str                      # 会话ID，用于历史记录关联
    original_query: str                  # 用户原始问题

    # ==================== node_item_name_confirm（步骤1） ====================
    # 功能：提取商品名、改写查询、确认/候选分支
    history: list                        # 【读取】历史对话记录，用于上下文理解
    message_id: str                      # 【产出】本次用户消息ID，用于历史更新
    item_names: List[str]                # 【产出】提取出的商品名称列表
    rewritten_query: str                 # 【产出】改写后的完整问题（含商品名）
    answer: str                          # 【产出】直接回复（反问/拒绝时跳过后续检索）

    # ==================== node_search_embedding（步骤2-并发1） ====================
    # 功能：基于改写问题进行向量检索
    embedding_chunks: list               # 【产出】普通向量检索回来的文档切片

    # ==================== node_search_embedding_hyde（步骤2-并发2） ====================
    # 功能：基于假设性答案进行向量检索
    hyde_embedding_chunks: list          # 【产出】假设性答案向量检索回来的文档切片

    # ==================== node_web_search_mcp（步骤2-并发3） ====================
    # 功能：联网搜索补充知识
    web_search_docs: list                # 【产出】网络搜索回来的文档列表

    # ==================== node_rrf（步骤3） ====================
    # 功能：多路检索结果融合排序（RRF 算法）
    rrf_chunks: list                     # 【产出】RRF 融合排序后的文档切片

    # ==================== node_rerank（步骤4） ====================
    # 功能：基于大模型的重排序（精排）
    reranked_docs: list                  # 【产出】重排序后的最终 Top-K 文档

    # ==================== node_answer_output（步骤5） ====================
    # 功能：组装 Prompt 并生成最终答案
    prompt: str                          # 【产出】组装好的完整 Prompt
    # answer: str【产出】最终生成的答案（覆盖步骤1的直接回复）

    # ==================== 控制标志（全局） ====================
    is_stream: bool                      # 是否流式输出，控制 node_answer_output 行为
