"""
查询 API（给 `web/page/chat.html` 用）
流程：POST /query ->（可选）SSE: GET /stream/{session_id} -> 前端渲染进度/增量/最终答案
重点：SSE 事件来自 `node_answer_output`（delta/progress/final/error）
不要看：这里只返回 `chat.html` 的静态文件，不涉及前端样式
"""
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, StreamingResponse

from src.graphs.query_graph.graph import KBQueryWorkflowV2
from src.observation.logger import setup_logging
from src.repositories.mongo_repo import clear_history, get_recent_messages
from src.utils.sse import create_sse_queue, SSEEvent, push_to_session, sse_generator
from src.observation.task_tracker import (
    update_task_status,
    TASK_STATUS_PROCESSING,
    get_task_result,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
)
import logging

# 非核心：FastAPI 基础元数据（Swagger 展示用）
app = FastAPI(
    title="掌柜智库-查询API",
    description="此文档是掌柜智库查询流程的API接口说明"
)

# 非核心：跨域配置（前端能否调用接口）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许的源
    allow_credentials=True,  # 允许携带cookie
    allow_methods=["*"],  # 允许的请求方法
    allow_headers=["*"],  # 允许的请求头
)

# 不要看（非核心）：仅用于返回静态页面 `chat.html`
@app.get("/chat.html")  # 对外访问地址
async def chat():
    current_dir_parent_path = Path(__file__).absolute().parent.parent
    html_path = current_dir_parent_path / "page" / "chat.html"
    # 如果不存在，抛出404异常
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"没有查询到页面，地址为：{html_path}")
    return FileResponse(html_path)


# 重点：前端请求体（`chat.html` 里 submitQuery 会发这三个字段）
class QueryRequest(BaseModel):
    """查询请求数据结构"""
    query: str = Field(..., description="查询内容")  # ...必须填写
    session_id: str = Field(None, description="会话ID")
    is_stream: bool = Field(False, description="是否流式返回")

@app.post("/query")
async def query(background_tasks: BackgroundTasks, request: QueryRequest):
    """
    流程（给前端看的）：
    - **非流式**：同步跑图 -> 直接返回 `{answer, done_list}`
    - **流式**：后台跑图 -> 立即返回 `{session_id}`，前端再连 `/stream/{session_id}`
    - 进度与最终答案通过 `utils.sse` 推送（见 `/stream`）
    """
    user_query = request.query
    session_id = request.session_id if request.session_id else str(uuid.uuid4())

    # 重点：是否走 SSE 流式（前端开关 `streamToggle`）
    is_stream = request.is_stream

    if is_stream:
        # 创建一个字典 存储对一个session_id : queue 结果队列
        create_sse_queue(session_id)
    # 重点：状态机 key 使用 session_id（前端用它拉进度/历史）
    update_task_status(session_id, TASK_STATUS_PROCESSING,is_stream)

    print("开始处理流程... 是否流式:", is_stream, f"其他参数:{user_query}, session_id:{session_id}")

    if is_stream:
        # 重点：后台执行图；前端通过 `/stream/{session_id}` 接收事件
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream)
        return {
            "message":"结果正在处理中...",
            "session_id":session_id
        }
    else:
        # 非流式：同步执行，直接返回最终 answer
        run_query_graph(session_id, user_query, is_stream)
        answer = get_task_result(session_id,"answer","")
        return {
            "message":"处理完成！",
            "session_id":session_id,
            "answer":answer,
            "done_list":[]
        }

# 重点：执行 Query 图（LangGraph），节点会负责 push SSE / 写 task 状态
def run_query_graph(session_id: str, user_query: str, is_stream: bool = True):
    print(f"开始流程图处理...{session_id} {user_query} {is_stream}")

    init_state = {
        "original_query": user_query,
        "session_id": session_id,
        "is_stream": is_stream
    }

    try:
        setup_logging()
        logger = logging.getLogger()
        workflow = KBQueryWorkflowV2()
        for chunk in workflow.run(init_state, stream=is_stream):
            logger.debug(chunk)
        update_task_status(session_id, TASK_STATUS_COMPLETED, is_stream)
    except Exception as e:
        print(f"流程执行异常: {e}")
        update_task_status(session_id, TASK_STATUS_FAILED, is_stream)
        if is_stream:
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})



@app.get("/stream/{session_id}")
async def stream(session_id: str, request: Request):
    """
    重点：SSE 流式通道（前端 EventSource 连接这里）。
    - progress：done/running/status（阶段进度）
    - delta：LLM 增量文本（边生成边显示）
    - final/error：结束信号（前端收尾渲染/释放按钮）
    """
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@app.delete("/history/{session_id}")
async def clear_chat_history(session_id: str):
    """
    重点：前端“清空对话”按钮调用；清掉 Mongo 里的该会话历史
    """
    count = clear_history(session_id)
    return {"message": "历史会话已清空", "deleted_count": count}

@app.get("/history/{session_id}")
async def history(session_id: str, limit: int = 50):
    """
    重点：前端刷新/打开页面时拉历史（用于回放对话）
    """
    try:
        records = get_recent_messages(session_id, limit=limit)
        items = []
        for r in records:
            items.append({
                "_id": str(r.get("_id")) if r.get("_id") is not None else "",
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "ts": r.get("ts")
            })
        return {"session_id": session_id, "items": items}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"history error: {e}")


# 非核心：健康检查（前端用它判断“API: 已连接”）
@app.get("/health")
async def health():
    """
    服务存活检查
    """
    return {"ok": True}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)