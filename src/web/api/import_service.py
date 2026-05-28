from datetime import datetime
import logging
import os
import shutil
from typing import Any, Dict, List
import uuid

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse
import uvicorn
from pathlib import Path

from src.config.db.minio_config import minio_config
from src.config.vo.mineru_config import mineru_config
from src.graphs.import_graph.graph import KBImportWorkflow
from src.repositories.minio_repo import get_minio_client
from src.observation.logger import setup_logging
from src.observation.task_tracker import add_done_task, add_running_task, get_done_task_list, get_running_task_list, get_task_status, update_task_status

logger = logging.getLogger(__name__)
# 非核心：FastAPI 基础元数据（Swagger 展示用）
app = FastAPI(
    title="掌柜智库-导入API",
    description="此文档是掌柜智库导入流程的API接口说明"
)

# 非核心：跨域配置（前端能否调用接口）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许的源
    allow_credentials=True,  # 允许携带cookie
    allow_methods=["*"],  # 允许的请求方法
    allow_headers=["*"],  # 允许的请求头
)

# 不要看（非核心）：仅用于返回静态页面 `import.html`
@app.get("/import.html")  # 对外访问地址
async def get_import_page():
    # 拼接HTML文件绝对路径
    current_dir_parent_path = Path(__file__).absolute().parent.parent
    html_path = current_dir_parent_path / "page" / "import.html"
    # 如果不存在，抛出404异常
    if not html_path.exists():
        raise HTTPException(status_code=404, detail=f"没有查询到页面，地址为：{html_path}")
    return FileResponse(html_path)


# 重点：后台跑导入图（LangGraph），避免阻塞上传接口
def run_graph_task(task_id: str, file_dir: str, import_file_path: str):
    """
    流程（给前端看的）：初始化 state -> 跑 workflow.run(stream=True)
    - 每个节点完成：写入 done_list（前端轮询 `/status/{task_id}` 展示）
    - 任务状态：processing -> completed/failed
    """
    try:
        setup_logging()
        logger.info(
            "[%s] import_start import_file_path=%s file_dir=%s",
            task_id,
            import_file_path,
            file_dir,
        )
        # 重点：更新任务状态（前端轮询依赖）
        update_task_status(task_id, "processing")

        # 重点：图的初始输入
        init_state = {
            "task_id": task_id,
            "file_dir": file_dir,
            "import_file_path": import_file_path,
        }

        # 重点：流式执行导入图（逐节点回传事件）
        workflow = KBImportWorkflow()
        for event in workflow.run(init_state, stream=True):
            for node_name, node_result in event.items():
                # 重点：前端“日志/进度”展示依赖这些节点名
                add_done_task(task_id, node_name)
                logger.info("[%s] node_done node=%s", task_id, node_name)

        # 重点：完成
        update_task_status(task_id, "completed")
        logger.info("[%s] import_done status=completed", task_id)

    except Exception as e:
        # 重点：失败（前端会显示“失败”）
        update_task_status(task_id, "failed")
        logger.exception("[%s] import_failed error=%s", task_id, str(e))

# 重点：上传入口（`import.html` 用它触发导入），返回 task_ids
@app.post("/upload", summary="文件上传接口", description="支持多文件批量上传，自动触发知识库导入全流程")
async def upload_files(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)):
    """
    流程：保存本地文件 ->（可选）上传 MinIO -> 启动后台 `run_graph_task`
    前端交互：拿到 `task_ids` 后轮询 `/status/{task_id}` 展示进度/日志
    """
    # 重点：本地落盘目录（按日期分层）
    # - 使用 MinerU 的文档目录 MINERU_UP_DOC_DIR 作为统一落盘根目录
    # - 未配置时兜底到项目目录：<repo>/doc/output/<YYYYMMDD>
    base_root_dir = (mineru_config.up_doc_dir or "").strip()
    if not base_root_dir:
        repo_root = Path(__file__).resolve().parents[3]
        base_root_dir = str(repo_root / "doc" / "output")
        logger.warning("MINERU_UP_DOC_DIR not set, fallback to: %s", base_root_dir)

    data_dir = os.path.join(base_root_dir, datetime.now().strftime("%Y%m%d"))
    # 重点：返回给前端的 task_ids（每个文件一个）
    task_ids = []

    # 重点：多文件上传，每个文件独立 task
    for file in files:
        task_id = str(uuid.uuid4())
        task_ids.append(task_id)
        logger.info(
            f"[{task_id}] 开始处理上传文件，文件名：{file.filename}，文件类型：{file.content_type}")

        # 重点：进度打点（前端展示日志）
        add_running_task(task_id, "upload_file")

        # 重点：每个任务一个独立目录
        file_dir = os.path.join(data_dir, task_id)
        os.makedirs(file_dir, exist_ok=True)  # 目录不存在则创建，存在则不做处理
        import_file_path = os.path.join(file_dir, file.filename)
        logger.info("[%s] upload_savedir dir=%s", task_id, file_dir)

        # 重点：保存本地文件（后续解析基于它）
        with open(import_file_path, "wb") as file_buffer:
            shutil.copyfileobj(file.file, file_buffer)
        logger.info(f"[{task_id}] 文件已保存至本地，路径：{import_file_path}")

        # 非核心：上传 MinIO（失败也不中断本地处理）
        minio_object_name = f"pdf_files/{datetime.now().strftime('%Y%m%d')}/{file.filename}"
        try:
            minio_client = get_minio_client()

            minio_bucket_name = minio_config.bucket_name

            minio_client.fput_object(
                bucket_name=minio_bucket_name,
                object_name=minio_object_name,
                file_path=import_file_path,
                content_type=file.content_type  # 传递文件原始MIME类型
            )
            logger.info(
                f"[{task_id}] 文件已成功上传至MinIO，桶名：{minio_bucket_name}，对象名：{minio_object_name}")
        except Exception as e:
            logger.warning(
                f"[{task_id}] 文件上传MinIO失败，将继续执行本地处理流程，异常信息：{str(e)}", exc_info=True)

        # 重点：上传阶段完成
        add_done_task(task_id, "upload_file")

        # 重点：启动后台导入图
        background_tasks.add_task(
            run_graph_task, task_id, file_dir, import_file_path)
        logger.info(f"[{task_id}] 已将LangGraph全流程加入后台任务，任务已启动")

    # 重点：前端拿 `task_ids` 继续轮询 `/status/{task_id}`
    logger.info(f"多文件上传处理完毕，共处理{len(files)}个文件，生成TaskID列表：{task_ids}")
    return {
        "code": 200,
        "message": f" 文件上传成功, total: {len(files)}",
        "task_ids": task_ids
    }

# 重点：进度查询（`import.html` 每 2s 轮询一次）
@app.get("/status/{task_id}", summary="任务状态查询", description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(task_id: str):
    """
    返回：status + done_list + running_list
    前端用途：渲染“处理中/已完成/失败”和日志列表
    """
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),
        "done_list": get_done_task_list(task_id),  # 已完成的节点/阶段列表
        "running_list": get_running_task_list(task_id)  # 正在运行的节点/阶段列表
    }
    logger.info(
        f"[{task_id}] 任务状态查询，当前状态：{task_status_info['status']}，已完成节点：{task_status_info['done_list']}")
    return task_status_info

if __name__ == "__main__":
    uvicorn.run(app=app, host="127.0.0.1", port=8000)
