# 掌柜智库 - 企业级 RAG 知识库 Agent 应用开发完整笔记

> **受众定位**：学习过基本 Python 和 LLM 概念的初级程序员。跟着本文档，你可以 **1:1 复刻整个项目**。
>
> **风格**：实战导向，用通俗比喻解释原理，完整保留可执行代码，精简注释。

---

## 目录

1. [项目概述](#1-项目概述)
2. [架构概览](#2-架构概览)
3. [环境准备与依赖安装](#3-环境准备与依赖安装)
4. [State 数据流转模拟](#4-state-数据流转模拟)
5. [核心代码模块](#5-核心代码模块)
   - [5.1 导入流程 (Data Import Pipeline)](#51-导入流程-data-import-pipeline)
   - [5.2 检索流程 (Query Pipeline)](#52-检索流程-query-pipeline)
6. [运行与测试](#6-运行与测试)
7. [常见问题与排错](#7-常见问题与排错)

---

## 1. 项目概述

### 1.1 这是什么？

**掌柜智库**是一个企业级智能知识库系统，基于 **RAG（Retrieval-Augmented Generation，检索增强生成）** 技术打造。

> **一句话类比**：假设你有一个超级图书管理员（LLM 大模型），但它的知识只更新到训练日。RAG 就是给这个管理员配了一个「资料库检索助手」——用户提问时，先去资料库翻最相关的文档，把找到的内容连同问题一起交给管理员，这样它就能回答资料库里的最新内容了。

### 1.2 核心功能

| 功能模块 | 描述 |
|----------|------|
| 文档智能导入 | 上传 PDF/Markdown，自动解析、切分、向量化入库 |
| 混合向量检索 | 稠密向量（语义理解）+ 稀疏向量（关键词匹配）双路检索 |
| 多路召回融合 | 向量检索 + HyDE 假设文档检索 + Web 联网搜索 |
| 智能重排序 | Reranker 模型精排 + 断崖检测动态截断 |
| 流式问答 | SSE（Server-Sent Events）实时推送，打字机效果逐字输出 |
| 会话历史管理 | MongoDB 存储对话，支持多轮上下文连续对话 |

### 1.3 技术栈速览

| 类别 | 技术 |
|------|------|
| 后端框架 | FastAPI + Uvicorn |
| 工作流引擎 | LangGraph（状态图编排） |
| 大语言模型 | 阿里云 DashScope (Qwen-Flash / Qwen3-VL-Flash) |
| 向量嵌入 | BGE-M3（1024维稠密 + 稀疏双向量） |
| 重排序 | BGE-Reranker-Large / Qwen3-Rerank |
| 向量数据库 | Milvus（混合检索） |
| 文档数据库 | MongoDB（对话历史） |
| 对象存储 | MinIO（文件与图片） |
| PDF 解析 | MinerU（云端 API） |

---

## 2. 架构概览

### 2.1 系统两大流水线

系统分为两条独立的 LangGraph 工作流：

```
┌─────────────────────────────────────────────────┐
│                  掌柜智库 系统                      │
├─────────────────────┬───────────────────────────┤
│   导入流水线 (Import)  │    检索流水线 (Query)       │
│   端口: 8000          │    端口: 8001              │
├─────────────────────┼───────────────────────────┤
│ PDF → MD → 图片处理   │  意图确认 → 多路检索         │
│   → 切分 → 主体识别    │    → RRF融合 → Rerank      │
│     → 向量化 → 入库    │      → 答案生成(SSE流式)     │
└─────────────────────┴───────────────────────────┘
```

### 2.2 导入流程图

```
START → node_entry(入口判断)
           ├── PDF  → node_pdf_to_md(MinerU转换)
           │            ↓
           └── MD ────→ node_md_img(图片处理)
                          ↓
                   node_document_split(文档切分)
                          ↓
                   node_item_name_recognition(主体识别)
                          ↓
                   node_bge_embedding(向量化)
                          ↓
                   node_import_milvus(存入Milvus)
                          ↓
                         END
```

### 2.3 检索流程图

```
START → node_item_name_confirm(意图确认+商品对齐)
           ├── 已确认 → 直接输出(反问/拒识)
           └── 需检索 → ┬─ node_search_embedding(向量检索)
                        ├─ node_search_embedding_hyde(HyDE检索)
                        └─ node_web_search_mcp(联网搜索)
                           ↓ (三路结果汇合)
                        node_rrf(RRF倒数排名融合)
                           ↓
                        node_rerank(Reranker精排+断崖截断)
                           ↓
                        node_answer_output(LLM生成+SSE流式输出)
                           ↓
                          END
```

### 2.4 项目目录结构

```
knowledge_base/
├── api/                              # API 路由层
│   ├── query_router.py              # 查询服务路由 (port 8001)
│   └── import_router.py             # 导入服务路由 (port 8000)
├── core/                             # 核心配置
├── processor/                        # 业务流程 (LangGraph)
│   ├── import_process/              # 导入流程
│   │   ├── main_graph.py           # 导入图定义
│   │   ├── state.py                # 导入状态定义
│   │   └── nodes/                  # 7个处理节点
│   └── query_process/              # 查询流程
│       ├── main_graph.py           # 查询图定义
│       ├── state.py                # 查询状态定义
│       └── nodes/                  # 7个处理节点
├── schema/                          # Pydantic 数据模型
├── utils/                           # 工具函数库
│   ├── milvus_utils.py             # Milvus 向量操作
│   ├── embedding_utils.py          # BGE-M3 嵌入工具
│   ├── llm_utils.py                # LLM 客户端
│   ├── reranker_utils.py           # 重排序模型
│   ├── mongo_history_utils.py      # MongoDB 历史
│   ├── sse_utils.py                # SSE 流式推送
│   └── minio_utils.py              # MinIO 对象存储
├── front/                           # 前端页面
├── .env                             # 环境配置
└── pyproject.toml                   # 项目依赖
```

---

## 3. 环境准备与依赖安装

### 3.1 服务器中间件（Docker 部署）

所有中间件在 CentOS 7 服务器上通过 Docker 运行。确保 Docker 已安装：

```bash
# 停止防火墙
systemctl stop firewalld && systemctl disable firewalld

# 启动 Docker
sudo systemctl enable docker --now
```

#### MinIO（对象存储）

> **版本选择**：锁定 `RELEASE.2024-12-18T13-15-44Z`，这是社区版中保留完整 Web UI 功能的最后一个版本。

```bash
docker run -d --name minio \
    --restart always \
    -p 9000:9000 \
    -p 9001:9001 \
    -e "MINIO_ROOT_USER=minioadmin" \
    -e "MINIO_ROOT_PASSWORD=minioadmin" \
    -v "$(pwd)/volumes/minio/data:/data" \
    quay.io/minio/minio:RELEASE.2024-12-18T13-15-44Z server /data \
    --console-address ":9001"
```

访问 `http://<服务器IP>:9001`，账号密码均为 `minioadmin`。

#### Milvus（向量数据库）

```bash
# docker-compose 配置
docker-compose.yml

# 启动（需先修改 yml 中的 MinIO 端口避免冲突，并添加 Attu 容器配置）
docker compose up -d

# 检查状态
docker compose ps
```

访问 `http://<服务器IP>:7000` 进入 Attu 可视化界面。

#### MongoDB（对话历史）

```bash
docker run -d --name mongo --restart always -p 27017:27017 mongo
```

推荐安装 [MongoDB Compass](https://www.mongodb.com/try/download/compass) 作为可视化管理工具。

### 3.2 Python 环境

推荐使用 **uv** 管理虚拟环境。

```bash
# 安装指定 Python 版本
uv python install 3.11

# 在 PyCharm 中创建项目时选择 uv + Python 3.11
```

配置国内镜像源，编辑 `%APPDATA%\uv\uv.toml`：

```toml
index-url = "https://pypi.tuna.tsinghua.edu.cn/simple"
trusted-host = ["pypi.tuna.tsinghua.edu.cn"]
```

### 3.3 安装项目依赖

```bash
# 基础依赖
uv add python-dotenv fastapi langgraph langchain langchain-openai
uv add langchain-text-splitters pymongo minio colorlog grandalf

# GPU 版 PyTorch（有 NVIDIA 显卡时使用）
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# BGE-M3 向量模型依赖
uv add pymilvus[model] transformers FlagEmbedding

# 联网搜索 (MCP)
uv add openai-agents

# 重排序
uv add dashscope

# 下载 BGE-M3 模型
uv add modelscope
```

### 3.4 环境变量配置（.env）

```ini
# ==================== LLM API ====================
OPENAI_API_KEY=sk-xxxxxxxx
OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_DEFAULT_MODEL=qwen-flash
LLM_DEFAULT_TEMPERATURE=0.1
VL_MODEL=qwen3-vl-flash

# ==================== BGE Embedding ====================
BGE_M3_PATH=D:/ai_models/modelscope_cache/models/BAAI/bge-m3
BGE_M3=BAAI/bge-m3
BGE_DEVICE=cuda:0
BGE_FP16=1
BGE_RERANKER_LARGE=D:/ai_models/modelscope_cache/models/BAAI/bge-reranker-large
EMBEDDING_DIM=1536
EMBEDDING_MODEL=text-embedding-v4

# ==================== Milvus ====================
MILVUS_URL=http://192.168.100.100:19530
CHUNKS_COLLECTION=kb_chunks
ITEM_NAME_COLLECTION=kb_item_names
MILVUS_METRIC_TYPE=COSINE
MILVUS_MIN_COSINE_SCORE=0.75

# ==================== MongoDB ====================
MONGO_URL=mongodb://192.168.100.100:27017
MONGO_DB_NAME=kb001

# ==================== MinIO ====================
MINIO_ENDPOINT=192.168.100.100:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=knowledge-base

# ==================== MinerU PDF 解析 ====================
MINERU_API_TOKEN=your_token
MINERU_BASE_URL=https://mineru.net/api/v4

# ==================== Reranker ====================
TEXT_RERANK_MODEL=qwen3-rerank
TEXT_RERANK_INSTRUCT=针对给定的查询，检索能够解答该查询的相关段落

# ==================== MCP 联网搜索 ====================
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp
```

---

## 4. State 数据流转模拟

> **什么是 State？** State（状态）就像一个「快递包裹」，在 LangGraph 的每个节点之间传递。每个节点收到包裹后，往里面添加或修改一些东西，再传给下一个节点。下面用一个完整的模拟案例展示包裹内容在每个节点的变化。

### 4.1 导入流程 State 流转

**模拟场景**：上传一份 `HUAWEI MateBook B3-420 用户指南.pdf`

#### 节点 1: node_entry 执行后

```python
{
    "task_id": "task_20260515_001",
    "is_pdf_read_enabled": True,      # ← 新增：识别为 PDF
    "is_md_read_enabled": False,
    "local_file_path": "C:\\...\\HUAWEI MateBook B3-420 用户指南.pdf",
    "pdf_path": "C:\\...\\HUAWEI MateBook B3-420 用户指南.pdf",  # ← 新增
    "file_title": "HUAWEI MateBook B3-420 用户指南",              # ← 新增：提取文件名
    "md_path": "",
    "md_content": "",
    "chunks": [],
    "item_name": ""
}
```

#### 节点 2: node_pdf_to_md 执行后

```python
{
    # ... 以上字段不变 ...
    "md_path": "C:\\...\\output\\HUAWEI MateBook B3-420 用户指南\\HUAWEI MateBook B3-420 用户指南.md",  # ← 新增
    "md_content": "# 用户手册\n\n# 目录\n\n# 外观介绍\n\n# 键盘\n\n# 触摸板\n...",  # ← 新增：MinerU 转换后的 Markdown
}
```

#### 节点 3: node_md_img 执行后

```python
{
    # ... 以上字段不变 ...
    "md_path": "C:\\...\\HUAWEI MateBook B3-420 用户指南_new.md",  # ← 更新：带 _new 后缀
    "md_content": "# 用户手册\n\n![笔记本电脑外观图](http://192.168.100.100:9000/.../image1.png)\n...",
    # ↑ 更新：本地图片路径替换为 MinIO URL，并填入 VLM 生成的图片摘要
}
```

#### 节点 4: node_document_split 执行后

```python
{
    # ... 以上字段不变 ...
    "chunks": [
        {
            "title": "# 用户手册-1",
            "content": "# 用户手册\n\n# 目录\n\n# 外观介绍",
            "file_title": "HUAWEI MateBook B3-420 用户指南",
            "parent_title": "# 用户手册",
            "part": 1
        },
        {
            "title": "# 键盘-1",
            "content": "# 键盘\n\n笔记本配备标准键盘布局...",
            "file_title": "HUAWEI MateBook B3-420 用户指南",
            "parent_title": "# 键盘",
            "part": 1
        }
        # ... 更多切片 ...
    ]
}
```

#### 节点 5: node_item_name_recognition 执行后

```python
{
    # ... 以上字段不变 ...
    "item_name": "华为MateBook B3-420笔记本电脑",  # ← 新增：LLM 识别出的商品名称
    "chunks": [
        {
            # ... 原有字段 ...
            "item_name": "华为MateBook B3-420笔记本电脑"  # ← 新增：每个 chunk 关联商品名
        },
        # ... 所有 chunk 都添加了 item_name ...
    ]
}
```

#### 节点 6: node_bge_embedding 执行后

```python
{
    # ... 以上字段不变 ...
    "chunks": [
        {
            # ... 原有字段 ...
            "dense_vector": [0.0234, -0.1567, 0.3421, ..., 0.0891],  # ← 新增：1024 维稠密向量
            "sparse_vector": {10: 0.523, 25: 0.312, 108: 0.187}       # ← 新增：稀疏向量（词权重）
        },
        # ... 所有 chunk 都添加了双向量 ...
    ]
}
```

> **稠密向量 vs 稀疏向量**：
> - **稠密向量**就像一个「印象分」——看完一段文字后的整体语义感受，1024 个数字概括了"这段在说什么"
> - **稀疏向量**就像「关键词高亮」——只记几个重要词及其重要性，比如"笔记本"权重 0.5，"键盘"权重 0.3

#### 节点 7: node_import_milvus 执行后

```python
{
    # ... 以上字段不变 ...
    "chunks": [
        {
            # ... 原有字段 ...
            "chunk_id": "1001",  # ← 新增：Milvus 自增主键回填
            "part": 0            # ← 重置：使用副本插入后归零
        },
        {
            # ... 原有字段 ...
            "chunk_id": "1002",
            "part": 0
        }
    ]
}

完整
{
    "task_id": "t-20260515-001",
    "is_pdf_read_enabled": True,
    "is_md_read_enabled": False,
    "import_file_path": r"C:\3PyProject\ZgzkS1\doc\sample_manual.pdf",
    "file_dir": r"C:\3PyProject\ZgzkS1\doc\output",
    "pdf_path": r"C:\3PyProject\ZgzkS1\doc\sample_manual.pdf",
    "md_path": r"C:\3PyProject\ZgzkS1\doc\output\sample_manual\sample_manual_new.md",
    "file_title": "sample_manual",
    "item_name": "示例品牌X100笔记本电脑",
    "md_content": "# 概述\n\n![笔记本电脑外观](http://127.0.0.1:9000/bucket/img/sample_manual/fig1.png)\n\n## 规格\n\nCPU: 示例。\n",
    "chunks": [
        {
            "title": "# 概述",
            "content": "# 概述\n\n![笔记本电脑外观](http://127.0.0.1:9000/bucket/img/sample_manual/fig1.png)",
            "file_title": "sample_manual",
            "parent_title": "# 概述",
            "item_name": "示例品牌X100笔记本电脑",
            "part": 0,
            "dense_vector": [0.01, -0.02, 0.03],
            "sparse_vector": {12: 0.41, 88: 0.17},
            "chunk_id": "1001",
        },
        {
            "title": "## 规格",
            "content": "## 规格\n\nCPU: 示例。",
            "file_title": "sample_manual",
            "parent_title": "## 规格",
            "item_name": "示例品牌X100笔记本电脑",
            "part": 0,
            "dense_vector": [0.02, 0.01, -0.01],
            "sparse_vector": {5: 0.33, 200: 0.09},
            "chunk_id": "1002",
        },
    ],
}
```

### 4.2 检索流程 State 流转

**模拟场景**：用户提问 "如何调整 HAK180 烫金机的转印温度？"

#### 初始 State（/query 接口传入）

```python
{
    "task_id": "",
    "session_id": "sess_001",
    "original_query": "如何调整 HAK180 烫金机的转印温度？",
    "rewritten_query": "",
    "item_names": [],
    "embedding_chunks": [],
    "hyde_embedding_chunks": [],
    "web_search_docs": [],
    "rrf_chunks": [],
    "reranked_docs": [],
    "prompt": "",
    "answer": "",
    "history": [],
    "is_stream": True
}
```

#### 节点 1: node_item_name_confirm 执行后（成功确认商品）

```python
{
    # ... 原有字段 ...
    "rewritten_query": "如何调整brother HAK180烫金机的转印温度？",  # ← LLM 改写
    "item_names": ["BrotherHAK180烫金机"],                        # ← 从向量库确认
    "history": [
        {"role": "user", "text": "如何调整 HAK180 烫金机的转印温度？"},
        # ... 历史消息 ...
    ]
}
```

#### 节点 2-4 并行执行后（三路检索结果汇合）

```python
{
    # ... 原有字段 ...
    "embedding_chunks": [           # ← node_search_embedding 产出
        {"entity": {"chunk_id": "1001", "content": "温度调节步骤...", "item_name": "..."}},
        # Top 5
    ],
    "hyde_embedding_chunks": [      # ← node_search_embedding_hyde 产出
        {"entity": {"chunk_id": "1001", "content": "温度调节步骤..."}},
        # Top 5（可能和上面有重叠）
    ],
    "web_search_docs": [            # ← node_web_search_mcp 产出
        {"title": "HAK 180 操作手册", "url": "https://...", "snippet": "..."},
        # Top 5
    ]
}
```

#### 节点 5: node_rrf 执行后

```python
{
    # ... 原有字段 ...
    "rrf_chunks": [
        {"chunk_id": "1001", "content": "温度调节步骤...", "title": "操作手册"},
        # RRF 融合排序后的 Top 10，多路命中的文档排前面
    ]
}
```

#### 节点 6: node_rerank 执行后

```python
{
    # ... 原有字段 ...
    "reranked_docs": [
        {"chunk_id": "1001", "content": "温度调节步骤...", "source": "local", "score": 0.95},
        {"chunk_id": None, "content": "...", "source": "web", "score": 0.88},
        # 断崖检测动态截断的结果（最多 10 条）
    ]
}
```

#### 节点 7: node_answer_output 执行后

```python
{
    # ... 原有字段 ...
    "prompt": "根据以下参考内容回答用户问题...",  # 组装的完整 Prompt
    "answer": "调整 HAK180 烫金机转印温度的步骤：1. 打开操作面板...",  # LLM 生成
}
```

---

## 5. 核心代码模块

### 5.1 导入流程 (Data Import Pipeline)

#### 5.1.0 状态定义与节点基类

**`processor/import_process/state.py`** — 定义所有节点共享的 State 结构：

```python
from typing import TypedDict
import copy

class ImportGraphState(TypedDict):
    task_id: str
    is_md_read_enabled: bool
    is_pdf_read_enabled: bool
    local_dir: str
    local_file_path: str
    file_title: str
    pdf_path: str
    md_path: str
    md_content: str
    chunks: list
    item_name: str
    embeddings_content: list

graph_default_state: ImportGraphState = {
    "task_id": "", "is_pdf_read_enabled": False, "is_md_read_enabled": False,
    "local_dir": "", "local_file_path": "", "pdf_path": "", "md_path": "",
    "file_title": "", "md_content": "", "chunks": [], "item_name": "",
    "embeddings_content": []
}

def create_default_state(**overrides) -> ImportGraphState:
    state = copy.deepcopy(graph_default_state)
    state.update(overrides)
    return state
```

**`processor/import_process/node_base.py`** — 所有节点的抽象基类，封装日志、异常处理：

```python
from abc import ABC, abstractmethod
from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState

class NodeBase(ABC):
    name: str = "base_node"

    def __init__(self):
        if self.name == "base_node":
            raise ValueError(f"子类 {self.__class__.__name__} 必须覆盖 name 类属性")

    def __call__(self, state: ImportGraphState) -> ImportGraphState:
        logger.info(f"{'*' * 20}【{self.name}】节点启动{'*' * 20}")
        try:
            state = self.process(state)
            logger.info(f"{'*' * 20}【{self.name}】节点执行完成{'*' * 20}\n")
            return state
        except Exception as e:
            logger.exception(f"【{self.name}】流程执行失败：{str(e)}")
            raise

    @abstractmethod
    def process(self, state: ImportGraphState) -> ImportGraphState:
        pass
```

#### 5.1.1 节点 1：入口节点 (node_entry)

**作用**：判断上传文件类型（PDF/MD），设置路由标记。

```python
import os.path
from os.path import splitext
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger

class NodeEntry(NodeBase):
    name: str = "node_entry"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        local_file_path = state.get("local_file_path", "").strip()
        local_dir = state.get("local_dir", "").strip()
        if not local_file_path:
            raise ValueError("缺失参数：local_file_path")
        if not local_dir:
            raise ValueError("缺失参数：local_dir")

        if local_file_path.endswith(".pdf"):
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = local_file_path
        elif local_file_path.endswith(".md"):
            state["is_md_read_enabled"] = True
            state["md_path"] = local_file_path
        else:
            logger.warning(f"不支持的文件格式：{local_file_path}")

        file_name = os.path.basename(local_file_path)
        state["file_title"] = splitext(file_name)[0]
        return state
```

#### 5.1.2 节点 2：PDF 转 Markdown (node_pdf_to_md)

**作用**：调用 MinerU 云端 API 将 PDF 解析为结构化 Markdown。

> **类比**：MinerU 就像一位专业的「文档数字化员」——你把纸质 PDF 给它，它能把文字、表格、图片的位置和内容都识别出来，整理成一份格式清晰的电子文档。

```python
import shutil, time, zipfile
from pathlib import Path
import requests
from app.conf.mineru_config import mineru_config
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger

class NodePdfToMd(NodeBase):
    name: str = "node_pdf_to_md"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)
        zip_url = self._step_2_upload_and_poll(pdf_path_obj)
        md_path = self._step_3_download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)
        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()
        state["md_path"] = str(md_path)
        state["md_content"] = md_content
        return state

    def _step_1_validate_paths(self, state: ImportGraphState):
        pdf_path = state.get("pdf_path", "").strip()
        local_dir = state.get("local_dir", "").strip()
        if not pdf_path: raise ValueError("缺失参数：pdf_path")
        if not local_dir: raise ValueError("缺失参数：local_dir")
        pdf_path_obj = Path(pdf_path)
        output_dir_obj = Path(local_dir)
        if not pdf_path_obj.exists():
            raise FileNotFoundError(f"PDF文件不存在：{pdf_path_obj.absolute()}")
        if not output_dir_obj.exists():
            output_dir_obj.mkdir(parents=True, exist_ok=True)
        return pdf_path_obj, output_dir_obj

    def _step_2_upload_and_poll(self, pdf_path_obj: Path):
        if not mineru_config.base_url or not mineru_config.api_token:
            raise ValueError("MinerU配置缺失")
        token = mineru_config.api_token
        url = f"{mineru_config.base_url}/file-urls/batch"
        header = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        data = {"files": [{"name": pdf_path_obj.name}], "model_version": "vlm"}
        response = requests.post(url, headers=header, json=data)
        if response.status_code != 200:
            raise RuntimeError(f"获取上传链接失败：{response.status_code}")
        result = response.json()
        if result.get("code") != 0:
            raise RuntimeError(f"接口业务失败：{result}")
        signed_url = result["data"]["file_urls"][0]
        batch_id = result["data"]["batch_id"]

        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(signed_url, data=f)
            if res_upload.status_code != 200:
                raise RuntimeError(f"文件上传失败：{res_upload.status_code}")

        poll_url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
        start_time = time.time()
        timeout_seconds = 600
        poll_interval = 3
        while True:
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                raise TimeoutError(f"任务超时，batch_id：{batch_id}")
            try:
                res_poll = requests.get(url=poll_url, headers=header, timeout=10)
            except Exception as e:
                logger.warning(f"轮询异常，{poll_interval}秒后重试：{str(e)}")
                time.sleep(poll_interval)
                continue
            if res_poll.status_code != 200:
                raise RuntimeError(f"轮询HTTP失败：{res_poll.status_code}")
            poll_data = res_poll.json()
            if poll_data["code"] != 0:
                raise RuntimeError(f"轮询业务错误：{poll_data}")
            extract_results = poll_data["data"]["extract_result"]
            result_item = extract_results[0]
            data_state = result_item["state"]
            if data_state == "done":
                return result_item["full_zip_url"]
            elif data_state == "failed":
                raise RuntimeError(f"解析失败：{result_item.get('err_msg', '未知')}")
            else:
                logger.info(f"处理中... 已耗时{int(elapsed_time)}s，状态：{data_state}")
                time.sleep(poll_interval)

    def _step_3_download_and_extract(self, zip_url: str, output_dir_obj: Path, pdf_stem: str) -> str:
        response = requests.get(zip_url)
        if response.status_code != 200:
            raise RuntimeError(f"ZIP下载失败：{response.status_code}")
        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        extract_target_dir = output_dir_obj / pdf_stem
        if extract_target_dir.exists():
            shutil.rmtree(extract_target_dir)
        extract_target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:
            zip_file_obj.extractall(extract_target_dir)
        target_md_file = extract_target_dir / "full.md"
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")
        target_md_file.rename(new_md_path)
        return str(new_md_path.absolute())
```

#### 5.1.3 节点 3：图片处理 (node_md_img)

**作用**：将 Markdown 中的本地图片上传 MinIO，用多模态模型生成摘要，替换为远程 URL。

> **类比**：这一步就像给文档里的每张图配一个「图说」。因为向量搜索只能搜文字、不能搜图片，所以需要一个"看图说话"的 AI 把图片内容翻译成文字，让图片也能被检索到。

```python
import os, base64, re
from collections import deque
from pathlib import Path
from typing import Tuple, List, Dict
from langchain_core.messages import HumanMessage
from minio import Minio
from minio.deleteobjects import DeleteObject
from app.clients.minio_utils import get_minio_client
from app.conf.minio_config import minio_config
from app.core.load_prompt import load_prompt
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger
from app.lm.lm_utils import get_llm_client
from app.utils.rate_limit_utils import apply_api_rate_limit

class NodeMdImg(NodeBase):
    name: str = "node_md_img"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """核心流程：获取MD内容→扫描图片→生成摘要→上传MinIO并替换→备份保存"""
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)
        if not images_dir.exists():
            return state
        target_images = self._step_2_scan_images(md_content, images_dir)
        if not target_images:
            return state
        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)
        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem, target_images, summaries, md_content)
        new_md_file_name = self._step_5_backup_new_md_file(state['md_path'], new_md_content)
        state["md_content"] = new_md_content
        state["md_path"] = new_md_file_name
        return state

    # ── Step 1: 从 state 提取 MD 内容、文件路径和图片目录 ──
    def _step_1_get_content(self, state: ImportGraphState) -> Tuple[str, Path, Path]:
        """优先从 state 取 md_content，无则从文件读取；自动定位同级的 images 目录"""
        md_path = state.get("md_path", "").strip()
        if not md_path:
            raise ValueError("核心参数md_path缺失")
        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise ValueError(f"MD文件不存在，绝对路径: {md_path_obj.absolute()}")
        if not state["md_content"]:
            with open(md_path_obj, "r", encoding="utf-8") as f:
                md_content = f.read()
            state["md_content"] = md_content
        else:
            md_content = state["md_content"]
        images_dir = md_path_obj.parent / "images"
        return md_content, md_path_obj, images_dir

    # ── Step 2: 扫描 MD 中引用的本地图片，提取上下文 ──
    def _step_2_scan_images(self, md_content: str, images_dir: Path) -> List[Tuple[str, str, Tuple[str, str]]]:
        """遍历 images 目录，仅保留 MD 中实际引用的图片，记录(文件名, 全路径, 上下文)"""
        image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
        target_images = []
        for image_file in os.listdir(images_dir):
            file_ext = os.path.splitext(image_file)[1].lower()
            if file_ext not in image_extensions:
                continue
            img_path = str(images_dir / image_file)
            context = self._find_image_in_md(md_content, image_file)
            if not context:
                continue
            target_images.append((image_file, img_path, context))
        logger.info(f"图片扫描完成，共筛选出 {len(target_images)} 张待处理图片")
        return target_images

    def _find_image_in_md(self, md_content: str, image_file: str, context_len: int = 100) -> Tuple[str, str]:
        """在 MD 中定位图片引用，截取前后各 context_len 个字符作为上下文"""
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
        match = pattern.search(md_content)
        if not match:
            return None
        start, end = match.span()
        pre_text = md_content[max(0, start - context_len):start]
        post_text = md_content[end:min(len(md_content), end + context_len)]
        return pre_text, post_text

    # ── Step 3: 批量调用多模态大模型为每张图片生成中文摘要 ──
    def _step_3_generate_summaries(self, doc_stem: str, target_images: List) -> Dict[str, str]:
        """带速率限制（令牌桶）逐张调用 VLM 生成摘要，防止触发 API 限流"""
        summaries = {}
        request_deque = deque()
        for img_file, image_path, context in target_images:
            apply_api_rate_limit(request_deque, max_requests=10, window_seconds=30)
            summaries[img_file] = self._summarize_image(image_path, root_folder=doc_stem, image_content=context)
        logger.info(f"图片摘要批量生成完成，共处理 {len(summaries)} 张")
        return summaries

    def _summarize_image(self, image_path: str, root_folder: str, image_content: Tuple[str, str]) -> str:
        """单张图片→Base64→调用VLM→返回50字以内中文摘要"""
        prompt_text = load_prompt(name="image_summary", root_folder=root_folder, image_content=image_content)
        with open(image_path, "rb") as img_file:
            base64_image = base64.b64encode(img_file.read()).decode("utf-8")
        messages = [HumanMessage(content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
        ])]
        lvm_client = get_llm_client(model="qwen3-vl-flash")
        response = lvm_client.invoke(messages)
        return response.content.strip().replace("\n", "")

    # ── Step 4: 清理 MinIO 旧目录→上传新图片→替换 MD 引用 ──
    def _step_4_upload_and_replace(self, doc_stem: str, target_images: List,
                                   summaries: Dict[str, str], md_content: str) -> str:
        """上传图片至 MinIO，将 MD 中的本地路径替换为 MinIO 远程 URL 并填入摘要"""
        minio_client = get_minio_client()
        upload_dir = f"{minio_config.minio_img_dir}/{doc_stem}".replace(" ", "")
        self._clean_minio_directory(minio_client, upload_dir)
        urls = self._upload_images_batch(minio_client, upload_dir, target_images)
        image_info = self._merge_summary_and_url(summaries, urls)
        return self._process_md_file(md_content, image_info)

    def _clean_minio_directory(self, minio_client: Minio, prefix: str) -> None:
        """幂等清理 MinIO 指定目录下所有旧文件"""
        objects_to_delete = minio_client.list_objects(bucket_name=minio_config.bucket_name, prefix=prefix, recursive=True)
        delete_list = [DeleteObject(obj.object_name) for obj in objects_to_delete]
        if delete_list:
            for error in minio_client.remove_objects(minio_config.bucket_name, delete_list):
                logger.error(f"MinIO文件删除失败：{error}")

    def _upload_images_batch(self, minio_client: Minio, upload_dir: str, target_images: List) -> Dict[str, str]:
        """批量上传图片至 MinIO，返回 {文件名: 访问URL}"""
        urls = {}
        for img_file, img_path, _ in target_images:
            object_name = f"{upload_dir}/{img_file}"
            if img_url := self._upload_to_minio(minio_client, img_path, object_name):
                urls[img_file] = img_url
        return urls

    def _upload_to_minio(self, minio_client: Minio, local_path: str, object_name: str) -> str | None:
        """上传单张图片并构造 HTTP 访问 URL，失败返回 None"""
        try:
            content_type = f"image/{os.path.splitext(local_path)[1][1:]}"
            minio_client.fput_object(bucket_name=minio_config.bucket_name, object_name=object_name,
                                     file_path=local_path, content_type=content_type)
            object_name = object_name.replace("\\", "%5C")
            protocol = "https" if minio_config.minio_secure else "http"
            return f"{protocol}://{minio_config.endpoint}/{minio_config.bucket_name}/{object_name}"
        except Exception as e:
            logger.error(f"图片上传MinIO失败：{local_path}，{str(e)}")
            return None

    def _merge_summary_and_url(self, summaries: Dict, urls: Dict) -> Dict[str, Tuple[str, str]]:
        """合并摘要和URL，仅保留上传成功的图片，返回 {文件名: (摘要, URL)}"""
        image_info = {}
        for image_file, summary in summaries.items():
            if url := urls.get(image_file):
                image_info[image_file] = (summary, url)
        return image_info

    def _process_md_file(self, md_content: str, image_info: Dict[str, Tuple[str, str]]) -> str:
        """将 MD 中本地图片引用替换为 MinIO 远程引用：![摘要](URL)"""
        for image_file, (summary, new_url) in image_info.items():
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")
            md_content = pattern.sub(lambda m: f"![{summary}]({new_url})", md_content)
        return md_content

    # ── Step 5: 备份为新文件 ──
    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        """原文件名 + _new.md 保存处理后的内容（如 test.md → test_new.md）"""
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"
        with open(new_md_file_name, "w", encoding="utf-8") as f:
            f.write(md_content)
        return new_md_file_name
```

#### 5.1.4 节点 4：文档切分 (node_document_split)

**作用**：按 Markdown 标题层级切分文档，对超长段落递归切分，过短段落合并。

> **类比**：把一本厚书拆成一张张「知识卡片」。每张卡片内容适中（500-2000 字），独立可检索，但又保留了所在章节的上下文标签。

核心切分逻辑：

```python
import re
from typing import Tuple, List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger

DEFAULT_MAX_CONTENT_LENGTH = 2000
MIN_CONTENT_LENGTH = 500

class NodeDocumentSplit(NodeBase):
    name: str = "node_document_split"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """按标题初次切分→长切短合→状态更新"""
        content, file_title = self._step_1_get_inputs(state)
        sections, title_count, lines_count = self._step_2_split_by_titles(content, file_title)
        sections = self._step_3_handle_no_title(content, sections, title_count, file_title)
        sections = self._step_4_refine_chunks(sections)
        self._step_5_print_stats(lines_count, sections)
        self._step_6_backup(state, sections)
        state["chunks"] = sections
        return state

    # ── Step 1: 从 state 提取 md_content 和 file_title，统一换行符 ──
    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, str]:
        """提取并标准化输入：\r\n → \n，消除平台差异"""
        file_title = state.get("file_title", "")
        if not file_title:
            raise ValueError("核心参数file_title缺失")
        md_content = state.get("md_content", "")
        if not md_content:
            raise ValueError("核心参数md_content缺失")
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
        return md_content, file_title

    # ── Step 2: 按 Markdown 标题（#/##/###）初次切分，跳过代码块内伪标题 ──
    def _step_2_split_by_titles(self, content: str, file_title: str) -> Tuple[List[Dict[str, str]], int, int]:
        """逐行解析：识别标题行→flush 上一个章节→开始新章节；代码块内的 # 不视为标题"""
        title_pattern = r'\s*#{1,6}\s+.+'
        lines = content.split("\n")
        sections = []
        title_count = 0
        current_title = ""
        current_lines = []
        in_code_block = False

        def _flush_section():
            if not current_lines:
                return
            sections.append({"title": current_title, "content": "\n".join(current_lines), "file_title": file_title})

        for line in lines:
            stripped_line = line.strip()
            code_block_marker_match = re.match(r'^(`{3,}|~{3,})$', stripped_line)
            if code_block_marker_match:
                marker = code_block_marker_match.group(1)
                if not in_code_block:
                    in_code_block = True
                    code_block_start_marker = marker
                elif in_code_block and stripped_line == code_block_start_marker:
                    in_code_block = False
                    code_block_start_marker = None
                current_lines.append(line)
                continue
            is_valid_title = (not in_code_block) and re.match(title_pattern, line)
            if is_valid_title:
                _flush_section()
                current_title = stripped_line
                current_lines = [current_title]
                title_count += 1
            else:
                current_lines.append(line)
        _flush_section()
        return sections, title_count, len(lines)

    # ── Step 3: 无标题兜底 ──
    def _step_3_handle_no_title(self, content: str, sections: List, title_count: int, file_title: str) -> List:
        """若全文没有标题，将整篇当作一个「无标题」章节"""
        if title_count == 0:
            return [{"title": "无标题", "content": content, "file_title": file_title}]
        return sections

    # ── Step 4: 精细化：超长递归切分 → 过短合并 → 父标题兜底 ──
    def _step_4_refine_chunks(self, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """分三阶段处理：1)超长章节按段落/句子切分 2)同标题短chunk合并 3)保证parent_title字段存在"""
        refined_split = []
        for sec in sections:
            refined_split.extend(self._split_long_section(sec))
        final_sections = self._merge_short_sections(refined_split)
        for sec in final_sections:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title") or ""
        return final_sections

    def _split_long_section(self, section: Dict[str, str]) -> List[Dict[str, str]]:
        """超长章节按「段落→句子→标点」递归切分（LangChain RecursiveCharacterTextSplitter），保留父标题"""
        content = section.get("content", "")
        if len(content) <= DEFAULT_MAX_CONTENT_LENGTH:
            return [section]
        title = section.get("title", "")
        prefix = f"{title}\n\n" if title else ""
        available_len = DEFAULT_MAX_CONTENT_LENGTH - len(prefix)
        if available_len <= 0:
            return [section]
        body = content
        if title and body.lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_len, chunk_overlap=0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
        )
        sub_sections = []
        for idx, chunk in enumerate(splitter.split_text(body), start=1):
            text = chunk.strip()
            if not text:
                continue
            full_text = (prefix + text).strip()
            sub_sections.append({
                "title": f"{title}-{idx}" if title else f"chunk-{idx}",
                "content": full_text, "parent_title": title,
                "part": idx, "file_title": section.get("file_title"),
            })
        return sub_sections

    def _merge_short_sections(self, sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if not sections:
            return []
        merged_sections = []
        current_chunk = None
        for sec in sections:
            if current_chunk is None:
                current_chunk = sec
                continue
            is_current_short = len(current_chunk["content"]) < MIN_CONTENT_LENGTH
            is_same_parent = current_chunk.get("parent_title") == sec.get("parent_title")
            if is_current_short and is_same_parent:
                parent_title = sec.get("parent_title", "")
                next_content = sec["content"]
                if parent_title and next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()
                current_chunk["content"] += "\n\n" + next_content
                if "part" in sec:
                    current_chunk["part"] = sec["part"]
            else:
                merged_sections.append(current_chunk)
                current_chunk = sec
        if current_chunk is not None:
            merged_sections.append(current_chunk)
        return merged_sections

    # ── Step 5: 输出切分统计日志 ──
    def _step_5_print_stats(self, lines_count: int, sections: List[Dict[str, str]]) -> None:
        """打印原始行数、最终 Chunk 数量等统计信息"""
        logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        logger.info(f"MD原始文本总行数：{lines_count}")
        logger.info(f"最终生成Chunk数量：{len(sections)}")

    # ── Step 6: 本地 JSON 备份 ──
    def _step_6_backup(self, state: ImportGraphState, sections: List[Dict[str, str]]) -> None:
        """将最终 chunks 列表写入 md_path 同级的 chunks.json，方便排查"""
        try:
            backup_path = Path(state["md_path"]).parent / "chunks.json"
            with open(backup_path, "w", encoding="utf-8") as f:
                json.dump(sections, f, ensure_ascii=False, indent=2)
            logger.info(f"Chunk结果备份成功：{backup_path}")
        except Exception as e:
            logger.error(f"Chunk结果备份失败：{str(e)}", exc_info=False)
```

#### 5.1.5 节点 5：主体识别 (node_item_name_recognition)

**作用**：用 LLM 识别文档描述的商品/产品名称，生成商品名的稠密+稀疏向量并存入 Milvus。

```python
import json
from typing import List, Tuple, Dict
from langchain_core.messages import SystemMessage, HumanMessage
from pymilvus import DataType
from app.clients.milvus_utils import get_milvus_client
from app.core.load_prompt import load_prompt
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.milvus_utils import escape_milvus_string
from app.core.logger import logger

DEFAULT_ITEM_NAME_CHUNK_K = 5
CONTEXT_TOTAL_MAX_CHARS = 2500

class NodeItemNameRecognition(NodeBase):
    name: str = "node_item_name_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """核心流程：提取chunks→构建LLM上下文→识别商品名→回填→生成向量→存入Milvus"""
        file_title, chunks = self._step_1_get_inputs(state)
        context = self._step_2_build_context(chunks)
        item_name = self._step_3_call_llm(file_title, context)
        self._step_4_update_chunks(state, chunks, item_name)
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)
        self._step_6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)
        return state

    # ── Step 1: 提取 file_title 和 chunks 并校验 ──
    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, List[Dict]]:
        """校验 file_title 和 chunks 的非空性与类型"""
        file_title = state.get("file_title", "")
        if not file_title:
            raise ValueError("核心参数file_title缺失")
        chunks = state.get("chunks", [])
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("核心参数chunks为空或非列表类型")
        return file_title, chunks

    # ── Step 2: 取前 K 个切片构建 LLM 识别上下文 ──
    def _step_2_build_context(self, chunks: List[Dict]) -> str:
        """拼接待识别文本片段，控制总字符数在 CONTEXT_TOTAL_MAX_CHARS 以内"""
        parts: List[str] = []
        total_chars = 0
        for idx, chunk in enumerate(chunks[:DEFAULT_ITEM_NAME_CHUNK_K], start=1):
            chunk_title = chunk.get("title", "").strip()
            chunk_content = chunk.get("content", "").strip()
            piece = f"【切片{idx}】\n标题：{chunk_title}\n内容：{chunk_content}"
            parts.append(piece)
            total_chars += len(piece)
            if total_chars > CONTEXT_TOTAL_MAX_CHARS:
                break
        context = "\n\n".join(parts).strip()
        return context[:CONTEXT_TOTAL_MAX_CHARS]

    # ── Step 3: 调用 LLM 识别商品名称 ──
    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        """LLM 提取商品名+清洗，失败/空值则回退为 file_title"""
        if not context:
            return file_title
        try:
            human_prompt = load_prompt("item_name_recognition", file_title=file_title, context=context)
            system_prompt = load_prompt("product_recognition_system")
            llm = get_llm_client(json_mode=False)
            if not llm:
                return file_title
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            resp = llm.invoke(messages)
            item_name = (resp.content or "").strip().replace(" ", "").replace("\n", "")
            return item_name if item_name else file_title
        except Exception as e:
            logger.exception(f"LLM识别失败：{str(e)}")
            return file_title

    # ── Step 4: 回填 item_name 到 state 和所有 chunk ──
    def _step_4_update_chunks(self, state, chunks: List[Dict], item_name: str):
        """将识别结果同步写入 state["item_name"] 及每个 chunk["item_name"]"""
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name
        state["chunks"] = chunks

    # ── Step 5: 为商品名生成 BGE-M3 稠密+稀疏双向量 ──
    def _step_5_generate_vectors(self, item_name: str) -> Tuple[List, Dict]:
        """调用 generate_embeddings 生成 1024维稠密向量 + 稀疏词权重向量"""
        if not item_name:
            raise ValueError("商品名称为空，无法生成向量")
        vector_result = generate_embeddings([item_name])
        if vector_result and "dense" in vector_result and "sparse" in vector_result:
            return vector_result["dense"][0], vector_result["sparse"][0]
        raise RuntimeError(f"向量生成工具返回空结果，无法为 [{item_name}] 生成双向量")

    # ── Step 6: 商品名+双向量存入 Milvus（含幂等：先删后插） ──
    def _step_6_save_to_milvus(self, state, file_title, item_name, dense_vector, sparse_vector):
        collection_name = "kb_item_names"  # 从配置读取
        client = get_milvus_client()
        if not client:
            return
        if not client.has_collection(collection_name=collection_name):
            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)
            schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
            schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            index_params = client.prepare_index_params()
            index_params.add_index(field_name="dense_vector", index_type="IVF_FLAT", metric_type="COSINE", params={"nlist": 128})
            index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
                                   params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"})
            client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)

        safe_item_name = escape_milvus_string(item_name)
        client.delete(collection_name=collection_name, filter=f'item_name=="{safe_item_name}"')
        data = {"file_title": file_title, "item_name": item_name, "dense_vector": dense_vector, "sparse_vector": sparse_vector}
        client.insert(collection_name=collection_name, data=[data])
        state["item_name"] = item_name
```

#### 5.1.6 节点 6：向量化 (node_bge_embedding)

**作用**：用 BGE-M3 模型为每个 chunk 生成稠密+稀疏双向量。

> **关于 BGE-M3 双向量**：就像一个侦探办案既看"整体印象"（稠密向量：这段话在讲什么主题），又查"关键线索"（稀疏向量：出现了哪些重要关键词）。两个角度结合，检索才又准又全。

```python
from typing import List, Dict
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.lm.embedding_utils import generate_embeddings
from app.core.logger import logger

class NodeBgeEmbedding(NodeBase):
    name: str = "node_bge_embedding"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """校验输入 → 批量向量化 → 更新 state"""
        texts_to_embed = self._step_1_validate_input(state)
        output_data = self._step_2_generate_embeddings(texts_to_embed)
        state['chunks'] = output_data
        return state

    # ── Step 1: 校验 chunks 为非空列表 ──
    def _step_1_validate_input(self, state: ImportGraphState) -> List[Dict]:
        """提取并校验 chunks 数据有效性"""
        texts_to_embed = state.get("chunks")
        if not isinstance(texts_to_embed, list) or not texts_to_embed:
            raise ValueError("错误: 无有效文本切片数据，无法执行向量化处理")
        logger.info(f"待处理文本切片数量：{len(texts_to_embed)}")
        return texts_to_embed

    # ── Step 2: 分批生成稠密+稀疏双向量 ──
    def _step_2_generate_embeddings(self, texts_to_embed: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """每批 batch_size 条，拼接 item_name+content 后调用 BGE-M3"""
        output_data = []
        batch_size = 5
        total = len(texts_to_embed)
        for i in range(0, total, batch_size):
            batch_texts = texts_to_embed[i:i + batch_size]
            input_texts = []
            for doc in batch_texts:
                item_name = doc.get("item_name", "")
                content = doc.get("content", "")
                text = f"{item_name}\n{content}" if item_name else content
                input_texts.append(text)
            docs_embeddings = generate_embeddings(input_texts)
            if not docs_embeddings:
                raise RuntimeError(f"批次 {i+1}-{min(i+batch_size, total)} 向量生成失败")
            for j, doc in enumerate(batch_texts):
                item = doc.copy()
                item["dense_vector"] = docs_embeddings["dense"][j]
                item["sparse_vector"] = docs_embeddings["sparse"][j]
                output_data.append(item)
        return output_data
```

#### 5.1.7 节点 7：存入 Milvus (node_import_milvus)

**作用**：将带向量的 chunks 批量插入 Milvus，含幂等性处理（先删后插）。

```python
from typing import Dict, Any, List
from pymilvus import DataType
from app.clients.milvus_utils import get_milvus_client
from app.conf.milvus_config import milvus_config
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportGraphState
from app.utils.milvus_utils import escape_milvus_string
from app.core.logger import logger

class NodeImportMilvus(NodeBase):
    name: str = "node_import_milvus"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """校验输入→准备集合→幂等清理→批量插入→回填 chunk_id"""
        chunks_json_data, vector_dimension = self._step_1_check_input(state)
        client = self._step_2_prepare_collection(vector_dimension)
        self._step_3_clean_old_data(client, chunks_json_data)
        updated_chunks = self._step_4_insert_data(client, chunks_json_data)
        state["chunks"] = updated_chunks
        return state

    # ── Step 1: 校验 chunks 非空、含 dense_vector/sparse_vector，提取向量维度 ──
    def _step_1_check_input(self, state: Dict[str, Any]) -> tuple:
        """验证切片有效性及双向量字段完整性"""
        chunks = state.get("chunks")
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("核心参数chunks为空或非列表类型")
        first_chunk = chunks[0]
        if 'dense_vector' not in first_chunk:
            raise ValueError("数据中缺失dense_vector字段")
        if 'sparse_vector' not in first_chunk:
            raise ValueError("数据中缺失sparse_vector字段")
        vector_dimension = len(first_chunk['dense_vector'])
        item_name = first_chunk.get('item_name', '未知商品名')
        logger.info(f"Milvus入库校验通过：{len(chunks)}条 | 维度:{vector_dimension} | 商品:{item_name}")
        return chunks, vector_dimension

    # ── Step 2: 连接 Milvus，集合不存在则自动创建 Schema+索引 ──
    def _step_2_prepare_collection(self, vector_dimension: int):
        """获取 Milvus 客户端，若 kb_chunks 集合不存在则创建"""
        collection_name = milvus_config.chunks_collection
        if not collection_name:
            raise ValueError("未配置CHUNKS_COLLECTION集合名称")
        client = get_milvus_client()
        if not client:
            raise ValueError("Milvus 连接失败")
        if not client.has_collection(collection_name=collection_name):
            self._create_collection(client, collection_name, vector_dimension)
        return client

    def _create_collection(self, client, collection_name: str, vector_dimension: int):
        """创建 Milvus 集合：自增主键+双向量字段+AUTOINDEX索引"""
        schema = client.create_schema(auto_id=True, enable_dynamic_fields=True)
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="part", datatype=DataType.INT8)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dimension)
        index_params = client.prepare_index_params()
        index_params.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
        index_params.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
                               params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"})
        client.create_collection(collection_name=collection_name, schema=schema, index_params=index_params)

    # ── Step 3: 基于 item_name 删除旧数据（幂等设计） ──
    def _step_3_clean_old_data(self, client, chunks_json_data: List[Dict[str, Any]]):
        """提取所有 item_name 并去重，逐个删除 Milvus 中旧切片"""
        item_names = sorted({str(x.get("item_name", "")).strip()
                             for x in chunks_json_data or []
                             if str(x.get("item_name", "")).strip()})
        if not item_names:
            return
        for i_name in item_names:
            self._clear_chunks_by_item_name(client, i_name)

    def _clear_chunks_by_item_name(self, client, item_name: str):
        """按 item_name 删除 Milvus 中的旧数据，过滤表达式防止特殊字符错误"""
        safe_item_name = escape_milvus_string(item_name)
        client.delete(collection_name=milvus_config.chunks_collection, filter=f'item_name == "{safe_item_name}"')

    # ── Step 4: 批量插入 + 回填 Milvus 自增 chunk_id ──
    def _step_4_insert_data(self, client, chunks_json_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        data_to_insert = []
        for item in chunks_json_data:
            item_copy = item.copy()
            if "part" not in item_copy:
                item_copy["part"] = 0
            data_to_insert.append(item_copy)
        insert_result = client.insert(collection_name=milvus_config.chunks_collection, data=data_to_insert)
        inserted_ids = insert_result.get('ids', [])
        if inserted_ids:
            for idx, item in enumerate(chunks_json_data):
                item['chunk_id'] = str(inserted_ids[idx])
        return chunks_json_data
```

#### 5.1.8 导入工作流主图

```python
from dotenv import load_dotenv
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from typing import Optional
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.import_process.agent.nodes.node_entry import NodeEntry
from app.import_process.agent.nodes.node_pdf_to_md import NodePdfToMd
from app.import_process.agent.nodes.node_md_img import NodeMdImg
from app.import_process.agent.nodes.node_document_split import NodeDocumentSplit
from app.import_process.agent.nodes.node_item_name_recognition import NodeItemNameRecognition
from app.import_process.agent.nodes.node_bge_embedding import NodeBgeEmbedding
from app.import_process.agent.nodes.node_import_milvus import NodeImportMilvus

load_dotenv()

class KBImportWorkflow:
    def __init__(self):
        self.workflow = StateGraph(ImportGraphState)
        self._init_nodes()
        self._register_nodes()
        self._setup_routes()
        self._compiled_app: Optional[object] = None

    def _init_nodes(self):
        self.node_entry = NodeEntry()
        self.node_pdf_to_md = NodePdfToMd()
        self.node_md_img = NodeMdImg()
        self.node_document_split = NodeDocumentSplit()
        self.node_item_name_recognition = NodeItemNameRecognition()
        self.node_bge_embedding = NodeBgeEmbedding()
        self.node_import_milvus = NodeImportMilvus()

    def _register_nodes(self):
        for name in ["node_entry", "node_pdf_to_md", "node_md_img", "node_document_split",
                      "node_item_name_recognition", "node_bge_embedding", "node_import_milvus"]:
            self.workflow.add_node(name, getattr(self, name))

    def _route_after_entry(self, state: ImportGraphState) -> str:
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            return END

    def _setup_routes(self):
        self.workflow.set_entry_point("node_entry")
        self.workflow.add_conditional_edges("node_entry", self._route_after_entry,
            {"node_pdf_to_md": "node_pdf_to_md", "node_md_img": "node_md_img", END: END})
        self.workflow.add_edge("node_pdf_to_md", "node_md_img")
        self.workflow.add_edge("node_md_img", "node_document_split")
        self.workflow.add_edge("node_document_split", "node_item_name_recognition")
        self.workflow.add_edge("node_item_name_recognition", "node_bge_embedding")
        self.workflow.add_edge("node_bge_embedding", "node_import_milvus")
        self.workflow.add_edge("node_import_milvus", END)

    def compile(self):
        if not self._compiled_app:
            self._compiled_app = self.workflow.compile()
        return self._compiled_app

    def run(self, initial_state: ImportGraphState, stream: bool = False):
        if not self._compiled_app:
            self.compile()
        if stream:
            return self._compiled_app.stream(initial_state)
        else:
            return self._compiled_app.invoke(initial_state)

    @classmethod
    def create_and_run(cls, initial_state: ImportGraphState, stream: bool = False):
        workflow = cls()
        return workflow.run(initial_state, stream)
```

### 5.2 检索流程 (Query Pipeline)

#### 5.2.0 状态定义

```python
from typing import List, TypedDict
import copy

class QueryGraphState(TypedDict):
    task_id: str
    session_id: str
    original_query: str
    rewritten_query: str
    item_names: List[str]
    embedding_chunks: list
    hyde_embedding_chunks: list
    web_search_docs: list
    rrf_chunks: list
    reranked_docs: list
    prompt: str
    answer: str
    history: list
    is_stream: bool
```

#### 5.2.1 节点 1：产品确认 (node_item_name_confirm)

**作用**：结合历史对话提取商品名，在 Milvus 商品向量库中比对确认。若无法确认则生成反问引导用户选择。

**确认策略（类比招聘面试）**：
- **> 0.85 分**：简历和岗位完美匹配 → 直接录用（确认该商品）
- **0.6 ~ 0.85 分**：简历还行但不够确定 → 进入候选名单（反问用户选哪个）
- **< 0.6 分**：简历不匹配 → 直接淘汰（拒识回复）

```python
from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from app.clients.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.core.load_prompt import load_prompt
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

class NodeItemNameConfirm(NodeBase):
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """校验参数→读历史→保存用户消息→LLM提取商品名→向量库比对→确认分支→写历史"""
        session_id, original_query = self._step_1_validate_param(state)
        history = get_recent_messages(session_id)
        state["history"] = history
        message_id = save_chat_message(session_id, "user", original_query)
        extract_res = self._step_4_extract_info(original_query, history)
        item_names = extract_res.get("item_names", [])
        rewritten_query = extract_res.get("rewritten_query", original_query)
        state["rewritten_query"] = rewritten_query
        state["item_names"] = item_names
        align_result = {}
        if len(item_names) > 0:
            query_results = self._step_5_vectorize_and_query(item_names)
            align_result = self._step_6_align_item_names(query_results)
        state = self._step_7_check_confirmation(state, align_result, history)
        self._step_8_write_history(state, session_id, rewritten_query, message_id)
        return state

    # ── Step 1: 校验 session_id 和 original_query ──
    def _step_1_validate_param(self, state: QueryGraphState) -> Tuple[str, str]:
        """确保核心参数存在且非空"""
        session_id = state.get("session_id") or "".strip()
        if not session_id:
            raise ValueError("核心参数session_id缺失")
        original_query = state.get("original_query") or "".strip()
        if not original_query:
            raise ValueError("核心参数original_query缺失")
        return session_id, original_query

    # ── Step 4: LLM 提取商品名称 + 改写问题 ──
    def _step_4_extract_info(self, query, history) -> Dict:
        """结合历史对话让 LLM 提取 item_names 列表并重写完整问题（指代消歧）"""
        try:
            client = get_llm_client(json_mode=True)
            history_text = ""
            for msg in history:
                history_text += f"{msg['role']}: {msg['text']}\n"
            prompt = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=query)
            messages = [SystemMessage(content="你是一个专业的客服助手，擅长理解用户意图和提取关键信息。"),
                        HumanMessage(content=prompt)]
            response = client.invoke(messages)
            content = response.content
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")
            result = json.loads(content)
            if "item_names" not in result:
                result["item_names"] = []
            if "rewritten_query" not in result:
                result["rewritten_query"] = query
            return result
        except Exception as e:
            logger.error(f"LLM提取失败: {e}")
            return {"item_names": [], "rewritten_query": query}

    # ── Step 5: BGE-M3 向量化 + Milvus 混合搜索 ──
    def _step_5_vectorize_and_query(self, item_names) -> List[Dict]:
        """为每个提取的商品名生成双向量，在 kb_item_names 集合中搜索 Top5"""
        results = []
        client = get_milvus_client()
        if not client:
            return results
        collection_name = milvus_config.item_name_collection
        embeddings = generate_embeddings(item_names)
        for i in range(len(item_names)):
            try:
                dense_vector = embeddings.get("dense")[i]
                sparse_vector = embeddings.get("sparse")[i]
                reqs = create_hybrid_search_requests(dense_vector=dense_vector, sparse_vector=sparse_vector, limit=5)
                search_res = hybrid_search(client=client, collection_name=collection_name, reqs=reqs,
                                           ranker_weights=(0.8, 0.2), limit=5,
                                           norm_score=True, output_fields=["item_name"])
                matches = []
                if search_res and len(search_res) > 0:
                    for hit in search_res[0]:
                        matches.append({"item_name": hit.get("entity", {}).get("item_name"),
                                        "score": hit.get("distance")})
                results.append({"extracted_name": item_names[i], "matches": matches})
            except Exception as e:
                logger.error(f"查询商品名 '{item_names[i]}' 时出错: {e}")
        return results

    # ── Step 6: 根据相似度评分对齐确认/候选 ──
    def _step_6_align_item_names(self, query_results) -> dict:
        """规则：>0.85确认 | 0.6~0.85候选 | <0.6丢弃"""
        confirmed_item_names = []
        options = []
        for res in query_results:
            extracted_name = (res.get("extracted_name", "") or "").strip()
            matches = res.get("matches", []) or []
            if not matches:
                continue
            high = [m for m in matches if m.get("score", 0) > 0.85]
            mid = [m for m in matches if m.get("score", 0) >= 0.6]
            if len(high) == 1:
                confirmed_item_names.append(high[0].get("item_name"))
                continue
            if len(high) > 1:
                picked = None
                if extracted_name:
                    for m in high:
                        if m.get("item_name") == extracted_name:
                            picked = m
                            break
                if not picked:
                    picked = high[0]
                confirmed_item_names.append(picked.get("item_name"))
                continue
            if len(mid) > 0:
                for m in mid[:5]:
                    options.append(m.get("item_name"))
        return {"confirmed_item_names": list(set(confirmed_item_names)), "options": list(set(options))}

    # ── Step 7: 检查确认状态，分三种分支处理 ──
    def _step_7_check_confirmation(self, state, align_result, history):
        """分支A:已确认→更新item_names | 分支B:有候选→生成反问 | 分支C:无结果→拒识"""
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])
        if confirmed:
            ids_to_update = [str(msg.get("_id")) for msg in history if not msg.get("item_names") and msg.get("_id")]
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)
            state["item_names"] = confirmed
            if (state.get("answer", "") or "").strip():
                state["answer"] = ""
            return state
        if options:
            options_str = "、".join(options[:3])
            state["answer"] = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            state["item_names"] = []
            return state
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    # ── Step 8: 写入 MongoDB 历史记录 ──
    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        """保存助手回答（如有）+ 更新用户原始消息的 rewritten_query 和 item_names"""
        if state.get("answer"):
            save_chat_message(session_id=session_id, role="assistant", text=state["answer"],
                              rewritten_query="", item_names=state.get("item_names", []))
        save_chat_message(session_id=session_id, role="user", text=state["original_query"],
                          rewritten_query=rewritten_query, item_names=state.get("item_names", []),
                          message_id=message_id)
        return state
```

#### 5.2.2 节点 2：向量检索 (node_search_embedding)

**作用**：将改写后的问题向量化，在 Milvus 中执行混合检索（稠密 80% + 稀疏 20%），返回 Top 5 切片。

```python
from app.clients.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from app.conf.milvus_config import milvus_config
from app.lm.embedding_utils import generate_embeddings
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

class NodeSearchEmbedding(NodeBase):
    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        try:
            query = state.get("rewritten_query")
            item_names = state.get("item_names")
            embeddings = generate_embeddings([query])
            dense_vec = embeddings.get("dense")[0]
            sparse_vec = embeddings.get("sparse")[0]
            collection_name = milvus_config.chunks_collection
            expr = None
            if item_names:
                quoted = ", ".join(f'"{v}"' for v in item_names)
                expr = f"item_name in [{quoted}]"
            reqs = create_hybrid_search_requests(dense_vector=dense_vec, sparse_vector=sparse_vec, expr=expr, limit=10)
            client = get_milvus_client()
            res = hybrid_search(client=client, collection_name=collection_name, reqs=reqs,
                                ranker_weights=(0.8, 0.2), norm_score=True, limit=5,
                                output_fields=["chunk_id", "content", "item_name"])
            return {"embedding_chunks": res[0] if res else []}
        except Exception as e:
            logger.exception(f"向量搜索失败: {e}")
            return {}
```

#### 5.2.3 节点 3：HyDE 假设文档检索 (node_search_embedding_hyde)

**作用**：先让 LLM "脑补"一个理想答案，再用这个答案去向量库检索。

> **类比**：你想找红烧肉的菜谱，但只说了"怎么做红烧肉？"。HyDE 的做法是让 LLM 先"脑补"一份完整菜谱（"红烧肉需要五花肉切块、焯水、炒糖色、加酱油炖煮..."），然后用这份脑补的详细内容去搜资料库，命中率远高于用"怎么做红烧肉"这 6 个字直接搜。

```python
from app.clients.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from app.conf.milvus_config import milvus_config
from app.core.load_prompt import load_prompt
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

class NodeSearchEmbeddingHyde(NodeBase):
    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        rewritten_query = state.get("rewritten_query")
        item_names = state.get("item_names")
        try:
            hyde_doc = self._step_1_create_hyde_doc(rewritten_query)
            res = self._step_2_search_embedding_hyde(rewritten_query, hyde_doc, item_names)
            return {"hyde_embedding_chunks": res[0] if res else [], "hyde_doc": hyde_doc}
        except Exception as e:
            logger.exception(f"HyDE检索失败: {e}")
            return {}

    # ── Step 1: LLM 生成假设性文档 ──
    def _step_1_create_hyde_doc(self, rewritten_query: str) -> str:
        """让 LLM 基于用户问题脑补一份理想答案，用于增强检索语义"""
        llm = get_llm_client()
        hyde_prompt = load_prompt("hyde_prompt", rewritten_query=rewritten_query)
        response = llm.invoke(hyde_prompt)
        return response.content

    # ── Step 2: 拼接 问题+假设文档 → 向量化 → 混合检索 ──
    def _step_2_search_embedding_hyde(self, rewritten_query, hyde_doc, item_names=None, top_k=5):
        """rewritten_query + hyde_doc 拼接后生成双向量，在 Milvus 中混合检索"""
        combined_text = rewritten_query + " " + hyde_doc
        embeddings = generate_embeddings([combined_text])
        dense_vec = embeddings.get("dense")[0]
        sparse_vec = embeddings.get("sparse")[0]
        collection_name = milvus_config.chunks_collection
        expr = None
        if item_names:
            quoted = ", ".join(f'"{v}"' for v in item_names)
            expr = f"item_name in [{quoted}]"
        reqs = create_hybrid_search_requests(dense_vector=dense_vec, sparse_vector=sparse_vec, expr=expr, limit=10)
        client = get_milvus_client()
        return hybrid_search(client=client, collection_name=collection_name, reqs=reqs,
                             ranker_weights=(0.8, 0.2), norm_score=True, limit=top_k,
                             output_fields=["chunk_id", "content", "item_name"])
```

#### 5.2.4 节点 4：网络搜索 (node_web_search_mcp)

**作用**：通过阿里云百炼 MCP 协议调用联网搜索，获取互联网实时信息补充知识库。

```python
import asyncio, json
from agents.mcp import MCPServerStreamableHttp
from app.conf.bailian_mcp_config import mcp_config
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

class NodeWebSearchMcp(NodeBase):
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        query = state.get("rewritten_query", "")
        docs = []
        if query:
            result = asyncio.run(self._mcp_call(query))
            if result:
                pages = json.loads(result.content[0].text).get("pages") or []
                for item in pages:
                    snippet = (item.get("snippet") or "").strip()
                    url = (item.get("url") or "").strip()
                    title = (item.get("title") or "").strip()
                    if not snippet:
                        continue
                    docs.append({"title": title, "url": url, "snippet": snippet})
        return {"web_search_docs": docs} if docs else {}

    async def _mcp_call(self, query):
        search_mcp = MCPServerStreamableHttp(
            name="search_mcp",
            params={"url": mcp_config.mcp_base_url, "headers": {"Authorization": f"Bearer {mcp_config.api_key}"}, "timeout": 10},
            cache_tools_list=True, max_retry_attempts=3,
        )
        try:
            await search_mcp.connect()
            result = await search_mcp.call_tool(tool_name="bailian_web_search", arguments={"query": query, "count": 5})
            return result
        finally:
            await search_mcp.cleanup()
```

#### 5.2.5 节点 5：RRF 倒数排名融合 (node_rrf)

**作用**：将向量检索和 HyDE 检索的结果用 RRF 算法融合排序。

> **RRF 类比**：假设你参加全能比赛，裁判 A 评你第 1 名，裁判 B 评你第 3 名。RRF 不看具体分数（因为不同裁判打分标准不同），只看排名。公式 `1/(k+rank)` 中的 `k=60` 是"缓冲垫"——让第 1 名和第 2 名的分数差距不过大，保证多路评分的公平性。

```python
from typing import List, Dict, Any, Tuple
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

class NodeRrf(NodeBase):
    name: str = "node_rrf"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """获取多路检索结果→统一格式→RRF加权融合→更新state"""
        vector_search_chunks = state.get('embedding_chunks') or []
        hyde_search_chunks = state.get('hyde_embedding_chunks') or []
        search_source = {
            "vector_search_result": (self._normalize_input(vector_search_chunks), 1.0),
            "hyde_search_result": (self._normalize_input(hyde_search_chunks), 1.0)
        }
        rrf_inputs = list(search_source.values())
        rrf_merge_results = self._rrf_merge(rrf_inputs, k=60, max_results=10)
        rrf_chunks = [doc for doc, _ in rrf_merge_results]
        state['rrf_chunks'] = rrf_chunks
        return state

    # ── 统一各路检索结果的字段结构 ──
    def _normalize_input(self, rrf_input: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """提取每个 docs 中的 entity 字段，统一为相同结构"""
        diff_path_result = []
        if not rrf_input:
            return []
        for doc in rrf_input:
            if not isinstance(doc, dict):
                continue
            entity = doc.get('entity')
            if not entity:
                continue
            diff_path_result.append(entity)
        return diff_path_result

    # ── RRF 核心算法：score += weight / (k + rank) ──
    def _rrf_merge(self, rrf_inputs, k: int = 60, max_results: int = None) -> List[Tuple[Dict[str, Any], float]]:
        """多路排名融合：遍历每路结果，按 chunk_id 累加 RRF 分数，降序返回"""
        chunk_scores = {}
        chunk_data = {}
        for rrf_input, weight in rrf_inputs:
            for rank, doc in enumerate(rrf_input, start=1):
                chunk_id = doc.get('chunk_id')
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
                chunk_data.setdefault(chunk_id, doc)
        sorted_results = sorted(
            [(chunk_data[cid], score) for cid, score in chunk_scores.items()],
            key=lambda x: x[1], reverse=True
        )
        return sorted_results[:max_results] if max_results else sorted_results
```

#### 5.2.6 节点 6：Rerank 重排序 (node_rerank)

**作用**：合并 RRF 结果和网络搜索结果，用 Reranker 模型精排，并通过「断崖检测」动态截断。

> **断崖检测类比**：考试排名，前 3 名成绩 95、93、89，第 4 名突然掉到 71 —— 这就是"断崖"。与其固定取前 5 名让低分文档混入，不如在断崖处动态截断，只取真正的"优等生"。

```python
from typing import List, Dict, Any
from app.lm.reranker_http_utils import rerank_documents
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.core.logger import logger

RERANK_MAX_TOPK: int = 10
RERANK_MIN_TOPK: int = 3
RERANK_GAP_ABS: float = 0.5
RERANK_GAP_RATIO: float = 0.25

class NodeRerank(NodeBase):
    name: str = "node_rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """合并本地+网络文档→Reranker精排→断崖动态截断"""
        user_query = state.get('rewritten_query', '') or state.get('original_query', '')
        merged_multi_docs = self._merge_multi_source_docs(state)
        reranked_docs = self._rerank_merged_docs(user_query, merged_multi_docs)
        cutoff_docs = self._cliff_cutoff(reranked_docs)
        state['reranked_docs'] = cutoff_docs
        return state

    # ── 合并 RRF 结果和网络搜索结果为统一格式 ──
    def _merge_multi_source_docs(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        """本地文档+网络文档统一为 {content, title, chunk_id, url, source}"""
        final_docs = []
        for rrf_doc in (state.get('rrf_chunks') or []):
            if not isinstance(rrf_doc, dict):
                continue
            final_docs.append({"content": rrf_doc.get('content'), "title": rrf_doc.get('title'),
                                "chunk_id": rrf_doc.get('chunk_id'), "url": "", "source": "local"})
        for web_doc in (state.get('web_search_docs') or []):
            if not isinstance(web_doc, dict):
                continue
            final_docs.append({"content": web_doc.get('snippet'), "title": web_doc.get('title'),
                                "chunk_id": None, "url": web_doc.get('url'), "source": "web"})
        return final_docs

    # ── Reranker 模型精排打分 ──
    def _rerank_merged_docs(self, user_query: str, merged_multi_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """调用 Reranker 对每个文档计算相关性 score，降序排列"""
            return []
        try:
            contents = [doc.get("content") for doc in merged_multi_docs]
            rerank_scores = rerank_documents(user_query, contents)
            scored_docs = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_scores)]
            return sorted(scored_docs, key=lambda x: x["score"], reverse=True)
        except Exception as e:
            logger.error(f"Rerank失败: {str(e)}")
            return [{**d, "score": None} for d in merged_multi_docs]

    # ── 断崖检测动态截断 ──
    def _cliff_cutoff(self, ranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """相邻文档 score 落差超过阈值时截断（abs_gap≥0.5 或 rel_gap≥25%），最少保留3条最多10条"""
            return []
        upper_bound = min(RERANK_MAX_TOPK, len(ranked_docs))
        lower_bound = min(RERANK_MIN_TOPK, upper_bound)
        cutoff_pos = upper_bound
        for idx in range(lower_bound - 1, upper_bound - 1):
            current_score = ranked_docs[idx].get("score")
            next_score = ranked_docs[idx + 1].get("score")
            if current_score is None or next_score is None:
                continue
            abs_gap = current_score - next_score
            rel_gap = abs_gap / (abs(current_score) + 1e-6)
            if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
                cutoff_pos = idx + 1
                break
        return ranked_docs[:cutoff_pos]
```

#### 5.2.7 节点 7：答案输出 (node_answer_output)

**作用**：组装 Prompt → 调用 LLM 生成答案 → SSE 流式推送 → 写入 MongoDB 历史。

```python
import re
from typing import List, Tuple
from app.clients.mongo_history_utils import save_chat_message
from app.core.load_prompt import load_prompt
from app.lm.lm_utils import get_llm_client
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryGraphState
from app.utils.sse_utils import push_to_session, SSEEvent
from app.utils.task_utils import set_task_result, add_done_task
from app.core.logger import logger

MAX_CONTEXT_CHARS = 12000

class NodeAnswerOutput(NodeBase):
    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """检查已有答案→构建Prompt→LLM生成→写MongoDB→发送SSE final事件"""
        answer_exists = self._step_1_check_answer(state)
        if not answer_exists:
            prompt = self._step_2_construct_prompt(state)
            state["prompt"] = prompt
            self._step_3_generate_response(state, prompt)
        image_urls = self._extract_images_from_docs(state.get("reranked_docs") or [])
        if state.get("answer"):
            self._step_4_write_history(state, image_urls=image_urls)
        add_done_task(state['session_id'], self.name, state.get("is_stream"))
        if state.get("is_stream"):
            push_to_session(state['session_id'], SSEEvent.FINAL,
                {"answer": state["answer"], "status": "completed", "image_urls": image_urls})
        return state

    # ── Step 1: 检查 state 中是否已有 answer（如节点1的反问/拒识） ──
    def _step_1_check_answer(self, state) -> bool:
        """若已有答案则按需推送SSE delta，返回True；否则返回False"""
        answer = state.get("answer")
        is_stream = state.get("is_stream")
        if answer:
            if is_stream:
                push_to_session(state["session_id"], SSEEvent.DELTA, {"delta": answer})
            else:
                set_task_result(state["session_id"], "answer", answer)
            return True
        return False

    # ── Step 2: 组装 LLM 提示词 ──
    def _step_2_construct_prompt(self, state: QueryGraphState) -> str:
        """格式化重排文档+历史对话+商品名+问题，控制总字符在 MAX_CONTEXT_CHARS 内"""
        char_budget = MAX_CONTEXT_CHARS
        question = state.get("rewritten_query") or state.get("original_query", "")
        item_names = state.get("item_names", [])
        context_str, char_budget = self._format_reranked_docs(state.get("reranked_docs") or [], char_budget)
        history_str, char_budget = self._format_chat_history(state.get("history") or [], char_budget)
        item_names_str = ", ".join(item_names) if item_names else "无指定商品"
        prompt = load_prompt("answer_out", context=context_str, history=history_str,
                             item_names=item_names_str, question=question)
        return prompt

    def _format_reranked_docs(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int]:
        """格式化重排文档为带元数据标签的文本块（[序号][source][score]...），控制字符限额"""
        formatted_lines = []
        used_chars = 0
        for idx, doc in enumerate(reranked_docs, start=1):
            content = doc.get("content")
            meta_tags = [f"[{idx}]"]
            for field, template in [("source", "[source={}]"), ("chunk_id", "[chunk_id={}]"),
                                     ("url", "[url={}]"), ("title", "[title={}]")]:
                field_value = str(doc.get(field)).strip()
                if field_value:
                    meta_tags.append(template.format(field_value))
            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={float(relevance_score):.4f}]")
            doc_entry = " ".join(meta_tags) + "\n" + content
            if used_chars + len(doc_entry) > char_budget:
                break
            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2
        return "\n\n".join(formatted_lines), char_budget - used_chars

    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:
        """格式化历史对话为「角色: 文本」行，控制字符限额"""
        formatted_lines = []
        used_chars = 0
        role_label_map = {"user": "用户", "assistant": "助手"}
        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue
            formatted_line = f"{role_label_map[role]}: {text}"
            used_chars += len(formatted_line) + 1
            if used_chars > char_budget:
                return "\n".join(formatted_lines), char_budget - used_chars
            formatted_lines.append(formatted_line)
        return "\n".join(formatted_lines), char_budget - used_chars

    # ── Step 3: 调用 LLM 生成答案（流式逐字推送 / 同步返回） ──
    def _step_3_generate_response(self, state: QueryGraphState, prompt: str):
        llm = get_llm_client()
        session_id = state.get("session_id")
        is_stream = state.get("is_stream")
        if is_stream:
            final_text = ""
            for chunk in llm.stream(prompt):
                delta = getattr(chunk, "content", "") or ""
                if delta:
                    final_text += delta
                    push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
            state["answer"] = final_text
        else:
            response = llm.invoke(prompt)
            state["answer"] = response.content
            set_task_result(session_id, "answer", response.content)

    # ── 辅助: 从重排文档中提取图片 URL（Markdown 语法 + 直链后缀） ──
    def _extract_images_from_docs(self, docs):
        """双重保险：正则提取 Markdown 图片链接 + 检查 url 字段的图片后缀"""
        images = []
        seen = set()
        if not docs:
            return []
        md_img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
        for doc in docs:
            url = (doc.get("url") or "").strip()
            if url and url.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.svg')):
                if url not in seen:
                    seen.add(url)
                    images.append(url)
            text = (doc.get("content") or "").strip()
            if text:
                for img_url in md_img_pattern.findall(text):
                    img_url = img_url.strip()
                    if img_url and img_url not in seen:
                        seen.add(img_url)
                        images.append(img_url)
        return images

    # ── Step 4: 将 answer 写入 MongoDB 历史 ──
    def _step_4_write_history(self, state: QueryGraphState, image_urls=None):
        """保存助手回答到 MongoDB，失败不阻塞主流程"""
        session_id = state.get("session_id", "default")
        answer = (state.get("answer") or "").strip()
        item_names = state.get("item_names") or []
        try:
            if answer:
                save_chat_message(session_id=session_id, role="assistant", text=answer,
                                  rewritten_query="", item_names=item_names, image_urls=image_urls, message_id=None)
        except Exception as e:
            logger.error(f"写入Mongo历史记录失败: {e}")
        return state
```

#### 5.2.8 检索工作流主图

```python
from typing import Optional
from dotenv import load_dotenv
from langgraph.constants import END
from langgraph.graph import StateGraph
from app.query_process.agent.state import QueryGraphState, create_default_state
from app.query_process.agent.nodes.node_item_name_confirm import NodeItemNameConfirm
from app.query_process.agent.nodes.node_search_embedding import NodeSearchEmbedding
from app.query_process.agent.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from app.query_process.agent.nodes.node_web_search_mcp import NodeWebSearchMcp
from app.query_process.agent.nodes.node_rrf import NodeRrf
from app.query_process.agent.nodes.node_rerank import NodeRerank
from app.query_process.agent.nodes.node_answer_output import NodeAnswerOutput

load_dotenv()

class KBQueryWorkflowV2:
    def __init__(self):
        self.workflow = StateGraph(QueryGraphState)
        self._init_nodes()
        self._register_nodes()
        self._setup_routes()
        self._compiled_app: Optional[object] = None

    def _init_nodes(self):
        self.node_item_name_confirm = NodeItemNameConfirm()
        self.node_search_embedding = NodeSearchEmbedding()
        self.node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self.node_web_search_mcp = NodeWebSearchMcp()
        self.node_rrf = NodeRrf()
        self.node_rerank = NodeRerank()
        self.node_answer_output = NodeAnswerOutput()

    def _register_nodes(self):
        for name in ["node_item_name_confirm", "node_search_embedding", "node_search_embedding_hyde",
                      "node_web_search_mcp", "node_rrf", "node_rerank", "node_answer_output"]:
            self.workflow.add_node(name, getattr(self, name))

    def _route_after_item_name_confirm(self, state: QueryGraphState):
        if state.get("answer"):
            return "node_answer_output"
        return ["node_search_embedding", "node_search_embedding_hyde", "node_web_search_mcp"]

    def _setup_routes(self):
        self.workflow.set_entry_point("node_item_name_confirm")
        self.workflow.add_conditional_edges("node_item_name_confirm", self._route_after_item_name_confirm, {
            "node_answer_output": "node_answer_output",
            "node_search_embedding": "node_search_embedding",
            "node_search_embedding_hyde": "node_search_embedding_hyde",
            "node_web_search_mcp": "node_web_search_mcp"
        })
        self.workflow.add_edge("node_search_embedding", "node_rrf")
        self.workflow.add_edge("node_search_embedding_hyde", "node_rrf")
        self.workflow.add_edge("node_web_search_mcp", "node_rrf")
        self.workflow.add_edge("node_rrf", "node_rerank")
        self.workflow.add_edge("node_rerank", "node_answer_output")
        self.workflow.add_edge("node_answer_output", END)

    def compile(self):
        if not self._compiled_app:
            self._compiled_app = self.workflow.compile()
        return self._compiled_app

    def run(self, initial_state: QueryGraphState, stream: bool = False):
        if not self._compiled_app:
            self.compile()
        if stream:
            return self._compiled_app.stream(initial_state)
        else:
            return self._compiled_app.invoke(initial_state)

    @classmethod
    def create_and_run(cls, initial_state: QueryGraphState, stream: bool = False):
        workflow = cls()
        return workflow.run(initial_state, stream)
```

---

## 6. 运行与测试

### 6.1 启动导入服务（端口 8000）

```bash
# 方式一：直接运行
python -m app.import_process.api.file_import_service

# 方式二：uvicorn（推荐，支持热重载）
uv run uvicorn app.import_process.api.file_import_service:app --host 0.0.0.0 --port 8000 --reload
```

- 前端页面：`http://localhost:8000/import.html`
- API 文档：`http://localhost:8000/docs`

### 6.2 启动查询服务（端口 8001）

```bash
uv run uvicorn app.query_process.api.query_service:app --host 0.0.0.0 --port 8001 --reload
```

- 聊天页面：`http://localhost:8001/chat.html`
- API 文档：`http://localhost:8001/docs`

### 6.3 测试导入全流程

```python
import os
from app.import_process.agent.kb_import_workflow import KBImportWorkflow
from app.import_process.agent.state import create_default_state
from app.utils.path_util import PROJECT_ROOT

local_file = os.path.join("doc", "H3C LA2608室内无线网关 用户手册.pdf")
local_file_path = os.path.join(PROJECT_ROOT, local_file)
local_dir = os.path.join(PROJECT_ROOT, "output")

initial_state = create_default_state(task_id="task_demo", local_file_path=local_file_path, local_dir=local_dir)
kb_import_app = KBImportWorkflow()
final_state = kb_import_app.run(initial_state)
logger.info(f"工作流执行完成！")
```

### 6.4 测试查询全流程

```python
from app.query_process.agent.kb_query_workflow_v2 import KBQueryWorkflowV2
from app.query_process.agent.state import create_default_state

initial_state = create_default_state(
    task_id="task_001",
    session_id="query_test_001",
    original_query="如何使用万用表测量电压？"
)
for chunk in KBQueryWorkflowV2.create_and_run(initial_state, stream=True):
    pass
```

### 6.5 Web 前端测试

1. 打开 `http://localhost:8001/chat.html`
2. 输入问题（如 "HAK180 烫金机怎么用？"）
3. 观察打字机效果的流式回答
4. 点击"日志"查看各节点执行进度

---

## 7. 常见问题与排错

### 7.1 Milvus 连接失败

```bash
# 检查 Milvus 服务状态
docker compose ps

# 查看日志
docker compose logs milvus-standalone

# 确认端口可达
curl http://192.168.100.100:19530
```

### 7.2 BGE-M3 模型加载 OOM（显存不足）

- 减小 `batch_size`（`node_bge_embedding.py` 中默认为 5，可改为 2）
- 确保 `BGE_FP16=1`（半精度推理可减半显存占用）
- CPU 运行：将 `BGE_DEVICE=cpu`

### 7.3 MinerU PDF 解析超时

- 默认超时 600 秒，大文件可能需要更长时间
- 检查 `MINERU_API_TOKEN` 是否过期
- 检查网络是否能访问 `https://mineru.net`

### 7.4 PyTorch 被替换为 CPU 版本

安装 `FlagEmbedding` 时可能自动安装 CPU 版 Torch 覆盖 GPU 版。解决：在 `pyproject.toml` 中锁定：

```toml
[tool.uv.sources]
torch = { index = "pytorch-cuda" }
torchvision = { index = "pytorch-cuda" }
torchaudio = { index = "pytorch-cuda" }

[[tool.uv.index]]
name = "pytorch-cuda"
url = "https://download.pytorch.org/whl/cu128"
explicit = true
```

### 7.5 SSE 流式输出无响应

- 确认前端 `EventSource` 连接的 URL 正确
- 检查 CORS 中间件是否正确配置
- 确认 `is_stream=True` 参数已传递

### 7.6 MongoDB 连接问题

```bash
# 检查 MongoDB 运行状态
docker ps | grep mongo

# 测试连接
docker exec -it mongo mongosh
```

---

> **文档版本**：v1.0 | **最后更新**：2026-05-19
>
> 本文档基于尚硅谷「掌柜智库」大模型项目全套笔记整合而成，覆盖导入流水线（7 节点）和检索流水线（7 节点）的完整代码实现。
