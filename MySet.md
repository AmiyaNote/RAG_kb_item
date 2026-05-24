###任务解释
这是一个rag agent 知识库通用项目，我需要你帮我总结项目流程，输出文件:RAG_summary_v2_opus4.6.md
文档达到如下效果：快速学习+快速回忆+自我技术沉淀+不废话冗余

以项目源码为主
你还可以参考：
C:\3PyProject\items1\商品查询库_RAG_Agent企业级开发笔记.md，这里解释了项目的流程，不一定全都是正确的理解。
C:\3PyProject\items1\RAG_summary_v1.md ai生成的一版
还可以运用obsidian-skills辅助完成总结


###具体目标
1.总结通用的顶层架构，对全局代码的优点体现在哪，比如state，base，node，graph，logger
2.完整清晰的表达项目的全流程，每个节点的任务step的划分， 逻辑的划分
3.侧重python端的总结，对核心逻辑重点讲解，有主次之分。比如answerNode如何和前端交互，代码中是如何体现的交互
4.核心代码片段的逻辑梳理
5.其他的web js api等前端方向 ，侧重和answer节点如何交互的逻辑，带出fastapi sse的知识点。
6.你认为的重点的点，都可以补充。

###指出需优化/需重构/缺陷部分
比如dict类型的参数，在step之间来回传递，有时候甚至分不清楚返回值的类型。我不确定这一点问题是否严重。
state的设计如何，更好的在step之间传递？
node划分是否合理等

###绝对禁止做的
1.不要读取.venv   .idea   .vscode  pdf 等环境 相关的文件/文件夹，避免浪费token和时间在非核心问题上。
2.不要生成太多代码片段，<=15段。
3.不用总结环境配置问题，
4.指出需优化/需重构/缺陷部分，不超过总文档字数的1/5

###项目结构：
items1/
├── pyproject.toml              # 项目依赖（FastAPI, LangGraph, Milvus, BGE, torch…）
├── uv.lock                     # uv 锁文件
├── .env                        # 环境变量（各服务密钥/地址）
├── MySet.md                    # 你的任务/学习笔记提纲
├── 掌柜智库_RAG_Agent企业级开发笔记.md   # 项目流程详细笔记
│
├── config/                     # 外部服务配置
│   ├── milvus_config.py
│   ├── minio_config.py
│   ├── embedding_config.py
│   ├── reranker_config.py
│   ├── lm_config.py
│   ├── mineru_config.py        # PDF→MD 解析
│   └── bailian_mcp_config.py   # 百炼 MCP 联网搜索
│
├── tool/
│   └── logger.py               # 统一日志 setup_logging
│
├── utils/                      # 通用工具层
│   ├── milvus_utils.py
│   ├── minio_utils.py
│   ├── embedding_utils.py      # BGE-M3 向量
│   ├── llm_utils.py
│   ├── reranker_http_utils.py
│   ├── mongo_history_utils.py  # 对话历史
│   ├── sse_utils.py            # SSE 流式推送
│   ├── task_utils.py           # 异步任务状态
│   ├── rate_limit.py
│   └── json_format_utils.py
│
├── processor/                  # 核心业务：LangGraph 工作流
│   ├── import_processor/       # ── 知识库导入 ──
│   │   ├── main_graph.py       # KBImportWorkflow 图编排
│   │   ├── state.py            # ImportGraphState
│   │   ├── base.py             # 节点基类
│   │   ├── import_config.py
│   │   ├── exceptions.py
│   │   └── nodes/
│   │       ├── node_entry.py               # 入口，判断 PDF/MD
│   │       ├── node_pdf_to_md.py           # PDF → Markdown
│   │       ├── node_md_img.py              # MD 图片处理
│   │       ├── node_document_split.py      # 文档分块
│   │       ├── node_item_name_recognition.py
│   │       ├── node_bge_embedding.py       # BGE 向量化
│   │       └── node_import_milvus.py       # 写入 Milvus
│   │
│   └── query_processor/        # ── 知识库查询 ──
│       ├── main_graph_v2.py    # KBQueryWorkflowV2 图编排
│       ├── state.py            # QueryGraphState
│       ├── base.py
│       ├── nodes/
│       │   ├── node_item_name_confirm.py   # 商品型号确认
│       │   ├── node_search_embedding.py    # 向量检索
│       │   ├── node_search_embedding_hyde.py
│       │   ├── node_web_search_mcp.py      # 联网搜索
│       │   ├── node_rrf.py                 # 多路结果融合
│       │   ├── node_rerank.py              # 重排序
│       │   └── node_answer_output.py         # 生成最终答案
│       └── prompt/
│           ├── item_name_confirm.py
│           ├── answer_prompt.py
│           └── search_embedding_hyde.py
│
├── web/                        # Web 层（FastAPI + 静态页）
│   ├── api/
│   │   ├── import_service.py   # 导入 API（:8000 左右）
│   │   └── query_service.py    # 查询 API + SSE 流式
│   └── page/
│       ├── import.html         # 文档上传/导入页
│       └── chat.html           # 对话查询页
│
├── doc/                        # 本地文档样本/中间产物
│   ├── out/                    # MinerU 解析后的 MD + layout JSON
│   │   ├── 华为显示器 B3-271Q …/
│   │   ├── Z35打印机用户手册 …/
│   │   └── 万用表RS-12的使用/
│   └── out_chunks/             # 分块后的 chunks.json
│       └── …（同上各商品目录）
│
└── test/                       # 本地测试/验证脚本
    ├── bge_m3测试向量获取-*.py
    ├── split_stage_demo.py
    ├── inheritance_logger_test.py
    ├── GPU验证.py
    └── bugs.md