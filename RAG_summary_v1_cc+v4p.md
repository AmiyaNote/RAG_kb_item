# RAG Agent 知识库项目技术总结 v1

> 基于 LangGraph + Milvus + BGE-M3 + FastAPI SSE 的企业级 RAG 系统

---

## 1. 顶层架构设计

### 1.1 两条核心链路

```
┌──────────────────────────────────────────────────────────────────────┐
│                         IMPORT FLOW (导入)                            │
│                                                                      │
│  PDF/MD 文件                                                         │
│     │                                                                │
│  ┌──▼──────────┐    ┌──────────────┐    ┌──────────────┐            │
│  │ node_entry  │───▶│ node_pdf_to_md│───▶│  node_md_img │            │
│  │ 入口+路由   │    │ MinerU 解析   │    │ 图片摘要+    │            │
│  └─────────────┘    └──────────────┘    │ MinIO 上传   │            │
│                                         └──────┬───────┘            │
│                                                │                     │
│  ┌──────────────────┐    ┌─────────────────┐   │                    │
│  │ node_import_milvus│◀──│node_bge_embedding│◀──┘                    │
│  │ 写入 Milvus       │    │ BGE-M3 向量化    │                       │
│  └──────────────────┘    └────────┬────────┘                        │
│                                   │                                  │
│                        ┌──────────▼──────────┐                      │
│                        │node_document_split   │                      │
│                        │ 按标题切分+长短合并   │                      │
│                        └──────────┬──────────┘                      │
│                                   │                                  │
│                        ┌──────────▼──────────────┐                  │
│                        │node_item_name_recognition│                  │
│                        │ LLM 识别商品名+写入 Milvus│                  │
│                        └─────────────────────────┘                  │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                        QUERY FLOW (查询)                              │
│                                                                      │
│  用户问题                                                             │
│     │                                                                │
│  ┌──▼────────────────────┐                                          │
│  │ node_item_name_confirm │  提取商品名 + Milvus对齐 + 置信度分支      │
│  └──┬────────────────────┘                                          │
│     │                                                                │
│     ├── answer 直接存在? ──▶ node_answer_output (反问/拒绝)            │
│     │                                                                │
│     ▼ (正常检索: 三路并发)                                             │
│  ┌──────────────┐  ┌──────────────────────┐  ┌──────────────────┐   │
│  │embedding     │  │embedding_hyde        │  │web_search_mcp    │   │
│  │原始query检索 │  │HyDE假设文档检索       │  │百炼联网搜索       │   │
│  └──────┬───────┘  └──────────┬───────────┘  └────────┬─────────┘   │
│         │                     │                        │             │
│         └─────────────────────┼────────────────────────┘             │
│                               ▼                                      │
│                      ┌────────────────┐                              │
│                      │    node_rrf    │  RRF 加权融合排序             │
│                      └───────┬────────┘                              │
│                              ▼                                       │
│                      ┌──────────────┐                                │
│                      │ node_rerank  │  Cross-Encoder 精排 + 断崖截断  │
│                      └──────┬───────┘                                │
│                             ▼                                        │
│                   ┌───────────────────┐                              │
│                   │node_answer_output │  LLM 生成 + SSE 流式推送      │
│                   └───────────────────┘                              │
└──────────────────────────────────────────────────────────────────────┘
```

### 1.2 核心设计模式与优点

#### State（TypedDict）

两个 processor 各自定义 `TypedDict` 作为图的全局状态容器：

- `query_processor/state.py` — `QueryGraphState`，按节点步骤分段注释，字段语义清晰
- `import_processor/state.py` — `ImportGraphState`，额外定义了 `Chunk` 子结构、`get_default_state()` 工厂函数（deepcopy 保证隔离）

**优点**：TypedDict 提供 IDE 类型提示，按步骤分段注释让字段的"生产者/消费者"关系一目了然。`get_default_state()` 用 deepcopy 避免可变默认值的经典坑。

#### BaseNode（模板方法模式）

两个 processor 各有一个 base：
- `import_processor/base.py` — `BaseNode`，`__call__` 内封装 try/except + 统一异常转 `ImportProcessError`
- `query_processor/base.py` — `NodeBase`，`__call__` 内仅 try/except + 日志

核心模式一致：`__call__` 是模板（日志 + 异常），`process(state) -> state` 是子类必须实现的抽象方法。**每个节点是 Callable 对象**，LangGraph 直接 `add_node("name", node_instance)` 即可。

**优点**：统一的日志格式、异常边界、节点生命周期管理。import 侧额外集成了 `add_running_task`/`add_done_task` 用于前端进度轮询。

#### Graph（LangGraph StateGraph）

- `KBImportWorkflow`：线性流程 + 一个条件分叉（PDF→MinerU 或 MD 直通），`build_graph()` 一次性构建，`@property graph` 懒加载编译
- `KBQueryWorkflowV2`：条件路由 + 三路并发 + 线性收束，在 `__init__` 中完成全部编排，`run()` 支持 `invoke`/`stream` 双模式

**优点**：V2 查询流支持条件边 `_route_after_item_name_confirm` 实现了"反问/拒绝时跳过检索"的短路逻辑，避免无效计算。

#### Logger（colorlog 统一日志）

`tool/logger.py` 的 `setup_logging()` 全局配置一次，colorlog 按级别着色（DEBUG=cyan, WARNING=yellow, ERROR=red）。每个节点在 `__init__` 中 `logging.getLogger(f"节点来源.{self.name}")` 获取独立 logger。

**优点**：一处配置全局生效，节点级隔离方便按来源过滤日志。

---

## 2. 导入流程全链路（import_processor）

```
node_entry ──▶ node_pdf_to_md ──▶ node_md_img ──▶ node_document_split
                                                       │
                                                       ▼
                                          node_item_name_recognition
                                                       │
                                                       ▼
                                          node_bge_embedding
                                                       │
                                                       ▼
                                          node_import_milvus
```

### 2.1 各节点职责

| 节点 | 输入 | 输出 | 核心逻辑 |
|------|------|------|---------|
| `node_entry` | `import_file_path` | `is_pdf_read_enabled` / `is_md_read_enabled`, `file_title` | 后缀判断路由，`.pdf`→PDF 链路，`.md`→直接 MD 图片处理 |
| `node_pdf_to_md` | `pdf_path`, `file_dir` | `md_path` | 调 MinerU API：获取上传链接→PUT 文件→轮询 batch_id→下载 ZIP→解压→重命名为 `{stem}.md` |
| `node_md_img` | `md_path`, `md_content` | `md_content`(替换后), `md_path`(新) | 扫描 `images/` 目录→多模态 VL 模型生成图片摘要→上传 MinIO→替换 MD 内本地路径为远程 URL |
| `node_document_split` | `md_content`, `file_title` | `chunks` | 按 `#` 标题初切→超长用 `RecursiveCharacterTextSplitter` 二次切→短 chunk 同父标题合并→`parent_title` 兜底→备份 `chunks.json` |
| `node_item_name_recognition` | `file_title`, `chunks` | `item_name`, `chunks`(回填) | 取前 3 个 chunk→LLM 识别商品名→回填所有 chunk 的 `item_name`→商品名向量化→写入 `kb_item_names` 集合（幂等：先删后插） |
| `node_bge_embedding` | `chunks`(含 item_name) | `chunks`(含 dense/sparse 向量) | 批量(5条/批)将 `item_name + content` 拼接→BGE-M3 生成稠密(1024维)+稀疏向量→回填 chunk |
| `node_import_milvus` | `chunks`(含向量) | `chunks`(含 chunk_id) | 校验向量完整性→连接/自动建集合→按 `file_title` 幂等删除旧数据→批量 insert→回填 Milvus 自增 chunk_id |

### 2.2 重点策略

**文档切分策略**（`node_document_split`）：
1. 按 MD 标题正则 `^\s*#{1,6}\s+.+` 逐行解析，跳过代码块内的 `#`
2. 超长段落（>2000 字符）用 LangChain `RecursiveCharacterTextSplitter` 按 `\n\n → \n → 。 → . → 空格` 优先级递进切分
3. 短 chunk（<500 字符）仅合并"同 parent_title 的相邻块"，避免跨章节语义混杂

**BGE-M3 双向量**：每个 chunk 同时生成稠密向量（余弦相似度检索）和稀疏向量（关键词级内积检索），Milvus 混合检索时加权融合。

---

## 3. 查询流程全链路（query_processor / V2）

```
node_item_name_confirm
    │
    ├── answer存在? ──▶ node_answer_output (直接输出反问/拒绝)
    │
    ▼ (三路并发)
┌─────────────────────┬──────────────────────┬─────────────────────┐
│ node_search_embedding│ node_search_hyde     │ node_web_search_mcp │
│ (向量检索)           │ (HyDE检索)           │ (百炼联网搜索)       │
└────────┬────────────┴──────────┬───────────┴────────┬────────────┘
         │                       │                     │
         └───────────────────────┼─────────────────────┘
                                 ▼
                           node_rrf
                              │
                              ▼
                          node_rerank
                              │
                              ▼
                      node_answer_output
```

### 3.1 各节点职责

| 节点 | 输入 | 输出 | 核心逻辑 |
|------|------|------|---------|
| `node_item_name_confirm` | `original_query`, `session_id` | `item_names`, `rewritten_query`, `answer`(可能) | ①校验参数 ②查 MongoDB 历史 ③LLM 提取商品名+改写 query ④Milvus 向量对齐(8步) ⑤高/中/低置信度三分支 |
| `node_search_embedding` | `rewritten_query`, `item_names` | `embedding_chunks` | query 向量化→Milvus 混合检索(dense+sparse)→按 item_name 过滤→返回 top5 |
| `node_search_embedding_hyde` | `rewritten_query`, `item_names` | `hyde_embedding_chunks` | LLM 生成假设性答案→拼接 query+假设文档→向量化→同条件检索 |
| `node_web_search_mcp` | `rewritten_query` | `web_search_docs` | 百炼 MCP 联网搜索→提取 snippet/title/url |
| `node_rrf` | `embedding_chunks`, `hyde_embedding_chunks` | `rrf_chunks` | RRF 公式 `score = Σ weight/(k+rank)` 融合两路检索结果→按得分降序 |
| `node_rerank` | `rrf_chunks`, `web_search_docs`, `rewritten_query` | `reranked_docs` | 合并 local+web→DashScope Cross-Encoder 精排→断崖检测截断 |
| `node_answer_output` | `reranked_docs`, `rewritten_query`, `history`, `item_names` | `answer` | 见 3.2 详细展开 |

### 3.2 重点章节：node_answer_output 与 SSE 交互

这是全系统最复杂的节点，6 个阶段：

```
Step1: 检查 state["answer"] 是否已存在
  ├── 存在 + is_stream → push SSE DELTA → 返回
  └── 不存在 → 继续

Step2: 构建 Prompt
  输入: rewritten_query, reranked_docs, history, item_names
  策略: 字符预算控制(MAX_CONTEXT_CHARS=2000), 元数据头+正文格式

Step3: LLM 生成
  ├── is_stream=True:
  │     for chunk in llm.stream(prompt):
  │         push_to_session(session_id, SSEEvent.DELTA, {"delta": token})
  │     state["answer"] = final_text
  └── is_stream=False:
        response = llm.invoke(prompt)
        state["answer"] = response.content
        set_task_result(session_id, "answer", content)

Step4: 提取图片 URL
  从 reranked_docs 中正则提取 Markdown 图片语法 ![...](url)

Step5: 写入 MongoDB 历史
  save_chat_message(role="assistant", text=answer, image_urls=...)

Step6: 发送 FINAL 事件
  push_to_session(session_id, SSEEvent.FINAL, {answer, status:"completed", image_urls})
```

### 3.3 关键设计点

**商品名确认的三分支路由**（`_route_after_item_name_confirm`）：

- **高置信度**（Milvus 匹配 score>0.85）：确认 item_names → 进入三路并发检索
- **中置信度**（0.6≤score≤0.85）：生成候选列表反问用户 `"您是想问以下哪个产品：A、B？"` → state["answer"] 直接被短路输出
- **低置信度/无匹配**：`"抱歉，未找到相关产品"` → 同样短路

**RRF 仅融合两路**（embedding + HyDE），web_search 不参与 RRF——web 结果在 `node_rerank._step_1` 才与 RRF 结果合并。这避免了 web 结果的排名干扰向量检索的语义相关性。

**断崖截断**（`_step_3_cliff_cutoff`）：在 Rerank 精排后，从第 `MIN_TOPK(3)` 条开始检测相邻文档的分数差。若 `abs_gap ≥ 0.5` 或 `rel_gap ≥ 0.25`，则截断——避免低相关文档进入 Prompt 稀释 LLM 注意力。

---

## 4. FastAPI + SSE 前后端交互机制

### 4.1 架构概览

```
query_service.py                      sse_utils.py                  chat.html
───────────────                       ────────────                  ─────────
POST /query                           _session_stream               EventSource
  │                                   (全局 dict)                      │
  │ is_stream?                        session_id → Queue              │
  ├─ YES:                             │                               │
  │   create_sse_queue(sid)  ────────▶ 创建 Queue                     │
  │   background_tasks.add_task(...)   │                               │
  │   return {message:"处理中"}          │                               │
  │                                   │                               │
  │   run_query_graph() 内部:            │                               │
  │     node_answer_output:            │                               │
  │       push_to_session(sid, DELTA)─▶ queue.put({event,data})       │
  │       push_to_session(sid, FINAL)─▶ queue.put({event,data})       │
  │                                   │                               │
  │ GET /stream/{sid}                 │                               │
  │   StreamingResponse(              │                               │
  │     sse_generator(sid),  ────────▶  while True:                   │
  │     media_type=text/event-stream)     msg = queue.get(1s)         │
  │                                       yield "event: {e}\n          │
  │                                              data: {json}\n\n" ──▶ 接收 SSE 事件
  └─ NO:
      run_query_graph() 同步执行
      return {answer: ...}
```

### 4.2 核心机制

**SSE 事件类型**（`SSEEvent` 类）：

| 事件 | 用途 | 推送时机 |
|------|------|---------|
| `ready` | 连接建立确认 | `sse_generator` 启动时 |
| `progress` | 节点进度更新 | `add_running_task`/`add_done_task` 触发 |
| `delta` | LLM token 增量 | `llm.stream()` 每个 chunk |
| `final` | 最终完整答案+图片 | `node_answer_output` Step6 |
| `error` | 异常信息 | 流程异常时 |
| `__close__` | 关闭连接信号 | 前端主动断开或流程结束 |

**关键代码路径**：

1. `POST /query` 收到 `is_stream=True` → `create_sse_queue(session_id)` 创建队列 → `background_tasks.add_task(run_query_graph, ...)` 异步执行图 → 立即返回 `{message: "结果正在处理中..."}`

2. 前端拿到响应后 → `new EventSource("/stream/" + session_id)` → 建立 SSE 长连接

3. 图执行过程中，节点通过 `push_to_session(sid, event, data)` → `queue.put()` 写入 → `sse_generator` 的 `while True` 循环中 `queue.get(1.0)` 取出 → `yield "event: delta\ndata: {...}\n\n"` → FastAPI `StreamingResponse` 推送到前端

4. 前端 `EventSource` 按事件类型分发：`delta` 追加文本，`progress` 更新进度条，`final` 渲染图片+标记完成

**关键细节**：
- `sse_generator` 使用 `loop.run_in_executor(None, stream_queue.get, True, 1.0)` 避免阻塞 asyncio 事件循环
- 通过 `request.is_disconnected()` 检测客户端断开，及时释放队列
- `finally` 块中 `remove_sse_queue(session_id)` 防止内存泄漏

---

## 5. 核心代码片段解析

### 5.1 图组装（KBQueryWorkflowV2.__init__）

```python
# main_graph_v2.py:29-40
self.workflow = StateGraph(QueryGraphState)
self._init_nodes()       # 创建7个节点实例
self._register_nodes()   # add_node 注册
self._setup_routes()     # 入口+条件边+顺序边
self._compiled_app = None
```

三阶段初始化：创建 StateGraph → 注册节点 → 编排路由。`_compiled_app` 懒编译，首次 `run()` 时才 `compile()`。

### 5.2 State 定义（QueryGraphState）

```python
# state.py:17-58
class QueryGraphState(TypedDict):
    session_id: str
    original_query: str
    # node_item_name_confirm 产出
    history: list
    item_names: List[str]
    rewritten_query: str
    answer: str          # 直接回复（反问/拒绝）
    # 三路检索产出
    embedding_chunks: list
    hyde_embedding_chunks: list
    web_search_docs: list
    # RRF + Rerank 产出
    rrf_chunks: list
    reranked_docs: list
    # node_answer_output
    prompt: str
    is_stream: bool
```

所有字段平铺在顶层 TypedDict 中，按节点步骤分组注释，清楚标记【读取】/【产出】。

### 5.3 节点基类模板方法

```python
# query_processor/base.py:12-36
class NodeBase(ABC):
    name: str = "base_node"

    def __call__(self, state: T) -> T:
        try:
            self.logger.info(f"--- {self.name} 开始啦 ---")
            result = self.process(state)
            self.logger.info(f"--- {self.name} 完成啦 ---")
            return result
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: T) -> T:
        pass
```

子类只需覆盖 `name` 和 `process`。`__call__` 统一处理日志和异常边界，符合开闭原则。

### 5.4 RRF 融合算法

```python
# node_rrf.py:42-78
def _rrf_merge(self, rrf_inputs, k=60, max_results=None):
    chunk_scores = {}
    chunk_data = {}
    for rrf_input, weight in rrf_inputs:
        for rank, doc in enumerate(rrf_input, start=1):
            chunk_id = doc.get('chunk_id')
            chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
            chunk_data.setdefault(chunk_id, doc)  # 保留首次出现的版本
    sorted_results = sorted(
        [(chunk_data[cid], score) for cid, score in chunk_scores.items()],
        key=lambda x: x[1], reverse=True)
    return sorted_results[:max_results] if max_results else sorted_results
```

标准 RRF 公式：`score = Σ weight/(k+rank)`。`setdefault` 保留首次出现的文档版本，避免后出现的同名 chunk 覆盖。

### 5.5 断崖截断

```python
# node_rerank.py:121-155
def _step_3_cliff_cutoff(self, ranked_docs):
    cutoff_pos = min(RERANK_MAX_TOPK, len(ranked_docs))
    for idx in range(min(RERANK_MIN_TOPK, cutoff_pos) - 1, cutoff_pos - 1):
        abs_gap = ranked_docs[idx]["score"] - ranked_docs[idx + 1]["score"]
        rel_gap = abs_gap / (abs(ranked_docs[idx]["score"]) + 1e-6)
        if abs_gap >= 0.5 or rel_gap >= 0.25:
            cutoff_pos = idx + 1
            break
    return ranked_docs[:cutoff_pos]
```

从第 3 条开始检测相邻分数差，绝对差距 ≥0.5 或相对差距 ≥25% 即截断。相比固定 topK 更智能地过滤噪音。

### 5.6 SSE 生成器

```python
# sse_utils.py:48-86
async def sse_generator(session_id, request):
    stream_queue = get_sse_queue(session_id)
    yield _sse_pack("ready", {})
    while True:
        if await request.is_disconnected():
            break
        try:
            msg = await loop.run_in_executor(None, stream_queue.get, True, 1.0)
        except queue.Empty:
            continue
        if msg.get("event") == "__close__":
            break
        yield _sse_pack(msg["event"], msg["data"])
    remove_sse_queue(session_id)
```

`run_in_executor` 是关键——`queue.get()` 是阻塞调用，放到线程池避免阻塞 asyncio 事件循环。1.0 秒超时保证能周期性检查 `request.is_disconnected()`。

### 5.7 BGE-M3 双向量生成

```python
# embedding_utils.py:43-61
def generate_embeddings(texts) -> Dict[str, List]:
    model = get_bge_m3_ef()  # 单例
    embeddings = model.encode_documents(texts)
    # 稀疏向量从 CSR 格式转为 dict
    processed_sparse = []
    for i in range(len(texts)):
        start = embeddings["sparse"].indptr[i]
        end = embeddings["sparse"].indptr[i + 1]
        indices = embeddings["sparse"].indices[start:end].tolist()
        data = embeddings["sparse"].data[start:end].tolist()
        processed_sparse.append(dict(zip(indices, data)))
    return {"dense": [e.tolist() for e in embeddings["dense"]], "sparse": processed_sparse}
```

BGE-M3 返回的稀疏向量是 CSR 稀疏矩阵格式，需通过 `indptr` 切片还原为 `{维度索引: 值}` 的字典格式，才能存入 Milvus `SPARSE_FLOAT_VECTOR`。

### 5.8 文档按标题切分

```python
# node_document_split.py:71-151
def _step_2_split_by_titles(self, content, file_title):
    title_pattern = r'\s*#{1,6}\s+.+'
    in_code_block = False
    for line in content.split("\n"):
        if re.match(r'^(`{3,}|~{3,})$', line.strip()):
            in_code_block = not in_code_block  # 进入/退出代码块
            current_lines.append(line)
            continue
        if (not in_code_block) and re.match(title_pattern, line):
            _flush_section()  # 提交上一段
            current_title = line.strip()
            current_lines = [current_title]
        else:
            current_lines.append(line)
    _flush_section()  # 提交最后一段
```

核心：逐行状态机，代码块内的 `#` 不会被误判为标题。`_flush_section()` 闭包复用，避免重复代码。

---

## 6. 补充要点

### 6.1 幂等性设计

导入流程多处体现幂等：
- `node_import_milvus._step_3`：按 `file_title` 删除旧数据后重新插入
- `node_item_name_recognition._step_6`：按 `item_name` 先删后插
- `node_md_img._clean_minio_directory`：上传前清空旧目录

这保证了重复导入同一文件不会产生重复数据。

### 6.2 单例模式应用

| 模块 | 单例对象 | 原因 |
|------|---------|------|
| `embedding_utils` | BGE-M3 模型 | 模型加载耗内存(>2GB)，只加载一次 |
| `milvus_utils` | MilvusClient | 连接池复用 |
| `llm_utils` | ChatOpenAI 客户端 | `_llm_client_cache` 按(model, json_mode)缓存 |
| `mongo_history_utils` | HistoryMongoTool | 数据库连接复用 |
| `import_config` | ImportConfig | 全局配置一致性 |

### 6.3 预热机制

`main_graph_v2.py:20` 在模块加载时调用 `warmup_bge_m3()`，在 Windows 环境下提前加载 BGE-M3 原生库，避免与 LangChain/OpenAI 库加载顺序冲突导致进程崩溃。`embedding_utils.py` 内部有 `_bge_warmed_up` 标志防止重复。

### 6.4 流式/非流式双模式

`node_answer_output._step_3_generate_response` 通过 `state["is_stream"]` 判断：
- 流式：`llm.stream(prompt)` 逐 token 推送 SSE DELTA
- 非流式：`llm.invoke(prompt)` 一次性返回，通过 `set_task_result` 存入内存

`query_service.py` 的 `POST /query` 也据此决定返回 `StreamingResponse` 还是同步 JSON。

---

## 7. 架构问题与优化建议

### 维度 A：State 的类型安全

**现状问题**：
- 两个 processor 都用 `TypedDict` 定义 State，但字段几乎全是 `list`/`str` 等宽泛类型，`list` 里存什么结构完全靠注释约定
- 节点间通过 `state["key"] = value` 直接修改，`state.get("key")` 读取时 IDE 无法推断返回值类型
- `node_search_embedding.py:72-74`：`return {"embedding_chunks": res[0] if res else []}` — 节点直接 return 部分 dict，LangGraph 自动 merge 到 state，但 merge 行为是隐式的

**建议**：

```
方案1: 将 list 内的结构显式化为 TypedDict
  class EmbeddingChunk(TypedDict):
      entity: Dict  # 可进一步定义 ChunkEntity

方案2 (更彻底): 用 Pydantic BaseModel 替代 TypedDict
  class QueryGraphState(BaseModel):
      session_id: str
      embedding_chunks: List[MilvusHit] = []
```

Pydantic 方案的优势：运行时类型校验、`.model_dump()` 可序列化、默认值机制更清晰。但需要验证 LangGraph 对 Pydantic State 的兼容性（官方文档支持）。

### 维度 B：Node 划分的合理性

**现状**：
- 导入 7 节点，查询 7 节点。粒度基本合理，每个节点职责单一
- **问题 1**：`node_item_name_recognition` 做了两件事——LLM 识别 + Milvus 写入（Step5-6）。写入逻辑与 `node_import_milvus` 部分重叠，可以拆出独立的 `node_import_item_name` 或复用 `node_import_milvus`
- **问题 2**：`node_search_embedding` 和 `node_search_embedding_hyde` 的 Step2 检索逻辑几乎一样（拼接文本→生成向量→混合检索），可以抽取公共方法
- **问题 3**：`node_web_search_mcp` 用 `asyncio.run()` 在同步 `process` 中跑异步代码，如果后续节点也需要 MCP 调用，这个模式不可复用

**建议**：抽取 `_do_hybrid_search(query, item_names, collection, limit)` 到 `milvus_utils`；MCP 调用改为同步接口或统一异步节点基类。

### 维度 C：其他问题

**C1. 两个 base.py 重复定义**：
`import_processor/base.py` 的 `BaseNode` 和 `query_processor/base.py` 的 `NodeBase` 核心逻辑几乎相同（`__call__` 模板方法），差异仅在于 import 侧多了 task 状态追踪。应抽取公共 `BaseNode` 到 `processor/` 顶层，两个 processor 继承后扩展。

**C2. `node_search_embedding_hyde.py:60` 存在 bug**：
```python
self.self.logger.exception(f"生成假设文档失败: {e}")
```
`self.self` 会导致 `AttributeError`。

**C3. `node_web_search_mcp.py:25` 缺少空值防护**：
```python
json_str = result.content[0].text
```
若 MCP 返回空 content 列表会 IndexError。

**C4. 配置管理分散**：
- `import_config.py` 用 `@dataclass` + 环境变量
- `lm_config.py`、`milvus_config.py` 等各用独立模块
- 查询 processor 直接 import 各 config 模块，不走 `ImportConfig`

建议统一配置入口，或用 Pydantic Settings 管理所有配置，按 domain 分 namespace。

**C5. `node_md_img._step_5_backup_new_md_file`** 生成 `_new.md` 文件后，`node_document_split` 读的是 `state["md_content"]` 而不是重新读文件，所以这个备份仅用于调试，无运行时作用——要么删掉磁盘写入，要么让后续节点从新文件读取。

---

> 生成时间：2026-05-24 | 基于源码分析，非参考笔记
