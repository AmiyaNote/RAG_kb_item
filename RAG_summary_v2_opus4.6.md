# RAG Agent 知识库项目技术总结 v2

> LangGraph StateGraph + Milvus 混合检索 + BGE-M3 双向量 + FastAPI SSE 流式推送
>
> 基于源码分析 · 2026-05-24 · Opus 4.6

---

## 1. 顶层架构：四大骨架

整个项目由两条独立的 LangGraph 工作流驱动——**导入流（Import, port 8000）** 和 **查询流（Query, port 8001）**。两条流共享同一套基础设施：State → BaseNode → Graph → Logger，形成统一的约束框架。

### 1.1 State（TypedDict 全局状态容器）

每条工作流各自定义一个 `TypedDict`，作为 LangGraph StateGraph 的唯一数据载体。所有节点通过读写 state 字典实现数据传递，不依赖函数返回值链式传参。

- **`ImportGraphState`**（`processor/import_processor/state.py`）：定义了 `Chunk` 子结构（`TypedDict`），含 `title/content/file_title/parent_title/part/item_name` 六字段。`GRAPH_DEFAULT_STATE` + `get_default_state()` 使用 `deepcopy` 保证每次调用拿到独立副本，避免可变默认值的经典坑。
- **`QueryGraphState`**（`processor/query_processor/state.py`）：按节点步骤分段注释字段的"生产者/消费者"关系，字段全部平铺在顶层。`is_stream` 布尔标志控制 `node_answer_output` 的流式/同步行为。

**设计优点**：TypedDict 给 IDE 提供类型提示；按步骤分段注释让字段的数据流向一目了然；`get_default_state()` 的 deepcopy 隔离避免了多任务之间的状态污染。

### 1.2 BaseNode（模板方法模式）

两条流各有一个节点基类，核心模式一致：`__call__` 是模板（日志 + 异常），`process(state)` 是子类必须实现的抽象方法。

| | Import 侧 `BaseNode` | Query 侧 `NodeBase` |
|--|--|--|
| 位置 | `import_processor/base.py` | `query_processor/base.py` |
| 异常处理 | 捕获后包装为 `ImportProcessError`（含 node_name、cause 链） | 捕获后直接 raise |
| 额外能力 | `add_running_task`/`add_done_task` → 驱动前端进度轮询 | 无 |
| 配置注入 | `ImportConfig` 单例（`get_config()`） | 复用 `ImportConfig`（耦合，见优化建议） |

**每个节点是 Callable 对象**，LangGraph 直接 `add_node("name", node_instance)` 即可调度。子类只需覆盖 `name` 和 `process`。

### 1.3 Graph（LangGraph StateGraph 编排）

- **`KBImportWorkflow`**（`import_processor/main_graph.py`）：`build_graph()` 一次性构建，`@property graph` 懒加载编译。入口 `node_entry` 后通过 `route_after_entry` 条件分叉——PDF 走 `node_pdf_to_md`，MD 直接走 `node_md_img`，之后线性串行至 `node_import_milvus`。
- **`KBQueryWorkflowV2`**（`query_processor/main_graph_v2.py`）：`__init__` 中完成 `_init_nodes → _register_nodes → _setup_routes` 三阶段初始化。**关键设计**：`_route_after_item_name_confirm` 返回列表 `["node_search_embedding", "node_search_embedding_hyde", "node_web_search_mcp"]` 触发 LangGraph 的**三路并发执行**，三路全部完成后自动汇合到 `node_rrf`。

两个 Workflow 都支持 `run(state, stream=True/False)` 双模式。模块顶层 `warmup_bge_m3()` 在 import 时预热 BGE-M3，避免 Windows 下原生库加载顺序冲突。

### 1.4 Logger（colorlog 统一日志）

`tool/logger.py` 的 `setup_logging()` 全局配置一次，colorlog 按级别着色（DEBUG=cyan, INFO=green, WARNING=yellow, ERROR=red）。每个节点在 `__init__` 中 `logging.getLogger(f"import/query节点来源.{self.name}")` 获取独立 logger，按来源过滤日志。

### 1.5 异常体系（仅 Import 侧）

`import_processor/exceptions.py` 定义了层级异常树：`ImportProcessError` 为根，下分 `StateFieldError`、`FileProcessingError`（含 `PdfConversionError`）、`MilvusError`、`MinioError` 等。`BaseNode.__call__` 统一捕获并包装为 `ImportProcessError`，保留 `node_name` 和 `cause` 链。Query 侧暂无此机制。

---

## 2. 导入流程全链路（7 节点）

```
START → node_entry ──┬── PDF → node_pdf_to_md ──┐
                     └── MD ─────────────────────┤
                                                 ▼
                                          node_md_img
                                                 │
                                          node_document_split
                                                 │
                                          node_item_name_recognition
                                                 │
                                          node_bge_embedding
                                                 │
                                          node_import_milvus → END
```

### 2.1 node_entry — 入口路由

**输入**：`import_file_path`  
**输出**：`is_pdf_read_enabled`/`is_md_read_enabled`、`file_title`、`pdf_path`/`md_path`

用 `Path.suffix` 判断文件类型。设置对应的布尔标志，供 `route_after_entry` 条件边读取。`file_title = stem`（不含扩展名）。不支持的格式抛 `ValidationError`。

### 2.2 node_pdf_to_md — MinerU 云端解析

**核心流程**：3 步串行——`_step_1_validate_paths` → `_step_2_upload_and_poll` → `_step_3_download_and_extract`。

- Step2 是重点：获取上传签名 URL → PUT 二进制文件 → 轮询 batch_id（3 秒间隔、600 秒超时）→ 取 `full_zip_url`。
- Step3：下载 ZIP → 解压 → 重命名 `full.md` 为 `{stem}.md`。
- 读取 MD 内容写入 `state["md_content"]` 和 `state["md_path"]`。

### 2.3 node_md_img — 图片摘要 + MinIO 上传

**核心流程**：5 步——获取内容 → 扫描引用图片 → VLM 生成摘要 → 上传 MinIO 并替换 MD 引用 → 备份 `_new.md`。

- Step2 `_step_2_scan_images`：遍历 `images/` 目录，仅保留 MD 中实际 `![...](...)` 引用的图片，同时截取前后各 100 字符作为上下文。
- Step3 `_step_3_generate_summaries`：用 `qwen3-vl-flash` 多模态模型为每张图片生成 ≤50 字中文摘要，`_apply_api_rate_limit` 滑动窗口限流。
- Step4：`_clean_minio_directory` 幂等清空旧目录 → 批量上传 → 正则替换 `![旧描述](本地路径)` 为 `![摘要](MinIO URL)`。

### 2.4 node_document_split — 按标题切分 + 长切短合

**核心算法**（6 步）：

1. **Step2 `_step_2_split_by_titles`**：逐行状态机，`in_code_block` 标志避免代码块内的 `#` 被误判为标题。`_flush_section()` 闭包累积当前章节。
2. **Step3**：全文无标题时，整篇作为单个"无标题"chunk。
3. **Step4 `_step_4_refine_chunks`**：
   - 阶段 1：超长章节（>2000 字符）用 `RecursiveCharacterTextSplitter` 按 `\n\n → \n → 。 → . → 空格` 优先级递进切分。
   - 阶段 2：**短 chunk（<500 字符）仅合并同 `parent_title` 的相邻块**——这是避免跨章节语义混杂的关键约束。
   - 阶段 3：`parent_title` 兜底。

### 2.5 node_item_name_recognition — LLM 识别商品名

6 步：提取前 K 个 chunk 构建上下文（≤2500 字符）→ LLM 识别商品名 → 回填所有 chunk 的 `item_name` → BGE-M3 生成商品名双向量 → **幂等写入 `kb_item_names` 集合**（先按 `item_name` 删除旧数据再 insert）。

### 2.6 node_bge_embedding — 批量双向量化

每批 5 条，拼接 `item_name + \n + content` 为输入文本 → `generate_embeddings()` 生成 1024 维稠密向量 + 稀疏向量 → 回填到 chunk 的 `dense_vector`/`sparse_vector` 字段。

### 2.7 node_import_milvus — 幂等入库

4 步：校验向量完整性 → 连接/自动建集合（`kb_chunks`，含双向量索引）→ 按 `file_title` 幂等删除旧数据 → 批量 insert + 回填 Milvus 自增 `chunk_id`。

集合 Schema：`chunk_id`(PK, auto_id) / `content` / `title` / `parent_title` / `part` / `file_title` / `item_name` / `dense_vector`(FLOAT_VECTOR, COSINE) / `sparse_vector`(SPARSE_FLOAT_VECTOR, IP)。

---

## 3. 查询流程全链路（7 节点）

```
START → node_item_name_confirm
             │
             ├── state["answer"] 已存在? → node_answer_output（短路：反问/拒绝）
             │
             ▼ 三路并发
   ┌─────────────────────┬──────────────────────┬─────────────────────┐
   │ node_search_embedding│ node_search_hyde     │ node_web_search_mcp │
   └────────┬────────────┴──────────┬───────────┴────────┬────────────┘
            └───────────────────────┼─────────────────────┘
                                    ▼
                              node_rrf (RRF 融合，仅 embedding + hyde)
                                    │
                              node_rerank (合并 web + 精排 + 断崖截断)
                                    │
                              node_answer_output (LLM 生成 + SSE 流式)
                                    │
                                   END
```

### 3.1 node_item_name_confirm — 商品名确认（8 步）

这是查询流最复杂的节点，核心是**三分支路由**：

1. 校验 `session_id`/`original_query`
2. `get_recent_messages` 查 MongoDB 历史
3. `save_chat_message` 占位插入用户消息（得 `message_id`）
4. **LLM 提取**：拼接历史文本 + 当前问题 → JSON mode 输出 `{item_names, rewritten_query}`，带 ````json` 清洗
5. **Milvus 向量对齐**：逐个商品名 → BGE-M3 向量化 → `kb_item_names` 混合检索 Top5（权重 0.8/0.2，归一化评分）
6. **置信度分组**：

```
score > 0.85  → confirmed_item_names（高置信度，直接确认）
0.6 ≤ score ≤ 0.85 → options（中置信度，候选列表）
score < 0.6   → 丢弃
```

7. **三分支**：
   - A：有 confirmed → `state["item_names"] = confirmed`，继续检索
   - B：有 options → `state["answer"] = "您是想问以下哪个产品：...？"` → **短路**
   - C：全空 → `state["answer"] = "抱歉，未找到相关产品..."` → **短路**
8. 更新 MongoDB 历史（补写 `rewritten_query`、`item_names`）

**短路机制**：`_route_after_item_name_confirm` 检查 `state.get("answer")`，非空则直接跳到 `node_answer_output`，跳过三路检索 + RRF + Rerank，避免无效计算。

### 3.2 node_search_embedding — 原始 query 向量检索

`rewritten_query` → BGE-M3 双向量 → `create_hybrid_search_requests`（带 `item_name in [...]` 过滤表达式）→ Milvus `hybrid_search`（稠密 0.8 + 稀疏 0.2，归一化）→ Top5。

注意：返回的是 **部分 dict** `{"embedding_chunks": res[0]}`，LangGraph 自动 merge 到 state。

### 3.3 node_search_embedding_hyde — HyDE 假设文档检索

Step1：LLM 基于 `rewritten_query` 生成假设性答案（HYDE_PROMPT，≤300 字）。  
Step2：拼接 `rewritten_query + " " + hyde_doc` → 向量化 → 同条件混合检索。

**为什么有效**：短 query 语义稀疏，LLM 脑补的长文档能产生更接近真实文档的向量表示。

### 3.4 node_web_search_mcp — 百炼联网搜索

`asyncio.run()` 在同步 `process` 中调用异步 MCP 客户端 → `bailian_web_search` → 提取 `pages` 的 `snippet/title/url`。返回 `{"web_search_docs": [...]}`。

### 3.5 node_rrf — RRF 倒数排名融合

**仅融合 embedding + hyde 两路**，web 结果不参与 RRF——这是刻意设计，避免 web 结果的排名干扰向量检索的语义相关性。

```python
# 核心公式
chunk_scores[chunk_id] += weight / (k + rank)   # k=60, weight=1.0
chunk_data.setdefault(chunk_id, doc)             # 保留首次出现的版本
```

`setdefault` 保证同一 chunk 被两路命中时，保留首次版本数据，避免覆盖。

### 3.6 node_rerank — Cross-Encoder 精排 + 断崖截断

3 步：
1. **合并多源文档**：RRF 结果（source=local）+ web 结果（source=web）→ 统一 `{content, title, chunk_id, url, source}` 格式。
2. **Reranker 精排**：DashScope `qwen3-rerank` 对每个文档与 query 联合编码打分。
3. **断崖截断**：

```python
# 从第 MIN_TOPK(3) 条开始检测
for idx in range(lower_bound - 1, upper_bound - 1):
    abs_gap = current_score - next_score
    rel_gap = abs_gap / (abs(current_score) + 1e-6)
    if abs_gap >= 0.5 or rel_gap >= 0.25:
        cutoff_pos = idx + 1
        break
```

比固定 TopK 更智能——高分文档紧密时多取，出现断崖时果断截断。

### 3.7 node_answer_output — LLM 生成 + SSE 流式推送

**6 个阶段**：

| 阶段 | 逻辑 |
|------|------|
| Step1 | 检查 `state["answer"]`（短路场景已有值）→ 有则 push DELTA → return |
| Step2 | 构建 Prompt：`ANSWER_PROMPT.format(context, history, item_names, question)`，字符预算 `MAX_CONTEXT_CHARS=2000` 控制 |
| Step3 | `is_stream=True`：`llm.stream(prompt)` 逐 token `push_to_session(DELTA)` → `state["answer"] = final_text`<br>`is_stream=False`：`llm.invoke(prompt)` → `set_task_result` |
| Step4 | 从 `reranked_docs` 正则提取 `![...](url)` + 检查 url 字段图片后缀 |
| Step5 | `save_chat_message(role="assistant", text=answer, image_urls=...)` |
| Step6 | `push_to_session(FINAL, {answer, status:"completed", image_urls})` |

**Prompt 中的图片约定**：`ANSWER_PROMPT` 要求 LLM 在答案末尾输出 `【图片】\n<URL>` 格式，前端 `parseAnswerAndImages()` 解析此区块渲染图片。

---

## 4. FastAPI SSE 前后端交互机制

### 4.1 完整数据流

```
POST /query (is_stream=True)
  │
  ├→ create_sse_queue(session_id)     // 创建 Queue
  ├→ background_tasks.add_task(run_query_graph, ...)
  └→ return {message:"处理中", session_id}
       │
       │  前端收到 session_id
       ▼
GET /stream/{session_id}
  │
  └→ StreamingResponse(sse_generator(session_id, request))
       │
       │  sse_generator:
       │    yield "event: ready\ndata: {}\n\n"
       │    while True:
       │      if request.is_disconnected(): break
       │      msg = await loop.run_in_executor(None, queue.get, True, 1.0)
       │      yield f"event: {msg.event}\ndata: {msg.data}\n\n"
       │      if msg.event == "__close__": break
       │    finally: remove_sse_queue(session_id)
       │
       │  同时，后台 run_query_graph 执行中：
       │    node_answer_output._step_3:
       │      for chunk in llm.stream(prompt):
       │        push_to_session(session_id, "delta", {delta: token})
       │      push_to_session(session_id, "final", {answer, image_urls})
       │
       ▼
前端 EventSource:
  delta  → rawAnswerText += delta, renderAnswerWithImages()
  progress → renderProgress(done_list, running_list, status)
  final  → 关闭 ES, 渲染完整答案 + 图片
```

### 4.2 关键设计点

**`run_in_executor`**：`queue.get()` 是阻塞调用，放到线程池执行，避免阻塞 asyncio 事件循环。1 秒超时保证能周期性检查 `request.is_disconnected()`。

**SSE 事件类型**（`SSEEvent`）：

| 事件 | 推送时机 | 消费方 |
|------|---------|--------|
| `ready` | `sse_generator` 启动 | 前端确认连接 |
| `progress` | `add_running_task`/`add_done_task` → `task_push_queue` | 进度条 |
| `delta` | `llm.stream()` 每个 chunk | 打字机效果 |
| `final` | `node_answer_output` Step6 | 完整答案 + 图片渲染 |
| `error` | 流程异常 | 错误提示 |
| `__close__` | 内部关闭信号 | `sse_generator` break |

**任务状态追踪**（`task_utils.py`）：内存字典 `_tasks_running_list`/`_tasks_done_list`/`_tasks_status`/`_tasks_result`，按 `task_id` 索引。`_NODE_NAME_TO_CN` 映射表将节点英文名转为中文供前端展示。Import 侧通过轮询 `/status/{task_id}` 获取进度，Query 侧通过 SSE `progress` 事件推送。

### 4.3 前端交互（chat.html）

- `submitQuery()` POST `/query`（`is_stream` 由 checkbox 控制）
- 流式模式：拿到 `session_id` 后 `new EventSource(/stream/session_id)`
- `delta` 事件：累积 `rawAnswerText`，实时调用 `renderAnswerWithImages()` 渲染文本+图片
- `final` 事件：优先使用 `d.answer`（完整答案），合并 `d.image_urls`，关闭 EventSource
- 图片解析策略：`parseAnswerAndImages()` 查找 `【图片】` 标记 → 提取 URL → `normalizeUrl()` + `isImageUrl()` 过滤 → 去重渲染

---

## 5. 核心代码片段解析（≤15 段）

### 片段 1：条件路由——三路并发 vs 短路

```python
# main_graph_v2.py:68-87
def _route_after_item_name_confirm(self, state):
    if state.get("answer"):
        return "node_answer_output"           # 短路：反问/拒绝
    return ["node_search_embedding",          # 返回列表 → LangGraph 三路并发
            "node_search_embedding_hyde",
            "node_web_search_mcp"]
```

返回列表是 LangGraph 触发并发执行的关键。三路节点全部完成后，因为都有 `add_edge → node_rrf`，自动汇合。

### 片段 2：BGE-M3 稀疏向量 CSR → dict 转换

```python
# embedding_utils.py:36-44
for i in range(len(texts)):
    sparse_indices = embeddings["sparse"].indices[
        embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i+1]
    ].tolist()
    sparse_data = embeddings["sparse"].data[
        embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i+1]
    ].tolist()
    sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
    processed_sparse.append(sparse_dict)
```

BGE-M3 返回 CSR 稀疏矩阵，`indptr` 是行偏移数组。切片取出每行的 `indices`/`data` 后 zip 为 `{维度: 权重}` 字典，匹配 Milvus `SPARSE_FLOAT_VECTOR` 字段。

### 片段 3：RRF 融合算法

```python
# node_rrf.py:53-61
for rrf_input, weight in rrf_inputs:
    for rank, doc in enumerate(rrf_input, start=1):
        chunk_id = doc.get('chunk_id')
        chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
        chunk_data.setdefault(chunk_id, doc)
```

`k=60` 是平滑常数——让第 1 名和第 2 名的分差不至于过大。`setdefault` 保留首次出现的文档版本。

### 片段 4：断崖截断

```python
# node_rerank.py:134-155
for idx in range(lower_bound - 1, upper_bound - 1):
    abs_gap = current_score - next_score
    rel_gap = abs_gap / (abs(current_score) + 1e-6)
    if abs_gap >= RERANK_GAP_ABS or rel_gap >= RERANK_GAP_RATIO:
        cutoff_pos = idx + 1
        break
```

双阈值（绝对 0.5 + 相对 25%）覆盖两种场景：高分区小绝对差但大相对差、低分区大绝对差但小相对差。

### 片段 5：SSE 生成器核心

```python
# sse_utils.py:52-77
async def sse_generator(session_id, request):
    stream_queue = get_sse_queue(session_id)
    loop = asyncio.get_running_loop()
    try:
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
    finally:
        remove_sse_queue(session_id)
```

`run_in_executor(None, ...)` 将阻塞的 `queue.get` 扔到默认线程池。1 秒超时 + `is_disconnected()` 检测保证资源及时释放。

### 片段 6：文档切分状态机

```python
# node_document_split.py:110-130（简化）
for line in lines:
    code_block_marker_match = re.match(r'^(`{3,}|~{3,})$', stripped_line)
    if code_block_marker_match:
        if not in_code_block:
            in_code_block = True
            code_block_start_marker = marker
        elif stripped_line == code_block_start_marker:
            in_code_block = False
        current_lines.append(line)
        continue
    if (not in_code_block) and re.match(title_pattern, line):
        _flush_section()
        current_title = stripped_line
        current_lines = [current_title]
```

代码块内的 `#` 不会被误判为标题。`code_block_start_marker` 记住进入标记，确保结束标记必须完全匹配。

### 片段 7：LLM 流式推送与 state 写入

```python
# node_answer_output.py:228-244
if is_stream:
    final_text = ""
    for chunk in llm.stream(prompt):
        delta = getattr(chunk, "content", "") or ""
        if delta:
            final_text += delta
            push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
    state["answer"] = final_text
```

`getattr(chunk, "content", "")` 兼容 LangChain `AIMessageChunk` 的属性访问。每个 token 即时推送，最终累积结果写回 state。

### 片段 8：商品名置信度分组

```python
# node_item_name_confirm.py:278-300
high = [m for m in matches if m.get("score", 0) > 0.85]
mid  = [m for m in matches if 0.6 <= m.get("score", 0) <= 0.85]
if len(high) > 0:
    for m in high:
        confirmed_item_names.add(m.get("item_name"))
    continue
if len(mid) > 0:
    for m in mid[:3]:
        options.add(m.get("item_name"))
```

用 set 自动去重。高置信度全部确认（可能多个），中置信度取前 3 个作为候选反问。

### 片段 9：Milvus 混合检索构造

```python
# milvus_utils.py:45-72
dense_req = AnnSearchRequest(data=[dense_vector], anns_field="dense_vector",
                              param={"metric_type": "COSINE"}, expr=expr, limit=limit)
sparse_req = AnnSearchRequest(data=[sparse_vector], anns_field="sparse_vector",
                               param={"metric_type": "IP"}, expr=expr, limit=limit)
# hybrid_search 中：
rerank = WeightedRanker(0.8, 0.2, norm_score=True)
res = client.hybrid_search(collection_name, reqs=[dense_req, sparse_req],
                           ranker=rerank, limit=limit, output_fields=...)
```

稠密用 COSINE（语义相似度），稀疏用 IP（关键词权重内积）。`norm_score=True` 先归一化到 0-1 再加权，避免量级差异导致权重失效。

### 片段 10：幂等清理（import_milvus）

```python
# node_import_milvus.py:141-151
def _step_3_clean_old_data(self, client, chunks):
    file_title = chunks[0].get("file_title")
    self._clear_chunks_by_file_title(client, file_title)

def _clear_chunks_by_file_title(self, client, file_title):
    file_title = escape_milvus_string(file_title)
    client.delete(collection_name=..., filter=f"file_title=='{file_title}'")
```

`escape_milvus_string` 转义 `\ " '` 防止 filter 表达式注入。先删后插保证重复导入同一文件不产生重复数据。

### 片段 11：滑动窗口限流器

```python
# rate_limit.py:14-30
while request_times and current_time - request_times[0] >= window_seconds:
    request_times.popleft()
if len(request_times) >= max_requests:
    sleep_duration = window_seconds - (current_time - request_times[0])
    time.sleep(sleep_duration)
request_times.append(current_time)
```

`deque` 作为滑动窗口，清理过期时间戳后检查窗口内请求数。用于 VLM 图片摘要的 API 限流。

### 片段 12：前端 SSE 事件分发

```javascript
// chat.html（简化）
es.addEventListener('delta', (e) => {
    rawAnswerText += JSON.parse(e.data).delta;
    renderAnswerWithImages(answerEl, rawAnswerText, []);
});
es.addEventListener('final', (e) => {
    const d = JSON.parse(e.data);
    renderAnswerWithImages(answerEl, d.answer || rawAnswerText, d.image_urls || []);
    es.close();
});
```

`delta` 事件实时累积文本并渲染（打字机效果）。`final` 事件用完整答案覆盖（可能包含 `【图片】` 区块），合并 `image_urls` 渲染图片。

---

## 6. 补充要点

### 6.1 单例模式分布

| 模块 | 单例对象 | 理由 |
|------|---------|------|
| `embedding_utils` | `_bge_m3_ef`（BGE-M3 模型） | 模型加载 >2GB 显存，只加载一次 |
| `milvus_utils` | `_milvus_client`（MilvusClient） | 连接池复用 |
| `llm_utils` | `_llm_client_cache`（按 `(model, json_mode)` 缓存） | 避免重复创建 HTTP 客户端 |
| `mongo_history_utils` | `_history_mongo_tool`（模块级即时初始化） | 数据库连接复用 |
| `minio_utils` | `minio_client`（模块级即时初始化） | 连接复用，模块加载时自动创建 bucket + 设置 Public Read 策略 |
| `import_config` | `_config`（ImportConfig） | 全局配置一致性 |

### 6.2 预热机制

`main_graph_v2.py` 顶层调用 `warmup_bge_m3()`——在模块 import 时（早于任何 LangChain/OpenAI 库加载）提前加载 BGE-M3 原生库。`_bge_warmed_up` 标志防止重复预热。这是 Windows 环境下避免原生库加载顺序冲突导致进程崩溃的实测方案。

### 6.3 配置管理模式

所有外部服务配置统一采用 `@dataclass` + `dotenv`：

- `config/lm_config.py` → LLM 模型/温度/API Key
- `config/milvus_config.py` → Milvus URL + 集合名
- `config/embedding_config.py` → BGE-M3 路径/设备/精度
- `config/reranker_config.py` → DashScope Reranker
- `config/minio_config.py` → MinIO 端点/凭证
- `config/mineru_config.py` → MinerU API
- `config/bailian_mcp_config.py` → 百炼 MCP

`import_processor/import_config.py` 额外用 `ImportConfig` 聚合了文档处理参数（切片长度、批大小等）。

---

## 7. 优化建议与缺陷

### 7.1 State 的类型安全（中等优先级）

**现状**：`QueryGraphState` 中 `embedding_chunks`/`hyde_embedding_chunks`/`rrf_chunks`/`reranked_docs` 全部声明为 `list`，内部结构完全靠注释约定。节点返回部分 dict（如 `{"embedding_chunks": res[0]}`），LangGraph 隐式 merge，IDE 无法推断类型。

**建议**：为核心数据结构定义 `TypedDict`（如 `MilvusHit`、`RankedDoc`），或用 Pydantic BaseModel（LangGraph 官方支持）。至少把 `Chunk` 的定义模式推广到 Query 侧。

### 7.2 两套 BaseNode 重复（低优先级）

`import_processor/base.py` 的 `BaseNode` 和 `query_processor/base.py` 的 `NodeBase` 核心逻辑几乎相同。差异仅在：import 侧多了 `ImportProcessError` 包装和 `add_running_task`/`add_done_task`。

**建议**：抽取公共 `BaseNode` 到 `processor/` 顶层，import 侧继承后扩展任务追踪。同时修复 query 侧 `NodeBase` 对 `ImportConfig` 的不合理依赖（应引入独立的 QueryConfig 或通用 Config）。

### 7.3 已确认的 Bug

**`node_search_embedding_hyde.py:60`**：

```python
self.self.logger.exception(f"生成假设文档失败: {e}")
```

`self.self` 会导致 `AttributeError`，应改为 `self.logger`。

### 7.4 `asyncio.run()` 嵌套风险

`node_web_search_mcp.py:22` 在同步 `process` 中用 `asyncio.run()` 调用异步 MCP。如果上层已有 event loop（如 FastAPI 的 asyncio 环境），`asyncio.run()` 会抛 `RuntimeError: This event loop is already running`。当前因为 `process` 在 `BackgroundTasks` 的线程中执行所以暂时可用，但这是脆弱的。

**建议**：改为 `asyncio.get_event_loop().run_until_complete()` 或将 MCP 调用封装为同步 HTTP 请求。

### 7.5 `node_web_search_mcp.py:25` 缺少空值防护

```python
json_str = result.content[0].text
```

若 MCP 返回空 `content` 列表，`content[0]` 会 `IndexError`。应加 `if result and result.content:` 前置检查。

### 7.6 `node_rerank._step_1` 缺少空值防护

```python
for rrf_doc in state.get('rrf_chunks'):     # 可能为 None
for web_doc in state.get('web_search_docs'): # 可能为 None
```

若上游节点异常导致 state 字段为 `None`，`for ... in None` 会抛 `TypeError`。应加 `or []`。

### 7.7 `_step_5_backup_new_md_file` 无运行时作用

`node_md_img` 生成 `_new.md` 备份文件后，`node_document_split` 读的是 `state["md_content"]`（内存）而非磁盘文件。备份仅用于调试，建议加注释说明或在 debug 模式下才执行。

### 7.8 dict 参数在 step 间传递的类型安全

**现状**：节点间数据全部通过 `state[key]` 字典读写，chunk 结构在流程中逐步"长大"（从切分的 3 字段到向量化的 6+ 字段），但没有 schema 约束。开发时容易拼错 key 或漏传字段。

**评估**：这是 LangGraph TypedDict State 的固有限制。在项目规模不大时，按步骤分段注释 + `Chunk TypedDict` 已经足够。如果项目持续扩展，建议迁移到 Pydantic State（可运行时校验）。

---

> 生成时间：2026-05-24 | 基于 45 个源码文件的完整分析 | Opus 4.6
