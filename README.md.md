# RAG_KB 回忆总结 v2（面向作者本人）

> 目的：快速回忆“为什么这样设计 / 哪些约束是刻意的 / 哪些坑是曾经踩过的”，而不是解释代码在做什么。

---

## 1) 顶层架构（骨架 + 全局约束）

### 1.1 State / BaseNode / Graph：把“工作流”收敛成可观测的纯函数链

- **State（TypedDict）**：两条链路都用 `TypedDict` 作为“字段契约”，目的是把节点间隐式耦合显式化（哪些字段可以被写入/读出、哪些是可选）。  
  - 导入：`src/graphs/import_graph/state.py` 的 `ImportGraphState` 更偏“ETL 状态”，字段稳定、每步写回同一个 state。
  - 查询：`src/graphs/query_graph/state.py` 的 `QueryGraphState` 更偏“对话会话状态”，大量 `NotRequired` 表示“节点产物可缺省 + 可降级”。

- **BaseNode（节点基类）**：两个基类都把“观测 + 任务状态 + 统一异常语义”封装在 `__call__`，让 `process()` 保持尽量纯粹。  
  - 导入 `BaseNode`（`src/graphs/import_graph/basenode.py`）：失败即失败，统一抛 `ProcessError`，并把任务标记为 failed（适合离线/批处理导入）。
  - 查询 `NodeBase`（`src/graphs/query_graph/basenode.py`）：额外引入 **degrade-on-error**（降级语义），让“检索/外部依赖失败”不会拖垮整条回答链路。

**关键片段 1：查询节点的降级语义（degrade-on-error）**

```python
class NodeBase(ABC):
    degrade_on_error: bool = False
    default_patch: Optional[dict[str, Any] | Callable[[T], dict[str, Any]]] = None

    def __call__(self, state: T) -> T:
        ...
        except Exception as e:
            if self.degrade_on_error:
                patch = self.default_patch(state) if callable(self.default_patch) else (self.default_patch or {})
                add_done_task(session_id, self.name, is_stream)
                return {**state, **patch}
            ...
            raise ProcessError(...)
```

一句话：**把“可选能力”从流程控制里剥离出来**——节点自己声明“失败可降级”，Graph 不需要为每个节点写 try/except + 分支。

- **Graph（LangGraph StateGraph）**：两条链路都用 `StateGraph(StateType)`，核心价值不是“把函数串起来”，而是：
  - **显式路由**：conditional edges 把“分支条件”集中在 Graph 层（导入：入口根据 pdf/md 选择；查询：先确认产品/歧义提示，再并行检索）。
  - **可流式执行**：`graph.stream(state)` 让“逐节点产出事件”天然可用于进度条/调试（导入轮询、查询 SSE）。
  - **全局约束点**：Graph 是唯一允许决定“节点拓扑”的地方，节点内部不做跨节点跳转，避免控制流碎片化。

### 1.2 `observation/`：把“进度/状态/结果”统一成 session_id/task_id 的可推送事实

`src/observation/task_tracker.py` 的核心不是“保存列表”，而是**把工作流运行态抽象为一个可序列化的快照**：

- `running_list / done_list / status / result` 是 **跨链路共享的最小状态机**。
- `push_queue` 作为开关，让同一套 tracker 同时服务：
  - 导入：前端轮询 `/status/{task_id}`（无需推送）。
  - 查询：SSE 流式时，状态变化同步推到队列（需要推送）。

**关键片段 2：task_tracker -> SSE 的“进度事件”桥接**

```python
def task_push_queue(task_id: str) -> None:
    push_to_session(
        task_id,
        "progress",
        {
            "status": get_task_status(task_id),
            "done_list": get_done_task_list(task_id),
            "running_list": get_running_task_list(task_id),
        },
    )
```

一句话：**progress 事件不是“日志”，而是可被前端稳定渲染的结构化状态**（done/running/status），从而把 UI 与节点实现解耦。

---

## 2) 全流程节点链路（两条 7 节点）

> 这部分只保留“路由、字段、策略、失败语义”，不复述节点的显式代码流程。

### 2.1 导入流（7 节点）

#### Mermaid 流程图

```mermaid
flowchart TD
  node_entry --> routeAfterEntry
  routeAfterEntry -->|pdf| node_pdf_to_md
  routeAfterEntry -->|md| node_md_img
  routeAfterEntry -->|end| END

  node_pdf_to_md --> node_md_img
  node_md_img --> node_document_split
  node_document_split --> node_item_name_recognition
  node_item_name_recognition --> node_bge_embedding
  node_bge_embedding --> node_import_milvus
  node_import_milvus --> END
```

#### 节点逐个回忆（step / 输入输出字段 / 策略 / 失败模式）

1) **`node_entry`**（`src/graphs/import_graph/nodes/node_entry.py`）
- **step**：输入探测与 state 初始补齐
- **in**：`import_file_path`
- **out**：`is_pdf_read_enabled/is_md_read_enabled`、`pdf_path/md_path`、`file_title`
- **策略**：用 suffix 作为“解析器选择器”（pdf→MinerU、md→直接处理）
- **失败模式**：缺字段/文件不存在/不支持后缀 → 直接失败（导入流不降级）

2) **`node_pdf_to_md`**
- **step1**：校验路径 + 确保输出目录存在（`file_dir` 可从配置兜底）
- **step2**：调用 MinerU API：获取 signed_url → PUT 上传 → batch 轮询 `state`（done/failed）
- **step3**：下载 zip → 解压 → `full.md` 重命名为 `<pdf_stem>.md`
- **in/out**：`pdf_path` → `md_path`（强制写回）
- **关键策略**：轮询超时参数外置（timeout/interval/request timeout），可控地“等外部系统”

3) **`node_md_img`**
- **step**：扫描 images 目录 → 对图片生成一句话摘要（VL 模型）→ 上传 MinIO → 替换 md 内图片引用为 `summary(url)`/`url` → 生成 `_img.md`
- **in**：`md_path`（读取内容并写回 `md_content`）
- **out**：`md_content`、`md_path`（指向新文件）
- **策略**：
  - “图片语义补全”通过把摘要写进 md 文本，将多模态信息降维为纯文本上下文（方便后续 split/embedding）
  - 120 req/min 的速率限制是为了 **避免模型侧限流导致整批导入失败**
- **失败模式**：
  - 没有 images 目录 / 没有图片：直接 skip（保持幂等）
  - MinIO 不可用：只生成摘要但不替换（当前实现是直接跳过上传与替换）

4) **`node_document_split`**
- **step2**：按标题切章（识别 `#{1,6}`，并处理 code block 边界，避免误切）
- **step4**：两阶段整形：
  - **超长章**用 `RecursiveCharacterTextSplitter` 切到 max_content_length
  - **过短章**在同 parent_title 内合并，保证 chunk 下限
- **in**：`file_title`、`md_path`、`md_content`
- **out**：`chunks: List[{title,content,file_title,parent_title?,part?}]`
- **策略**：标题是“结构锚点”，拆分时避免穿透 fenced code block（避免把代码块拆烂造成语义噪声）

5) **`node_item_name_recognition`**
- **step2**：用前 K 个 chunk 拼上下文，字符预算 `item_name_chunk_size`
- **step3**：LLM 输出“标准型号名”（空则回退 file_title）
- **step4**：把 `item_name` 写入 state，并回填到每个 chunk（让后续 embedding 带“产品条件”）
- **step6**：写入 Milvus `item_name_collection`（dense + sparse + delete-old 幂等）
- **策略**：把“产品名”变成可检索实体并单独建表，后续 query 侧可先对齐产品再检索 chunks

6) **`node_bge_embedding`**
- **step**：batch=5 生成 `dense_vector` + `sparse_vector`
- **输入拼接策略**：若 chunk 有 item_name，则用 `"{item_name}\n{content}"`（把产品条件硬注入 embedding）
- **输出**：chunks 内增加 `dense_vector/sparse_vector`

7) **`node_import_milvus`**
- **step2**：ensure chunks collection（schema + index：dense AUTOINDEX / sparse inverted）
- **step3**：按 `file_title` 删除旧 chunks（幂等）
- **step4**：insert 后回填 `chunk_id`（用 Milvus 自增 id）

**关键片段 3：导入图的 conditional route（入口决定解析链路）**

```python
def route_after_entry(state: ImportGraphState) -> str:
    if state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    if state.get("is_md_read_enabled"):
        return "node_md_img"
    return END
```

一句话：入口只做“格式判定”，后续节点不需要知道原始文件类型，减少横切逻辑。

#### 导入 workflow 的完整逻辑（文字版）

这条链路的控制逻辑本质是“**输入类型分流 + 外部系统等待 + 结构化切分 + 产出两张可检索表**”，其中“落库”发生在两处（同一个数据库 Milvus 的两张 collection），外加一次对象存储（MinIO）：

- **数据库写入 #1（Milvus：`item_name_collection`，发生在 `node_item_name_recognition`）**
  - **写什么**：`{file_title, item_name, dense_vector, sparse_vector}`（并在写入前按 `item_name` delete-old，保证幂等）
  - **为什么写**：把“产品/型号名”从文档导入里拆成独立的可检索实体，供 query 流第一步 **对齐产品名** 使用（高阈值直接确认，中阈值给 options 做澄清）。
  - **意义**：把“产品识别”从 query 时的纯 LLM 判断变成“LLM 抽取 + 向量对齐”的组合拳，减少幻觉与同义表述导致的漂移。

- **数据库写入 #2（Milvus：`chunks_collection`，发生在 `node_import_milvus`）**
  - **写什么**：每个 chunk 的 `{content,title,parent_title,part,file_title,item_name,dense_vector,sparse_vector}`（并在写入前按 `file_title` delete-old，保证幂等）
  - **为什么写**：这是 query 流的主召回语料，后续 hybrid_search + rerank 都围绕它。

- **对象存储写入（MinIO，发生在 `node_md_img`，可选）**
  - **写什么**：将 `images/` 下的图片上传到 MinIO，并把 md 中的本地引用替换为 `summary(url)` 或 `url`
  - **为什么写**：让图片从“本地临时文件”变成稳定可访问的外部引用，同时把图片语义以摘要形式折叠进文本，确保 embedding 可用。

- **入口分流**：`node_entry` 只解决两件事：文件存在性 + 后缀判定；把“选择 pdf 解析还是 md 解析”的控制权集中在 graph 的 conditional route（避免后续节点到处写 if/else）。
- **PDF 路径（外部系统等待）**：如果是 pdf，`node_pdf_to_md` 会把这一步当作“外部任务”对待：上传 → 轮询 done/failed → zip 下载/解压/重命名。这里的设计意图是 **把不可控耗时显式包裹在一个节点里**，下游节点永远只面对 md。
- **MD 预处理（多模态降维）**：`node_md_img` 的目标不是“上传图片”，而是把图片的语义折叠回 md 文本（摘要 + url），让后续 `document_split` 与 embedding 不需要多模态通道。
- **切分（结构优先）**：`node_document_split` 先按标题切章（并保护 fenced code block），再做长切短合；这里的隐含约束是“chunk 的结构锚点来自标题”，从而后续回答 prompt 可以带上 title/parent_title 做引用。
- **为什么 Milvus 要“分两次插入”**（同库两表，解耦两类召回）
  - `item_name_collection` 面向“**query → 产品对齐**”（短文本、强约束、阈值策略），其向量是“型号名”的 embedding。
  - `chunks_collection` 面向“**query → 文档证据召回**”（长文本、可引用、可 rerank），其向量是“chunk 内容（+item_name 注入）”的 embedding。
  - 分表的好处是：query 流第一步可以在一个小表上做高精度对齐（更快、更稳），对齐后再带着过滤/条件去大表召回 chunk；否则把两种语义混在一个表里，会导致召回空间混杂、阈值难设、可解释性变差。
- **向量化与入库（幂等）**：
  - `node_item_name_recognition` 在“识别 item_name”后立刻把它写入 Milvus（见上面的数据库写入 #1），同时把 item_name 回填到每个 chunk，形成“检索域约束”。
  - `node_bge_embedding` 再把每个 chunk 产出 dense+sparse（输入拼接 item_name），得到可入库记录。
  - `node_import_milvus` 最后确保 chunks collection 存在、按 `file_title` 清理旧数据（幂等），再插入并回填 `chunk_id`，使后续检索可以稳定引用。

---

### 2.2 查询流（7 节点）

#### Mermaid 流程图

```mermaid
flowchart TD
  node_item_name_confirm --> routeAfterConfirm
  routeAfterConfirm -->|has_answer| node_answer_output
  routeAfterConfirm -->|no_answer| node_search_embedding
  routeAfterConfirm -->|no_answer| node_search_embedding_hyde
  routeAfterConfirm -->|no_answer| node_web_search_mcp
  node_search_embedding --> node_rrf
  node_search_embedding_hyde --> node_rrf
  node_web_search_mcp --> node_rrf
  node_rrf --> node_rerank
  node_rerank --> node_answer_output
  node_answer_output --> END
```

#### 节点逐个回忆（step / 输入输出字段 / 策略 / 失败语义）

1) **`node_item_name_confirm`**
- **核心定位**：把“用户 query”从自然语言收敛到两个可计算对象：
  - `rewritten_query`（更适合检索/回答）
  - `item_names`（检索过滤条件 or 需要用户确认的歧义集合）
- **关键 step**：
  - step4：LLM 结构化抽取（JSON）+ 清洗 item_names（去空白/换行）
  - step5：对抽取到的 item_names 走 Milvus item_name_collection 混合检索，拿 Top5 matches
  - step6：阈值对齐：`score > 0.85` 直接确认；`0.6~0.85` 作为 options（最多 3）
  - step7：若确认 → 写回 state；若 options → 直接产出澄清问句并短路后续；若都没有 → 返回“请提供准确型号”
- **I/O**：
  - in：`session_id`、`original_query`
  - out：`history`、`message_id`、`rewritten_query`、`item_names`、（可选）`answer`
- **失败语义**：抽取失败直接退化到 `{item_names:[], rewritten_query:query}`，保证“还能继续检索”

2) **`node_search_embedding`**（本地 chunks 检索）
- **策略**：BGE-M3 产出 dense+sparse，走 Milvus hybrid_search
- **过滤**：如果 `item_names` 存在，只取第一个并做字符串 escape → `expr: item_name == "<safe>"`
- **降级**：`degrade_on_error=True`，失败时补丁 `{"embedding_chunks":[]}`

3) **`node_search_embedding_hyde`**（HyDE 增强检索）
- **step1**：LLM 生成 hyde_doc（假设性回答/文档）
- **step2**：`combined_text = rewritten_query + " " + hyde_doc` 向量化后检索
- **过滤表达式**：`expr = f"item_name in {item_names}"`（注意：这是把 python list 直接塞进 Milvus expr）
- **降级**：失败补丁 `{"hyde_embedding_chunks":[], "hyde_doc":""}`

4) **`node_web_search_mcp`**（外部 web）
- **策略**：调用百炼 MCP 的 web search，解析返回 pages → `{title,url,snippet}`
- **降级**：失败补丁 `{"web_search_docs":[]}`
- **风险点**：内部使用 `asyncio.run(...)`，在已有事件循环（如 FastAPI async 路径）下会直接炸（见重构建议）

5) **`node_rrf`**（融合）
- **输入**：`embedding_chunks`、`hyde_embedding_chunks`（各自取 hit['entity']）
- **策略**：RRF：score += weight / (k + rank)，k 默认 60
- **输出**：`rrf_chunks`（实体 doc 列表）

**关键片段 4：RRF 公式（k=60）**

```python
for rank, doc in enumerate(rrf_input, start=1):
    chunk_id = doc.get("chunk_id")
    chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)
```

一句话：RRF 的作用是**让多路检索“取交集倾向”而不需要对齐不同打分尺度**（只吃 rank）。

6) **`node_rerank`**（重排 + 断崖截断）
- **step1**：把 local（rrf_chunks）与 web（web_search_docs）统一成共同 doc schema：
  - local: `{content,title,chunk_id,url=None,source="local"}`
  - web: `{content=snippet,title,chunk_id=None,url,source="web"}`
- **step2**：rerank provider 输出 score，按 score 降序排序
- **step3**：断崖截断：
  - topk 上界 `min(10, n)`，下界至少 3
  - 在 `[2..upper-2]` 之间找第一处 gap：
    - abs_gap >= 0.5 或 rel_gap >= 0.25 → 截断点 = idx+1

**关键片段 5：断崖截断（abs + ratio 双阈）**

```python
abs_gap = current_score - next_score
rel_gap = abs_gap / (abs(current_score) + 1e-6)
if abs_gap >= 0.5 or rel_gap >= 0.25:
    cutoff_pos = idx + 1
    break
```

一句话：比固定 topk 更稳——当分数出现“质量断层”时尽早截断，减少无效上下文污染 prompt。

7) **`node_answer_output`**（prompt 构造 + LLM 生成 + SSE 推送 + history 落库）
- **短路逻辑**：若 state 已有 `answer`（来自确认节点的澄清问句），直接输出：
  - stream：先发 delta 再 final
  - non-stream：写 task_result
- **prompt 约束**：`MAX_CONTEXT_CHARS=2000`，先塞 reranked_docs，再塞 chat_history，按字符预算截断
- **stream**：逐 chunk `llm.stream(prompt)` → `push_to_session(delta)`，结束后 `FINAL` 事件一次性带 answer + image_urls
- **结构化引用**：context 行首加 meta tags（source/chunk_id/url/title/score），便于回忆“引用来自哪里”

**关键片段 6：回答节点的 SSE delta/final 推送**

```python
for chunk in llm.stream(prompt):
    delta = getattr(chunk, "content", "") or ""
    if delta:
        final_text += delta
        push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
...
push_to_session(session_id, SSEEvent.FINAL, {"answer": state["answer"], "status": "completed", "image_urls": image_urls})
```

一句话：**把“生成过程”与“最终答案”拆成两种事件**，前端可以无锁增量渲染，同时 final 作为确定的结束信号。

#### 查询 workflow 的完整逻辑（文字版）

这条链路的控制逻辑是“**先把 query 变成可计算的约束（产品名对齐/澄清短路）→ 三路召回（Milvus/MCP）→ rank 融合 → 重排与截断 → 生成与流式推送**”，并且数据库交互被刻意放在两个位置：**会话记忆在 Mongo**，**检索实体在 Milvus**。

- **数据库读写 #1（Mongo：读取 history + 写入 user 消息，发生在 `node_item_name_confirm`）**
  - **读什么**：`get_recent_messages(session_id)` 拉最近对话作为“改写与抽取”的上下文来源，同时也会在 answer prompt 阶段作为可选补充。
  - **写什么**：`save_chat_message(session_id, "user", original_query)` 先落一条 user 消息，拿到 `message_id` 作为本轮对话锚点；如果后续确认出了 `item_names`，会用 `update_message_item_names` 回填历史里缺失的 item_names（让记忆逐步变“结构化记忆”）。
  - **为什么这么早写**：把“用户输入”持久化独立于后续流程成功/失败，避免检索/LLM 出错导致对话断档；同时 `message_id` 为后续更新提供定位点。

- **数据库读写 #2（Milvus：产品名对齐检索，发生在 `node_item_name_confirm` 的 step5/6）**
  - **查什么**：对 LLM 抽取到的 `item_names` 逐个生成 dense+sparse，走 `item_name_collection` 的 hybrid_search（`ranker_weights=(0.8,0.2)`，`norm_score=True`），得到 Top5 matches。
  - **为什么要查**：把“抽取出的自由文本型号”对齐到导入侧写入的“标准 item_name”，从而把后续检索过滤/路由建立在更稳定的实体上。
  - **短路逻辑（三态闸门）**：该节点最终输出三种互斥状态（这是整个 workflow 的第一处分支控制）：
    - **confirmed**：`confirmed_item_names` 非空 → 写回 `state["item_names"]`，进入后续召回。
    - **options**：只有中阈值候选 → 直接写 `state["answer"]="您是想问以下哪个产品...？"` 并清空 item_names，graph route 直接跳 `node_answer_output` 结束（避免无意义检索）。
    - **none**：没有候选 → 写 `state["answer"]="未找到相关产品..."`，同样短路结束。

- **数据库读写 #3（Milvus：chunks 召回，发生在 `node_search_embedding` 与 `node_search_embedding_hyde`）**
  - **查什么**：对 `chunks_collection` 走 hybrid_search（dense+sparse）召回证据 chunk。
  - **过滤怎么用**：`node_search_embedding` 在有 item_names 时会构造 `expr: item_name == "<safe>"` 作为硬过滤；HyDE 侧当前用 `item_name in [...]`（语法脆弱，见重构建议）。
  - **为什么拆两路**：
    - 非 HyDE：更接近原问题语义，召回“直接命中”的 chunk。
    - HyDE：把 query 扩写到“像文档”，召回“术语缺失/表达稀疏”时的相关 chunk。
  - **降级语义**：两路都可 degrade 到空列表，保证即使 Milvus 或 embedding 出错也能继续走到 answer（至少可以输出澄清/失败提示）。

- **外部召回（MCP web search，发生在 `node_web_search_mcp`）**
  - **查什么**：百炼 MCP web search → pages → `{title,url,snippet}`，与本地证据在 rerank 阶段合并。
  - **为什么保留**：覆盖“本地知识库缺失/导入没覆盖”的长尾问题；同时明确允许降级为空。

- **汇合与排序（纯内存，不落库）**
  - `node_rrf`：只吃 rank 融合多路检索结果，输出 `rrf_chunks`（避免跨通道 score 尺度难对齐）。
  - `node_rerank`：把 local + web 统一 schema 后 rerank，再断崖截断；这一段的意义是“把 prompt 上下文做成高信噪比集合”，减少 LLM 胡答。

- **数据库写入 #4（Mongo：写入 assistant 消息，发生在 `node_answer_output`）**
  - **写什么**：最终 `answer`（以及 `image_urls/item_names` 等元信息）写入 Mongo，使后续 `history` 可回放并参与下一轮改写/抽取。
  - **为什么在 answer 节点写**：确保持久化的是“最终用户可见产物”（短路 answer 或生成 answer 都覆盖），避免中间态污染会话记忆。

- **SSE 与任务状态（贯穿全链路，但不是数据库）**
  - `NodeBase.__call__` 在 start/done/fail 时调用 `task_tracker` 更新状态；当 `is_stream=True` 时这些更新会被 `push_to_session(..., "progress", ...)` 推到 SSE 队列。
  - `node_answer_output` 在生成阶段推 `delta`，结束推 `final`；这两类事件分别对应“增量渲染”和“确定收尾”。

---

## 3) 核心代码片段（≤15 段，精选）

> 已在上文穿插关键片段：1（降级语义）、2（progress 推送）、3（conditional route）、4（RRF）、5（断崖截断）、6（delta/final SSE）。
> 下面补齐剩余“回忆价值高”的片段。

**关键片段 7：SSE 队列与生成器（线程队列 + async generator）**

```python
_session_stream: Dict[str, "queue.Queue"] = {}

def create_sse_queue(session_id: str) -> "queue.Queue":
    q = queue.Queue()
    _session_stream[session_id] = q
    return q

async def sse_generator(session_id: str, request: "Request"):
    ...
    msg = await loop.run_in_executor(None, stream_queue.get, True, 1.0)
    ...
    yield _sse_pack(event, data)
```

一句话：用同步 `queue.Queue` 承接后台任务（BackgroundTasks/同步图执行）的输出，再用 `run_in_executor` 把阻塞 get 变成 async 友好的“可取消等待”。

**关键片段 8：查询 API 的“后台跑图 + SSE 拉流”分离**

```python
if is_stream:
    create_sse_queue(session_id)
    background_tasks.add_task(run_query_graph, session_id, user_query, is_stream)
    return {"session_id": session_id}
...
@app.get("/stream/{session_id}")
async def stream(session_id: str, request: Request):
    return StreamingResponse(sse_generator(session_id, request), media_type="text/event-stream")
```

一句话：`POST /query` 只负责“发令 + 返回会话句柄”，把长耗时计算完全挪到后台，SSE 端点成为纯输出通道（易扩展、易限流）。

**关键片段 9：BGE-M3 sparse CSR → dict（与 Milvus sparse 向量对接）**

```python
sparse_indices = embeddings["sparse"].indices[indptr[i] : indptr[i + 1]].tolist()
sparse_data = embeddings["sparse"].data[indptr[i] : indptr[i + 1]].tolist()
sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
```

一句话：把 CSR 的稀疏表示压成 `{index: value}`，是为了直接匹配 `DataType.SPARSE_FLOAT_VECTOR` 的输入期望，同时保留稀疏结构。

**关键片段 10：Milvus hybrid_search 的“权重融合”入口**

```python
rerank = WeightedRanker(w0, w1, norm_score=norm_score)
res = client.hybrid_search(..., reqs=[dense_req, sparse_req], ranker=rerank)
```

一句话：dense 与 sparse 的 score 尺度难对齐，权重融合让“稀疏倒排语义”与“稠密语义相似”能在同一次召回中互补。

**关键片段 11：导入侧 embedding 输入拼接（把 item_name 硬注入 chunk）**

```python
input_texts = [
    f"{doc['item_name']}\n{doc['content']}" if doc.get("item_name") else doc["content"]
    for doc in batch
]
```

一句话：这是“检索可控性”的捷径——把产品条件直接进入向量空间，后续即使 filter expr 漏掉，也能靠向量相似度拉回正确域内内容。

**关键片段 12：回答 prompt 的字符预算（先 docs 后 history）**

```python
context_str, char_budget = self._format_reranked_docs(..., char_budget)
history_str, char_budget = self._format_chat_history(..., char_budget)
```

一句话：把预算优先给“证据上下文”，历史对话只在预算允许时补充（避免 history 抢占检索证据导致答非所问）。

---

## 4) FastAPI SSE 前后端交互（完整数据流）

目标数据流：`POST /query` → `BackgroundTask` → `Queue` → `sse_generator` → `EventSource`

### 4.1 端到端路径（以 stream=true 为主）

1) **前端**（`src/web/page/chat.html`）
- `fetch(POST /query)` 带 `{query, session_id?, is_stream:true}`
- 拿到 `session_id` 后建立 `new EventSource(/stream/{session_id})`
- 监听事件类型：
  - `ready`：连接建立
  - `progress`：进度快照（done/running/status）
  - `delta`：增量文本
  - `final/error`：结束/失败

2) **`POST /query`**（`src/web/api/query_service.py`）
- `create_sse_queue(session_id)`：为本次会话创建 `queue.Queue`
- `update_task_status(..., push_queue=is_stream)`：状态写入 + 触发 progress 推送
- `background_tasks.add_task(run_query_graph, ...)`：把 LangGraph 执行放后台
- **立即返回** `{session_id}`（避免等待图执行）

3) **后台 `run_query_graph`**
- 运行 `KBQueryWorkflowV2().run(init_state, stream=is_stream)`
- 节点在 `NodeBase.__call__` 内更新 running/done/status（流式时会触发 progress 事件）
- 关键：回答节点在生成时持续 `push_to_session(delta)`，最后发 `FINAL`

4) **`GET /stream/{session_id}`**
- `StreamingResponse(sse_generator(...), text/event-stream)`
- `sse_generator` 以 1s 超时轮询 queue（run_in_executor），把消息打包为 SSE 格式
- `request.is_disconnected()` 为真时退出，并在 finally 清理 session 的 queue（避免泄露）

### 4.2 “answer 节点如何实现流式推送”

- `NodeAnswerOutput._step_3_generate_response` 是唯一生产 `delta` 的地方：它消费 LLM 的 stream 输出，边累计 `final_text` 边推送。
- `task_tracker` 生产 `progress`：任何节点 start/done/status 更新都会在 `push_queue=True` 时通过 `push_to_session(..., "progress", ...)` 推送。
- `FINAL` 事件在 `process` 尾部统一发送，充当“流的终止语义”（前端可据此停止加载态、解锁输入框）。

---

## 5) 优化 / 缺陷 / 重构建议（≤20%）

> 只列影响正确性/可维护性的点，并给出可落地改法（最小路径）。

### 5.1 正确性/稳定性风险

1) **`asyncio.run` 嵌套风险（web_search 节点）**
- **现象/风险**：FastAPI/uvicorn 常见情况下已有事件循环；在 loop 内调用 `asyncio.run(...)` 会抛异常或导致不可预测行为。
- **根因**：`NodeWebSearchMcp.process` 直接 `asyncio.run(bailian_web_search(...))`
- **改法（最小）**：把 web_search provider 做成同步封装（内部用 `anyio.from_thread.run` / `asyncio.get_event_loop().run_until_complete` 的安全形态），或把 `NodeBase.process` 升级为 async，Graph 全链路改为 async（大改，非最小）。

2) **`NodeSearchEmbedding` / `NodeSearchEmbeddingHyde` 返回值形状不一致**
- **现象/风险**：这两个节点直接 `return {"embedding_chunks": chunks}`（没有 merge 回原 state），依赖 LangGraph 的 state 合并语义；一旦合并策略变化或某节点返回字段缺失，会出现“字段被覆盖/丢失”的隐式 bug。
- **改法（最小）**：统一约定所有节点 `return state` 并只 patch state（显式 `state["embedding_chunks"]=...`）。可用工具函数 `patch_state(state, **fields)` 强制一致。

3) **`NodeRerank` 的异常分支明显有 bug**
- **现象/风险**：异常时 `return [{**merged_multi_docs, "score": None}]`，其中 `merged_multi_docs` 是 list，`**list` 会抛 TypeError，导致“本想降级反而二次失败”。
- **改法（最小）**：返回 `merged_multi_docs` 并给 score=None（例如对每个 doc 加 score 或直接跳过 rerank）。

4) **HyDE 的 Milvus expr 直接拼 python list**
- **现象/风险**：`expr = f"item_name in {item_names}"` 依赖 Milvus expr 语法对 python repr 的容忍度；包含引号/转义字符时很脆弱。
- **改法（最小）**：复用 `escape_milvus_string`，显式构造 `["a","b"]` 的 Milvus 语法字符串，或在 query 侧只用单 item_name（与 embedding_search 统一）。

### 5.2 可维护性/演进成本

5) **两套 BaseNode 实现（import/query）长期会漂移**
- **现象/风险**：同一类“观测/错误语义/状态更新”逻辑重复两份，后续任何字段/事件语义变更都需要双改，容易出现链路不一致。
- **改法（最小）**：抽出 `src/graphs/common/node_base.py`：
  - 参数化：id 字段名（task_id/session_id）、logger 前缀、是否支持 degrade_on_error
  - 两条链路各自 thin wrapper，避免破坏现有 import/query 命名空间

6) **state 字段契约仍存在“隐式约定”**
- **现象/风险**：`QueryGraphState` 多字段 `NotRequired`，但实际上节点对字段是否存在有隐性假设（比如 rrf 认为 entity 里一定有 chunk_id）。
- **改法（最小）**：为每条链路定义 `StatePatch` dataclass（或 pydantic）仅描述“节点输出”，并在 Graph 层做一次 schema validate（失败更早、更可解释）。

7) **SSE session 队列是进程内全局 dict**
- **现象/风险**：多进程部署（uvicorn workers>1）或重启后，队列丢失；同时没有背压策略，慢客户端可能导致 queue 无界增长。
- **改法（最小）**：
  - 设置 `queue.Queue(maxsize=N)` + drop 策略（delta 可丢、final 不可丢）
  - 将 `_session_stream` 抽象为接口，后续可替换为 Redis Stream / pubsub

---

## 自检清单

- [x] 主次分明：链路≈40%，架构与 SSE 各≈15%
- [x] 禁止项遵守：未涉及 `.venv/.idea/.vscode/pdf`、未写环境/依赖安装
- [x] 优化建议 ≤20%
- [x] 面向作者回忆：聚焦约束/权衡/坑点，避免教学腔
- [x] 代码片段 ≤15 段（本文 12 段）

---

## 6) 两条工作流的 state 递增变化（模拟）

> 目的：不是列字段，而是把“每个节点 return 之后 state 是怎么长出来的”走一遍，方便回忆字段依赖与短路点。

### 6.1 导入流 ImportGraphState：从文件输入到 chunks 入库

#### 初始输入（进入 `KBImportWorkflow.run` 的 init_state）

```python
{
  "task_id": "task_001",
  "file_dir": "C:/doc/out/task_001",
  "import_file_path": "C:/doc/in/HUAWEI_B3-271Q.pdf"
}
```

#### 节点 return 后的“增量补丁”（按顺序）

1) `node_entry`
- **新增/更新**：`is_pdf_read_enabled=True`、`pdf_path=import_file_path`、`file_title="HUAWEI_B3-271Q"`

2) `node_pdf_to_md`（仅 pdf 分支会经过）
- **新增/更新**：`md_path="C:/doc/out/task_001/HUAWEI_B3-271Q/HUAWEI_B3-271Q.md"`（MinerU 解压后重命名产物）

3) `node_md_img`
- **新增/更新**：
  - `md_content="<markdown文本（已把图片替换为 摘要(url)/url）>"`
  - `md_path=".../HUAWEI_B3-271Q_img.md"`（备份新文件）

4) `node_document_split`
- **新增/更新**：`chunks=[{title,content,file_title,parent_title?,part?}, ...]`（结构化切分后的 chunk 列表）

5) `node_item_name_recognition`
- **新增/更新**：
  - `item_name="B3-271Q"`（或识别失败回退为 file_title）
  - 每个 chunk 回填：`chunk["item_name"]=item_name`
  - **副作用**：写入 Milvus `item_name_collection`（delete-old + insert）

6) `node_bge_embedding`
- **新增/更新**：每个 chunk 增加 `dense_vector`、`sparse_vector`

7) `node_import_milvus`
- **新增/更新**：每个 chunk 回填 `chunk_id="<milvus_auto_id>"`（字符串）
- **副作用**：按 `file_title` 清理旧 chunks、再 insert（幂等导入）

#### 最终完整 state（核心字段齐全，供回忆用）

```python
{
  "task_id": "task_001",
  "is_md_read_enabled": False,
  "is_pdf_read_enabled": True,
  "import_file_path": "C:/doc/in/HUAWEI_B3-271Q.pdf",
  "file_dir": "C:/doc/out/task_001",
  "pdf_path": "C:/doc/in/HUAWEI_B3-271Q.pdf",
  "md_path": "C:/doc/out/task_001/HUAWEI_B3-271Q/HUAWEI_B3-271Q_img.md",
  "file_title": "HUAWEI_B3-271Q",
  "item_name": "B3-271Q",
  "md_content": "<...省略...>",
  "chunks": [
    {
      "title": "# 安装",
      "parent_title": "# 安装",
      "part": 1,
      "file_title": "HUAWEI_B3-271Q",
      "item_name": "B3-271Q",
      "content": "# 安装\n\n<...省略...>",
      "dense_vector": [0.01, 0.02, "..."],
      "sparse_vector": {12: 0.13, 98: 0.07, "...": "..."},
      "chunk_id": "1029384756"
    }
  ]
}
```

### 6.2 查询流 QueryGraphState：从 query 到 answer（含短路点）

#### 初始输入（进入 `KBQueryWorkflowV2.run` 的 init_state）

```python
{
  "session_id": "sess_001",
  "original_query": "B3-271Q 怎么开启护眼模式？",
  "is_stream": True
}
```

#### 节点 return 后的“增量补丁”（按顺序）

1) `node_item_name_confirm`
- **新增/更新**：
  - `history=[...]`（Mongo 最近对话）
  - `message_id="<mongo_id>"`（写入 user 消息）
  - `rewritten_query="<更适合检索的改写>"`（抽取失败则等于 original_query）
  - `item_names=["B3-271Q"]` 或 `[]`
  - **短路点**：如果需要澄清/缺型号，会直接写 `answer="..."`，graph route 直接跳 `node_answer_output` 结束（后续 3 路检索不会跑）

2) `node_search_embedding`（可降级）
- **新增/更新**：`embedding_chunks=[hit,...]`（命中记录，hit.entity 含 chunk_id/content/title/...）
- **失败降级**：`embedding_chunks=[]`

3) `node_search_embedding_hyde`（可降级）
- **新增/更新**：`hyde_doc="<hyde文本>"`、`hyde_embedding_chunks=[hit,...]`
- **失败降级**：`hyde_doc=""`、`hyde_embedding_chunks=[]`

4) `node_web_search_mcp`（可降级）
- **新增/更新**：`web_search_docs=[{title,url,snippet}, ...]`
- **失败降级**：`web_search_docs=[]`

5) `node_rrf`
- **新增/更新**：`rrf_chunks=[{chunk_id,content,title,...}, ...]`（融合后的 local 候选）

6) `node_rerank`
- **新增/更新**：`reranked_docs=[{content,title,source,score,url?,chunk_id?}, ...]`（已断崖截断）

7) `node_answer_output`
- **新增/更新**：
  - `prompt="<最终 prompt（含 context/history/item_names/question）>"`
  - `answer="<最终答案文本>"`
  - **stream 副作用**：持续 SSE `delta`，结束 SSE `final`
  - **history 副作用**：写入 Mongo assistant 消息（含 image_urls）

#### 最终完整 state（核心字段齐全，供回忆用）

```python
{
  "session_id": "sess_001",
  "original_query": "B3-271Q 怎么开启护眼模式？",
  "is_stream": True,
  "history": [{"role": "user", "text": "..."}, {"role": "assistant", "text": "..."}],
  "message_id": "6836b8c2a1c7d3f9b3d0e111",
  "rewritten_query": "华为显示器 B3-271Q 如何开启护眼模式？",
  "item_names": ["B3-271Q"],
  "embedding_chunks": [{"entity": {"chunk_id": "1029384756", "content": "...", "title": "...", "item_name": "B3-271Q"}}],
  "hyde_doc": "<...省略...>",
  "hyde_embedding_chunks": [{"entity": {"chunk_id": "1029384756", "content": "...", "item_name": "B3-271Q"}}],
  "web_search_docs": [{"title": "...", "url": "https://...", "snippet": "..."}],
  "rrf_chunks": [{"chunk_id": "1029384756", "content": "...", "title": "..."}],
  "reranked_docs": [{"content": "...", "title": "...", "source": "local", "chunk_id": "1029384756", "url": None, "score": 0.91}],
  "prompt": "<...省略...>",
  "answer": "护眼模式通常在 OSD 菜单的 ... 中开启。..."
}
```

