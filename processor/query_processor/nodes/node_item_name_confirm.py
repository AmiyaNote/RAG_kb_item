import json
from typing import Dict, List, Tuple

from bson import json_util
from langchain.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
import logger

from config.lm_config import lm_config
from config.milvus_config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_SYSTEM_PROMPT, \
    ITEM_NAME_EXTRACT_TEMPLATE
from processor.query_processor.state import QueryGraphState
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names
from utils.task_utils import add_done_task


class NodeItemNameConfirm(NodeBase):
    name: str = "node_item_name_confirm"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        '''
        1. 校验参数
        2. 获取历史记录
        3. insert 用户原问（得 message_id，占位）
        4. LLM 提取 ：faker item_names + rewritten_query
        5. Milvus 检索并对齐（高/中置信度）
        6. 高/低 置信度，返回answer；
        7. 更新 关联item_names的历史 
        8. 对第三步insert 的同 message_id update 用户记录；低置信度answer时，insert 助手类型消息；
        '''

        session_id, original_query = self._step_1_validate_param(state)

        history = get_recent_messages(session_id)
        self.logger.info(f" 获取到 {len(history)} 条历史消息")

        message_id = save_chat_message(session_id, "user", original_query)
        self.logger.info(
            f"用户消息已保存, session_id:{session_id}, original_query:{original_query}")

        extract_res = self._step_4_extract_info(original_query, history)

        # item_names：llm提取的假设商品名列表
        item_names = extract_res.get("item_names")
        rewritten_query = extract_res.get("rewritten_query", original_query)

        state["history"] = history
        state["rewritten_query"] = rewritten_query

        align_result = {}
        if len(item_names) > 0:
            # return 向量库item 得分
            query_results = self._step_5_vectorize_and_query(item_names)
            # return 向量库item拆分去重后，高分置信度组，中分置信度组
            align_result = self._step_6_align_item_names(query_results)
        else:
            self.logger.info("Node: 未提取到商品名，跳过向量检索")

        state = self._step_7_check_confirmation(state, align_result, history)

        self._step_8_write_history(
            state, session_id, rewritten_query, message_id)

        add_done_task(state.get("session_id"), self.name, state.get("is_stream"))
        return state
    """     # 高置信度 return state 示例：
        # {
        #   "session_id": "test_session_003",
        #   "original_query": "B3-420 怎么连蓝牙？",
        #   "history": [{"role": "user", "text": "有 MateBook 手册吗", "item_names": []}],
        #   "rewritten_query": "HUAWEI MateBook B3-420 如何连接蓝牙？",
        #   "item_names": ["HUAWEI MateBook B3-420"]
        # }
        # 低置信度（需澄清）示例：
        # {
        #   "session_id": "test_session_003",
        #   "original_query": "华为笔记本怎么充电",
        #   "history": [],
        #   "rewritten_query": "华为笔记本如何充电",
        #   "item_names": [],
        #   "answer": "您是想问以下哪个产品：HUAWEI MateBook B3-420、华为显示器 B3-271Q？请明确一下型号。"
        # }
        # 无匹配示例：
        # {
        #   "session_id": "test_session_003",
        #   "original_query": "介绍一下 HUAWEI 的产品",
        #   "history": [],
        #   "rewritten_query": "介绍一下 HUAWEI 的产品",
        #   "item_names": [],
        #   "answer": "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        # } 
    """

    def _step_1_validate_param(self, state: QueryGraphState) -> Tuple[str, str]:

        session_id = state.get("session_id")
        if not session_id:
            raise ValueError("核心参数session_id缺失")

        original_query = state.get("original_query")
        if not original_query:
            raise ValueError("核心参数original_query缺失")

        return session_id, original_query

    def _step_4_extract_info(self, query, history) -> Dict[str, List[str]]:
        """
        利用LLM提问（原始问题+历史会话）返回item_names[] 和 rewritten_query
        若商品名不够明确则返回空列表，同时根据上下文重新改写问题，保证问题独立完整
        """

        try:
            chat_model = ChatOpenAI(
                model=lm_config.llm_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                model_kwargs={
                    "response_format": {
                        "type": "json_object"
                    }
                }
            )
            """拼接history_text，格式为：role: text\n
            history 每条为 {"role": "user"|"assistant", "text": "..."}，循环后 history_text 形如：
            user: 你好，HUAWEI MateBook 的用户指南吗？
            assistant: 你好！请问你想询问哪个型号？
            user: B3-420
            assistant: 有的 
            """
            history_text = ""
            for msg in history:
                role = msg.get("role")
                content = msg.get("text")
                history_text += f"{role}: {content}\n"

            user_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
                history_text=history_text,
                query=query
            )

            messages = [
                SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt)
            ]

            response = chat_model.invoke(messages)
            content = response.content

            # 数据清洗：处理LLM可能返回的代码块格式（如```json ... ```），去除包裹符
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            # 数据解析：将JSON字符串转为字典
            result = json.loads(content)

            # 健壮性处理：确保字段存在
            # 确保返回结果包含item_names字段，无则设为空列表
            if "item_names" not in result:
                result["item_names"] = []
            # 确保返回结果包含rewritten_query字段，无则复用原始查询
            if "rewritten_query" not in result:
                result["rewritten_query"] = query

            #  给item_names 去除空格
            result["item_names"] = [
                name.replace(" ", "").replace("\n", "").replace(
                    "\t", "").replace("\r", "")
                for name in result["item_names"]
            ]
            self.logger.info(
                f"提取结果: item_names:{result['item_names']}, rewritten_query:{result['rewritten_query']}")

            return result

        except Exception as e:
            # 捕获所有异常（如LLM调用失败、JSON解析失败等），记录错误日志
            self.logger.error(f"大模型调用异常：{e}")
            # 异常时返回默认结果：空商品名列表+原始查询
            return {"item_names": [], "rewritten_query": query}

    def _step_5_vectorize_and_query(self, item_names) -> List[Dict]:
        """
        把分析出的item_names逐个向量化（BGEM3模型），并在Milvus向量数据库(kb_item_names)中执行混合搜索，获取匹配评分
        """
        results = []

        client = get_milvus_client()

        if not client:
            self.logger.error("连接 Milvus 失败")
            return results

        collection_name = milvus_config.item_name_collection  # kb_item_names

        # embeddings格式：{"dense": [向量1, 向量2,...], "sparse": [向量1, 向量2,...]}
        embeddings = generate_embeddings(item_names)
        
        dense_vectors = embeddings.get("dense")
        sparse_vectors = embeddings.get("sparse")

        for i in range(len(item_names)):
            try:
                # 稠密向量（高维连续值，如[0.12, 0.35,...]）
                dense_vector = dense_vectors[i]
                # 稀疏向量（键值对，如{100:0.747, 205:0.664}）
                sparse_vector = sparse_vectors[i]

                # 构造Milvus混合搜索请求对象，传入稠/稀疏向量，指定返回Top5匹配结果
                # reqs返回格式：[稠密向量搜索请求, 稀疏向量搜索请求]
                reqs = create_hybrid_search_requests(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=5
                )

                # 执行BGEM3混合向量搜索，获取数据库中的匹配结果和评分
                # 默认配置：稠/稀疏向量权重各0.8/0.2，开启评分归一化（将距离值转为0-1相似度评分）
                search_res = hybrid_search(
                    client=client,
                    collection_name=collection_name,
                    reqs=reqs,
                    ranker_weights=(0.8, 0.2),  # 稠/稀疏向量评分权重配比（和为1最佳）
                    limit=5,  # 返回Top5匹配
                    norm_score=True,  # 开启评分归一化，为0-1
                    output_fields=["item_name"]  # 指定返回Milvus中存储的商品名字段（业务字段）
                )

                matches = []  # milvus匹配后的top5结果
                if search_res and len(search_res) > 0:
                    # 遍历当前商品名的Top5匹配结果（search_res[0]为该商品的独立搜索结果集）
                    for hit in search_res[0]:
                        # 提取匹配结果中的商品名和评分，做防KeyError处理（设置默认空字典）
                        # hit格式：{"id": 数据库ID, "distance": 相似度评分, "entity": {"item_name": "标准化商品名"}}
                        matches.append(
                            {
                                # 数据库标准化商品名
                                "item_name": hit.get("entity", {}).get("item_name"),
                                "score": hit.get("distance"),  # 0-1相似度评分
                            }
                        )

                # 将当前商品名的原始名称+匹配结果，封装后加入最终结果列表
                results.append({
                    "extracted_name": item_names[i],  # llm认为的原始商品名称
                    "matches": matches  # 包含:milvus_item_name真实商品名称 + score
                })

            except Exception as e:
                self.logger.error(f"查询商品名 '{item_names[i]}' 时出错: {e}")

        self.logger.info(f"获得Milvus,Top5匹配结果: {results}")
        return results

    def _step_6_align_item_names(self, query_results) -> dict:
        """
        对齐规则（优先级a>b>c>d）：
                a  如果只有一个匹配结果评分高于0.85 → 直接确认该商品名
                b  如果多条匹配结果评分超过0.85 → 优先取与原始提取名相同的，无则取分数最高的
                c  如果无0.85分以上结果 → 取分数≥0.6的最高前5个作为候选
                d  如果无0.6分及以上结果 → 不返回任何商品名（确认+候选均为空）
        :return: 
                 {
                     "confirmed_item_names": ["确认商品名1", "确认商品名2"],  
                     "options": ["候选商品名1", "候选商品名2", ...]        
                 }
        """
        confirmed_item_names = set()
        options = set()

        for res in query_results:
            matches = res.get("matches", []) or []
            if not matches:
                continue

            # 筛选高置信度：score>0.85
            high = [m for m in matches if m.get("score", 0) > 0.85]
            # 筛选中置信度：0.6<=score<=0.85
            mid = [m for m in matches if m.get(
                "score", 0) >= 0.6 and m.get("score", 0) <= 0.85]

            # a/b规则: 所有评分高于0.85的都可以直接确认item_name
            if len(high) > 0:
                for m in high:
                    confirmed_item_names.add(m.get("item_name"))
                continue

            # 注：高置信度列表high为空时才会走到此处（规则a/b均不满足）
            if len(mid) > 0:
                # 取中置信度结果的前5个，加入候选列表
                for m in mid[:3]:
                    options.add(m.get("item_name"))

            # 规则d: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空

        return {
            "confirmed_item_names": list(confirmed_item_names),
            "options": list(options),
        }

    def _step_7_check_confirmation(self, state, align_result, history):
        """
        分3种分支更新state，并同步更新历史消息的商品名关联
        """
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])

        # 分支A：有确认的商品名（高置信度，无需用户确认）
        if confirmed:
            """ 
            # 收集历史消息中未关联商品名的消息ID（需批量更新关联）
            # 回溯关联：之前的模糊提问（"华为笔记本怎么样"）关联上具体商品名
            # 后续检索更精准：可以根据商品名过滤历史
            # 统计某个商品的咨询频率，后期可用于推荐系统！！！ 
            """
            # 收集，历史消息中未关联商品名的消息ID
            ids_to_update = []
            for msg in history:
                if not msg.get("item_names"):  # 仅更新item_names为空的历史消息，避免重复关联、覆盖
                    mid = msg.get("_id")
                    if mid:
                        ids_to_update.append(str(mid))  # 转为字符串，避免ID格式问题

            # 批量更新，历史消息的商品名关联
            if ids_to_update:
                update_message_item_names(ids_to_update, confirmed)

            state["item_names"] = confirmed
            return state

        '''下面 低置信度兜底处理========================='''

        # 分支B：无确认商品名，但有候选商品名（中置信度，需用户明确）
        # 优化，按置信度排名Append list
        if options:
            # 候选商品名拼接为字符串，格式："商品1、商品2、商品3"
            options_str = "、".join(options)
            # 构造向用户确认的提示语
            answer = f"您是想问以下哪个产品：{options_str}？请明确一下型号。"
            # 更新会话状态：设置确认提示语、清空商品名列表
            state["answer"] = answer
            state["item_names"] = []
            return state

        # 分支C：无确认商品名，且无候选商品名（无匹配结果，需用户重新提供）
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        state["item_names"] = []
        return state

    def _step_8_write_history(self, state, session_id, rewritten_query, message_id):
        """
         核心处理：（用户问题、助手答案、商品名、改写查询）写入MongoDB的会话历史
         1. 写入助手答案（若有）；2. 更新用户原始问题的关联信息
         :param state: 字典 - step6更新后的会话状态，包含answer/item_names等字段
         :param session_id: 字符串 - 会话唯一标识
         :param rewritten_query: 字符串 - step3改写后的完整问题
         :param message_id: 字符串 - 本次用户问题的消息唯一ID
         :return:
         """
        # 若会话状态中有助手答案（分支B/C），写入助手消息到历史
        if state.get("answer"):
            save_chat_message(
                session_id=session_id,
                role="assistant",
                text=state["answer"],
                rewritten_query="",  # 助手消息无需改写查询，设为空
                item_names=state.get("item_names", [])  # 关联的商品名列表（分支B/C均为空）
            )

        # 更新本次用户原始问题的关联信息
        save_chat_message(
            session_id=session_id,
            role="user",
            text=state["original_query"],
            rewritten_query=rewritten_query,
            item_names=state.get("item_names", []),  # 补充关联的商品名列表(高/中置信度)
            message_id=message_id
        )

        return state


if __name__ == "__main__":
    from tool.logger import setup_logging
    setup_logging()
    init_state = {
        # HUAWEI MateBook
        "original_query": "介绍一下HUAWEI的产品？",
        "session_id": "test_session_003"
    }

    node_item_name_confirm = NodeItemNameConfirm()
    result = node_item_name_confirm(init_state)
    json_state = json_util.dumps(result, ensure_ascii=False, indent=4)
    print(json_state)
