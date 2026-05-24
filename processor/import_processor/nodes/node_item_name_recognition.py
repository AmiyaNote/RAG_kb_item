import json
import logging
from typing import Tuple, Dict, List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pymilvus import DataType

from config.lm_config import lm_config
from config.milvus_config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState, Chunk
from tool.logger import setup_logging
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import get_milvus_client, escape_milvus_string


class NodeItemNameRecognition(BaseNode):
    """
    主体识别节点：主体识别与标签提取
    """

    name: str = "node_item_name_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        LangGraph 核心节点：识别商品主体名称 + 导入商品主体名称
        流程总览：
            调用大模型识别商品名称
            回填商品名称到状态和切片
            生成[商品名称]的稠密/稀疏向量,  [chunks]的的稠密/稀疏向量 在后续章节导入。
            将数据存入Milvus向量数据库
        """
        file_title, chunks = self._step_1_get_inputs(state)

        # 构建大模型识别的上下文 = 前3个chunks组成的识别用的context
        context = self._step_2_build_context(chunks)

        # 商品主体名称 通过llm识别 top3chunks.context
        item_name = self._step_3_call_llm(file_title, context)

        self._step_4_update_chunks(state, chunks, item_name)

        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)

        # item_name插入集合milvus.kb_item_names ，（不包括chunks插入集合milvus.kb_chunks）
        self._step_6_save_to_milvus(file_title, item_name, dense_vector, sparse_vector)

        self.logger.info(f"--- 【LLM识别主体名称 + 主体名称导入Milvus】完成:file_title： {file_title} ---")

        # _step_4完成state最后更新
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, List[Chunk]]:

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)
        chunks: List[Chunk] = state.get("chunks")

        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return file_title, chunks

    def _step_2_build_context(self, chunks: List[Chunk]) -> str:
        """
        构造大模型商品名称识别的标准化上下文
        """
        parts: List[str] = []
        total_chars = 0
        # 默认[:3]取前三chunk
        for idx, chunk in enumerate(chunks[:self.config.item_name_chunk_k], start=1):

            # 1. 提取前k的切片，避免上下文过长
            title = chunk.get("title").strip()
            content = chunk.get("content").strip()

            # 2. 格式化切片
            piece = f"【切片{idx}】\n标题{title}\n内容：{content}"
            parts.append(piece)

            # 3. 计算累计的字符数
            total_chars += len(piece)

            # 4. 判断是否需要继续 加chuck
            if total_chars > self.config.item_name_chunk_size:
                break

        context = "\n\n".join(parts).strip()
        final_context = context[:self.config.item_name_chunk_size]

        return final_context

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        """
        调用大模型实现商品名称/型号精准识别
        核心特性：
            - 提示词解耦：通过load_prompt加载本地模板，无需硬编码
            - 格式兼容：兼容不同LLM客户端返回格式，防止属性报错
            - 异常兜底：全异常捕获，大模型服务不可用时不影响主流程
        """
        if not context:
            return file_title

        try:
            # 2. 加载商品名称识别prompt模板，动态传入文件标题和上下文
            # 构建大模型提示词（Prompt）
            # f"""的，f可以识别字符串中的变量，比如：{file_title}。""" """可以保留换行, ''普通写法要写\n
            prompt = f"""
                       请从以下信息中识别出商品名称与型号：
                       文件名：{file_title}

                       正文切片（用于辅助识别）：
                       {context}

                       要求：
                       1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
                       2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
                       3. 如果无法识别商品名称,请返回空字符串。
                       """
            # 3. 初始化大模型客户端
            llm = ChatOpenAI(
                model=lm_config.llm_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                extra_body={"enable_thinking": False}
            )

            # 4. 标准化构建大模型对话消息：SystemMessage定义角色 + HumanMessage传递业务请求
            messages = [
                SystemMessage(content="你是一个专业的商品名称识别模型，请根据提供的信息，识别商品名称。"),
                HumanMessage(content=prompt)
            ]

            resp = llm.invoke(messages)
            item_name = resp.content
            item_name = item_name.replace(" ", "").replace("\n", "").replace("\r", "").replace("\t", "")

            # 大模型返回空 → 用文件标题兜底
            if not item_name:
                return file_title

            return item_name

        # 捕获所有异常：大模型调用超时、网络错误、格式错误等，均不中断主流程
        except Exception as e:
            self.logger.exception(f"【模型调用异常，item_name用file_title兜底】，失败原因：{str(e)}")
            return file_title

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: List[Chunk], item_name: str):
        """
            所有切片关联同一商品名称，保证后续向量入库、检索时的维度一致性
        """
        for chunk in chunks:
            chunk["item_name"] = item_name

        state["chunks"] = chunks
        state["item_name"] = item_name

    def _step_5_generate_vectors(self, item_name: str) -> Tuple[List, Dict]:
        """
        商品名称生成 BGE-M3 稠密 + 稀疏双向量（Milvus 向量检索核心）
        核心说明：
            - 稠密向量（dense_vector）：BGE-M3 固定 1024 维，记录文本深层语义信息
            - 稀疏向量（sparse_vector）：变长键值对，记录文本关键词/特征位置信息
        依赖工具：
            generate_embeddings：封装 BGE-M3 模型，批量生成双向量，兼容单条/批量输入
        return：
            Tuple[List, Dict]
        """

        if not item_name:
            return None, None

        vectors = generate_embeddings([item_name])
        return vectors["dense"][0], vectors["sparse"][0]

    def _step_6_save_to_milvus(self, file_title: str, item_name: str, dense_vector,
                               sparse_vector):
        """
        将商品名称、文件标题、双向量持久化到 Milvus 向量数据库
        核心逻辑：
            幂等性处理：删除同名商品数据，避免重复存储
            数据插入：构造符合 Schema 的数据，非空向量才添加
            集合加载：插入后强制加载集合，确保数据立即可查/Attu 可见

        """

        try:

            milvus_client = get_milvus_client()
            if not milvus_client:
                self.logger.warning("无法获取 Milvus 客户端（连接失败），跳过数据保存")
                return

            collection_name = milvus_config.item_name_collection  # Milvus集合名称
            if not milvus_client.has_collection(collection_name):
                self._create_item_name_collection(collection_name, milvus_client)

            # 幂等性处理：删除同名商品数据（避免重复存储）
            # 转义商品名称（防止特殊字符导致filter解析失败）
            safe_item_name = escape_milvus_string(item_name)

            # Milvus的查询语句DQL
            filter_expr = f'item_name=="{safe_item_name}"'
            # 删除符合条件的数据，实际生产是【软删除】
            milvus_client.delete(collection_name=collection_name, filter=filter_expr)

            # data插入Milvus
            data = {
                "file_title": file_title,  # 文件标题
                "item_name": item_name,  # 商品名称
                "dense_vector": dense_vector,  # dense_vector=稠密向量(1024维列表)
                "sparse_vector": sparse_vector  # sparse_vector=稀疏向量(字典格式)
            }
            omitZeroDict = milvus_client.insert(collection_name=collection_name, data=[data])

            self.logger.info(
                f"【Milvus插入数据成功】：file_title:{file_title}, item_name:{item_name},插入Milvus返回信息：{omitZeroDict}")

        except Exception as e:
            self.logger.warning(f"【数据存入Milvus失败】，原因：{str(e)}", exc_info=True)

    def _create_item_name_collection(self, collection_name, milvus_client):
        # 创建Schema（数据结构定义）
        # auto_id=True：主键自动生成；enable_dynamic_field=True：支持动态字段（允许插入 Schema 中未定义的字段）
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)

        # 添加主键字段（INT64类型，自增）
        schema.add_field(
            field_name="pk",
            datatype=DataType.INT64,
            is_primary=True,
            auto_id=True
        )
        # 添加文件标题字段（VARCHAR类型，最大长度65535）
        schema.add_field(
            field_name="file_title",
            datatype=DataType.VARCHAR,
            max_length=100
        )
        # 添加商品名称字段（VARCHAR类型，最大长度65535）
        schema.add_field(
            field_name="item_name",
            datatype=DataType.VARCHAR,
            max_length=100
        )
        # 添加稠密向量字段（FLOAT_VECTOR类型，1024维，BGE-M3模型固定维度）
        schema.add_field(
            field_name="dense_vector",
            datatype=DataType.FLOAT_VECTOR,
            dim=1024
        )
        # 添加稀疏向量字段（SPARSE_FLOAT_VECTOR类型，变长，适配BGE-M3的稀疏向量）
        schema.add_field(
            field_name="sparse_vector",
            datatype=DataType.SPARSE_FLOAT_VECTOR
        )

        # 3. 构建索引参数（提升向量检索性能）
        index_params = milvus_client.prepare_index_params()
        # 为稠密向量创建索引（IVF_FLAT：兼容性好，适合小数据量）
        # 核心是 “先聚类分桶、再桶内暴力精确检索”。
        index_params.add_index(
            field_name="dense_vector",  # 字段名
            index_name="dense_vector_index",  # 索引名
            index_type="IVF_FLAT",  # 索引类型（兼容所有Milvus版本）
            metric_type="COSINE",  # 相似度计算方式（余弦相似度）
            params={"nlist": 128}  # 聚类数（影响检索精度/速度）
        )

        # 为稀疏向量创建索引（SPARSE_INVERTED_INDEX：稀疏向量专用索引）
        index_params.add_index(
            field_name="sparse_vector",  # 字段名
            index_name="sparse_vector_index",  # 索引名
            index_type="SPARSE_INVERTED_INDEX",  # 索引类型
            metric_type="IP",  # 相似度计算方式（内积）
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                # 高效的稀疏检索算法

                "normalize": True,
                # ↑ L2 归一化，让内积 (IP) 等价于余弦相似度

                "quantization": "none"
                # ↑ 关闭量化，保持原始精度：模型生成的向量已经压缩的一半的精度了（BGE_FP16=1），这里就不再压缩了
                # "quantization": "none" → 存储原始向量，不压缩
                # "quantization": "sq8" → 存储压缩后的向量（8-bit 量化
            })

        # 4. 创建集合（Schema + 索引）
        milvus_client.create_collection(
            collection_name=collection_name,
            schema=schema,
            index_params=index_params
        )


if __name__ == "__main__":
    setup_logging()

    md_path = r"C:\3PyProject\ZgzkS1\doc\output\HUAWEI MateBook B3-420 用户指南-(NDZ,Windows11_01,zh-cn)\chunks.json"

    with open(md_path, "r", encoding="utf-8") as f:
        chunks_json = f.read()

    chunks = json.loads(chunks_json)
    init_state = {
        "chunks": chunks,
        "file_title": "HUAWEI MateBook B3-420 用户指南-(NDZ,Windows11_01,zh-cn)"
    }

    # 执行核心处理流程
    node_item_name_recognition = NodeItemNameRecognition()
    result = node_item_name_recognition(init_state)

    logging.getLogger().info(json.dumps(result, ensure_ascii=False, indent=4))
