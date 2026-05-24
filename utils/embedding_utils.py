# utils/embedding_utils.py

from ast import List
from typing import Dict
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from config.embedding_config import embedding_config

# 模型单例对象，避免重复初始化
_bge_m3_ef = None
_bge_warmed_up = False


def warmup_bge_m3(text: str = "warmup") -> None:
    """
    BGE-M3 热启动：加载模型并执行一次向量化。
    须在进程内首次使用 LangChain/OpenAI 之前调用，避免 Windows 下原生库加载顺序冲突导致进程退出。
    重复调用无副作用。
    """
    global _bge_warmed_up
    if _bge_warmed_up:
        return
    generate_embeddings([text])
    _bge_warmed_up = True


def get_bge_m3_ef():
    """
    获取BGE-M3模型单例对象，自动加载环境变量配置
    :return: 初始化完成的BGEM3EmbeddingFunction实例
    """
    global _bge_m3_ef
    if _bge_m3_ef is not None:
        return _bge_m3_ef

    _bge_m3_ef = BGEM3EmbeddingFunction(
        model_name=embedding_config.bge_m3_path,
        device=embedding_config.bge_device,
        use_fp16=embedding_config.bge_fp16
    )
    return _bge_m3_ef

def generate_embeddings(texts) -> Dict[str, List]:
    """
    为文本生成向量嵌入
    :param texts: 要生成嵌入的文本列表
    :return: 包含dense和sparse向量的字典
    """
    model = get_bge_m3_ef()
    embeddings = model.encode_documents(texts)
    processed_sparse = []
    for i in range(len(texts)):
        sparse_indices = embeddings["sparse"].indices[embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i+1]].tolist()
        sparse_data = embeddings["sparse"].data[embeddings["sparse"].indptr[i]:embeddings["sparse"].indptr[i+1]].tolist()
        sparse_dict = {k: v for k, v in zip(sparse_indices,sparse_data)}
        processed_sparse.append(sparse_dict)

    return {
        "dense": [emb.tolist() for emb in embeddings["dense"]],
        "sparse": processed_sparse
    }