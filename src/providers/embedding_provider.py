from typing import Dict, List

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymilvus.model.hybrid import BGEM3EmbeddingFunction  # pragma: no cover

from src.config.vo.embedding_config import embedding_config

_bge_m3_ef: "BGEM3EmbeddingFunction | None" = None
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


def get_bge_m3_ef() -> "BGEM3EmbeddingFunction":
    """获取 BGE-M3 模型单例对象。"""
    global _bge_m3_ef
    if _bge_m3_ef is not None:
        return _bge_m3_ef

    try:
        from pymilvus.model.hybrid import BGEM3EmbeddingFunction  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Missing dependency 'pymilvus'. Install it to enable embedding generation."
        ) from e

    _bge_m3_ef = BGEM3EmbeddingFunction(
        model_name=embedding_config.bge_m3_path,
        device=embedding_config.bge_device,
        use_fp16=embedding_config.bge_fp16,
    )
    return _bge_m3_ef


def generate_embeddings(texts: List[str]) -> Dict[str, List]:
    """
    为文本生成向量嵌入。
    返回：
    - dense: List[List[float]]
    - sparse: List[Dict[int,float]]
    """
    model = get_bge_m3_ef()
    embeddings = model.encode_documents(texts)

    processed_sparse = []
    for i in range(len(texts)):
        sparse_indices = embeddings["sparse"].indices[
            embeddings["sparse"].indptr[i] : embeddings["sparse"].indptr[i + 1]
        ].tolist()
        sparse_data = embeddings["sparse"].data[
            embeddings["sparse"].indptr[i] : embeddings["sparse"].indptr[i + 1]
        ].tolist()
        sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
        processed_sparse.append(sparse_dict)

    return {
        "dense": [emb.tolist() for emb in embeddings["dense"]],
        "sparse": processed_sparse,
    }

