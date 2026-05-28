from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pymilvus import MilvusClient  # pragma: no cover

from src.config.db.milvus_config import milvus_config

_milvus_client = None


def get_milvus_client() -> "MilvusClient":
    """获取全局单例的 MilvusClient。"""
    global _milvus_client
    if _milvus_client is not None:
        return _milvus_client

    try:
        from pymilvus import MilvusClient  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Missing dependency 'pymilvus'. Install it to enable Milvus client access."
        ) from e

    _milvus_client = MilvusClient(uri=milvus_config.milvus_url)
    return _milvus_client
