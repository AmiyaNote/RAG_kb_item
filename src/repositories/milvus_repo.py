import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

try:
    from pymilvus import AnnSearchRequest, DataType, MilvusClient, WeightedRanker  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    AnnSearchRequest = None  # type: ignore[assignment]
    DataType = None  # type: ignore[assignment]
    MilvusClient = Any  # type: ignore[assignment,misc]
    WeightedRanker = None  # type: ignore[assignment]

from src.config.db.milvus_config import milvus_config
from src.repositories.db_client.milvus_client import get_milvus_client

_logger = logging.getLogger(__name__)

__all__ = [
    "get_milvus_client",
    "escape_milvus_string",
    "ensure_chunks_collection",
    "create_chunks_collection",
    "clear_chunks_by_file_title",
    "insert_chunks",
    "create_hybrid_search_requests",
    "hybrid_search",
]

def _require_pymilvus() -> None:
    if AnnSearchRequest is None or WeightedRanker is None or DataType is None:
        raise ModuleNotFoundError(
            "Missing dependency 'pymilvus'. Install it to enable Milvus repository operations."
        )


def escape_milvus_string(value: str) -> str:
    """Milvus 过滤表达式中字符串的安全转义。"""
    value = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("'", "\\'")
    )
    return value


def ensure_chunks_collection(
    client: MilvusClient,
    vector_dimension: int,
    collection_name: Optional[str] = None,
) -> str:
    """确保 chunks 集合存在，不存在则创建（含 Schema + 索引）。"""
    if collection_name is None:
        collection_name = milvus_config.chunks_collection

    if not client.has_collection(collection_name):
        create_chunks_collection(
            client=client,
            collection_name=collection_name,
            vector_dimension=vector_dimension,
        )

    return collection_name


def create_chunks_collection(
    client: MilvusClient,
    collection_name: str,
    vector_dimension: int,
) -> None:
    """创建 chunks 集合（Schema + 索引）。"""
    _require_pymilvus()
    schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

    schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)
    schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)
    schema.add_field(field_name="part", datatype=DataType.INT8)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dimension)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_name="dense_vector_index",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_name="sparse_inverted_index",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"},
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )


def clear_chunks_by_file_title(
    client: MilvusClient,
    file_title: str,
    collection_name: Optional[str] = None,
) -> None:
    """基于 file_title 清理旧数据（幂等）。"""
    if collection_name is None:
        collection_name = milvus_config.chunks_collection

    safe_file_title = escape_milvus_string(file_title)
    client.delete(collection_name=collection_name, filter=f"file_title=='{safe_file_title}'")


def insert_chunks(
    client: MilvusClient,
    chunks: List[Dict[str, Any]],
    collection_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """批量插入 chunks，并将 Milvus 自增主键回填为字符串 chunk_id。"""
    if collection_name is None:
        collection_name = milvus_config.chunks_collection

    data_to_insert: List[Dict[str, Any]] = []
    for item in chunks:
        item_copy = item.copy()
        if "part" not in item_copy:
            item_copy["part"] = 0
        data_to_insert.append(item_copy)

    insert_result = client.insert(collection_name=collection_name, data=data_to_insert)
    inserted_ids = insert_result.get("ids", []) if isinstance(insert_result, dict) else []

    if inserted_ids:
        for idx, _ in enumerate(data_to_insert):
            if idx < len(inserted_ids):
                data_to_insert[idx]["chunk_id"] = str(inserted_ids[idx])

    return data_to_insert


def create_hybrid_search_requests(
    dense_vector,
    sparse_vector,
    dense_params=None,
    sparse_params=None,
    expr=None,
    limit=5,
):
    """构建 Milvus 混合搜索请求对象。"""
    _require_pymilvus()
    if dense_params is None:
        dense_params = {"metric_type": "COSINE"}
    if sparse_params is None:
        sparse_params = {"metric_type": "IP"}

    dense_req = AnnSearchRequest(
        data=[dense_vector],
        anns_field="dense_vector",
        param=dense_params,
        expr=expr,
        limit=limit,
    )

    sparse_req = AnnSearchRequest(
        data=[sparse_vector],
        anns_field="sparse_vector",
        param=sparse_params,
        expr=expr,
        limit=limit,
    )

    return [dense_req, sparse_req]


def hybrid_search(
    client,
    collection_name,
    reqs,
    ranker_weights=(0.5, 0.5),
    norm_score=False,
    limit=5,
    output_fields=None,
    search_params=None,
):
    """执行 Milvus 稠密 + 稀疏向量混合搜索。"""
    _require_pymilvus()
    try:
        rerank = WeightedRanker(ranker_weights[0], ranker_weights[1], norm_score=norm_score)
        if output_fields is None:
            output_fields = ["item_name"]

        res = client.hybrid_search(
            collection_name=collection_name,
            reqs=reqs,
            ranker=rerank,
            limit=limit,
            output_fields=output_fields,
            search_params=search_params,
        )

        _logger.info(
            "Milvus混合搜索完成，集合[%s]共检索到%d条结果",
            collection_name,
            len(res[0]),
        )
        return res
    except Exception as e:
        _logger.error(
            "Milvus混合搜索执行失败，集合[%s]：%s",
            collection_name,
            e,
            exc_info=True,
        )
        return None
