import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    from bson import ObjectId  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    ObjectId = None  # type: ignore[assignment]

try:
    from pymongo import ASCENDING  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    ASCENDING = None  # type: ignore[assignment]

from src.repositories.db_client.mongo_client import get_chat_message_collection

_logger = logging.getLogger(__name__)

__all__ = [
    "clear_history",
    "save_chat_message",
    "update_message_item_names",
    "get_recent_messages",
]


def clear_history(session_id: str) -> int:
    """清空指定会话的所有历史对话记录。"""
    collection = get_chat_message_collection()
    try:
        result = collection.delete_many({"session_id": session_id})
        _logger.info("Deleted %d messages for session %s", result.deleted_count, session_id)
        return result.deleted_count
    except Exception as e:
        _logger.error("Error clearing history for session %s: %s", session_id, e)
        return 0


def save_chat_message(
    session_id: str,
    role: str,
    text: str,
    rewritten_query: str = "",
    item_names: List[str] = None,
    image_urls: List[str] = None,
    message_id: str = None,
) -> str:
    """写入或更新单条会话记录。"""
    if ObjectId is None:
        raise ModuleNotFoundError("Missing dependency 'bson'. Install it to enable MongoDB operations.")
    ts = datetime.now().timestamp()
    document = {
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query or "",
        "item_names": item_names,
        "image_urls": image_urls,
        "ts": ts,
    }

    collection = get_chat_message_collection()
    if message_id:
        collection.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document},
        )
        return message_id

    result = collection.insert_one(document)
    return str(result.inserted_id)


def update_message_item_names(ids: List[str], item_names: List[str]) -> int:
    """批量更新历史会话记录的关联商品名称。"""
    collection = get_chat_message_collection()
    try:
        if ObjectId is None:
            raise ModuleNotFoundError("Missing dependency 'bson'. Install it to enable MongoDB operations.")
        object_ids = [ObjectId(i) for i in ids]
        result = collection.update_many(
            {"_id": {"$in": object_ids}},
            {"$set": {"item_names": item_names}},
        )
        _logger.info(
            "Updated %d records to item_names: %s",
            result.modified_count,
            item_names,
        )
        return result.modified_count
    except Exception as e:
        _logger.error("Error updating history item_names: %s", e)
        return 0


def get_recent_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """查询指定会话的最近 N 条对话记录，按时间正序返回。"""
    collection = get_chat_message_collection()
    try:
        if ASCENDING is None:
            raise ModuleNotFoundError("Missing dependency 'pymongo'. Install it to enable MongoDB operations.")
        cursor = (
            collection.find({"session_id": session_id})
            .sort("ts", ASCENDING)
            .limit(limit)
        )
        return list(cursor)
    except Exception as e:
        _logger.error("Error getting recent messages: %s", e)
        return []


if __name__ == "__main__":
    clear_history("test_session_003")
    sid = "test_session_003"
    save_chat_message(sid, "user", "你好，有HUAWEI 的显示器 的用户指南 吗？")
    save_chat_message(sid, "assistant", "你好！请问你想询问哪个型号？")
    save_chat_message(sid, "user", "B3-271Q")
    save_chat_message(sid, "assistant", "有的，请稍等")
