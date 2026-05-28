import logging
import os
from urllib.parse import quote_plus

from typing import TYPE_CHECKING

try:
    from dotenv import load_dotenv  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from pymongo import MongoClient  # pragma: no cover
    from pymongo.collection import Collection  # pragma: no cover
    from pymongo.database import Database  # pragma: no cover

if load_dotenv is not None:
    load_dotenv()

_logger = logging.getLogger(__name__)
_mongo_client: "MongoClient | None" = None
_chat_message_collection: "Collection | None" = None


def _build_connect_url() -> str:
    mongo_url = os.getenv("MONGO_URL")
    mongo_user = os.getenv("MONGO_USERNAME")
    mongo_password = os.getenv("MONGO_PASSWORD")
    mongo_auth_source = os.getenv("MONGO_AUTH_SOURCE", "admin")

    if mongo_user and mongo_password:
        auth_str = f"{quote_plus(mongo_user)}:{quote_plus(mongo_password)}@"
        connect_url = mongo_url.replace("mongodb://", f"mongodb://{auth_str}", 1)
        sep = "&" if "?" in connect_url else "?"
        connect_url += f"{sep}authSource={mongo_auth_source}"
        return connect_url

    return mongo_url


def get_mongo_client() -> "MongoClient":
    """获取全局单例的 MongoClient。"""
    global _mongo_client
    if _mongo_client is None:
        try:
            from pymongo import MongoClient  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Missing dependency 'pymongo'. Install it to enable MongoDB access."
            ) from e

        connect_url = _build_connect_url()
        db_name = os.getenv("MONGO_DB_NAME")
        _mongo_client = MongoClient(connect_url)
        _logger.info("Successfully connected to MongoDB: %s", db_name)
    return _mongo_client


def get_mongo_db() -> "Database":
    return get_mongo_client()[os.getenv("MONGO_DB_NAME")]


def get_chat_message_collection() -> "Collection":
    """获取 chat_message 集合并确保索引存在。"""
    global _chat_message_collection
    if _chat_message_collection is None:
        collection = get_mongo_db()["chat_message"]
        collection.create_index([("session_id", 1), ("ts", -1)])
        _chat_message_collection = collection
    return _chat_message_collection
