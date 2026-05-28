# config/db/milvus_config.py

from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass
class MilvusConfig:
    milvus_url: str
    chunks_collection: str
    item_name_collection: str
    search_limit: int = 5


milvus_config = MilvusConfig(
    milvus_url=os.getenv("MILVUS_URL"),
    chunks_collection=os.getenv("CHUNKS_COLLECTION"),
    item_name_collection=os.getenv("ITEM_NAME_COLLECTION"),
    search_limit=int(os.getenv("MILVUS_SEARCH_LIMIT", "5")),
)

