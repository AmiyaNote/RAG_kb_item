from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass
class MongoConfig:
    url: str
    username: str | None
    password: str | None
    auth_source: str
    db_name: str


mongo_config = MongoConfig(
    url=os.getenv("MONGO_URL"),
    username=os.getenv("MONGO_USERNAME"),
    password=os.getenv("MONGO_PASSWORD"),
    auth_source=os.getenv("MONGO_AUTH_SOURCE", "admin"),
    db_name=os.getenv("MONGO_DB_NAME"),
)

