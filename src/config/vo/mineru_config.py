from dataclasses import dataclass
import os

from dotenv import load_dotenv

# 提前加载.env配置文件
load_dotenv()


@dataclass
class MineruConfig:
    base_url: str
    api_token: str
    return_zip_dir: str
    up_doc_dir: str
    model_version: str = "vlm"
    poll_timeout_seconds: int = 300
    poll_interval_seconds: int = 3
    request_timeout_seconds: int = 10


mineru_config = MineruConfig(
    base_url=os.getenv("MINERU_BASE_URL"),
    api_token=os.getenv("MINERU_API_TOKEN"),
    return_zip_dir=os.getenv("MINERU_RETURN_ZIP_DIR", ""),
    up_doc_dir=os.getenv("MINERU_UP_DOC_DIR", ""),
    model_version=os.getenv("MINERU_MODEL_VERSION", "vlm"),
    poll_timeout_seconds=int(os.getenv("MINERU_POLL_TIMEOUT_SECONDS", "300")),
    poll_interval_seconds=int(os.getenv("MINERU_POLL_INTERVAL_SECONDS", "3")),
    request_timeout_seconds=int(os.getenv("MINERU_REQUEST_TIMEOUT_SECONDS", "10")),
)

