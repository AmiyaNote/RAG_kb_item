import json
import logging

from minio import Minio

from src.config.db.minio_config import minio_config

_logger = logging.getLogger(__name__)
_minio_client = None


def _init_minio_client() -> Minio | None:
    try:
        client = Minio(
            endpoint=minio_config.endpoint,
            access_key=minio_config.access_key,
            secret_key=minio_config.secret_key,
            secure=False,
        )
        if not client.bucket_exists(minio_config.bucket_name):
            client.make_bucket(minio_config.bucket_name)

        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": ["*"]},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{minio_config.bucket_name}/*"],
                }
            ],
        }
        client.set_bucket_policy(minio_config.bucket_name, json.dumps(policy))
        return client
    except Exception as e:
        _logger.error("Minio init failed: %s", e)
        return None


def get_minio_client() -> Minio | None:
    """获取全局单例的 Minio 客户端。"""
    global _minio_client
    if _minio_client is None:
        _minio_client = _init_minio_client()
    return _minio_client
