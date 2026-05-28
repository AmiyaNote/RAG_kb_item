import json
from datetime import date, datetime
from decimal import Decimal
from uuid import UUID

try:
    from bson import ObjectId  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    ObjectId = None  # type: ignore[assignment]


class MongoEncoder(json.JSONEncoder):
    def default(self, obj):
        if ObjectId is not None and isinstance(obj, ObjectId):
            return str(obj)
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, Decimal):
            return float(obj)
        if isinstance(obj, UUID):
            return str(obj)
        return super().default(obj)


def serialize_json(data, ensure_ascii: bool = False, indent=None, **kwargs) -> str:
    return json.dumps(data, cls=MongoEncoder, ensure_ascii=ensure_ascii, indent=indent, **kwargs)


def to_json_file(data, filepath, ensure_ascii: bool = False, indent: int = 4, **kwargs) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, cls=MongoEncoder, ensure_ascii=ensure_ascii, indent=indent, **kwargs)

