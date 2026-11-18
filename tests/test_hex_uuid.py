"""统一 UUID 出参格式：不带连字符的 32 位 hex，可空字段输出 null。"""

from uuid import uuid4

from app.common.schema import ApiOutModel, HexUUID


class _Out(ApiOutModel):
    id: HexUUID
    parent_id: HexUUID | None = None


def test_hex_uuid_serialization() -> None:
    value = uuid4()
    data = _Out(id=value, parent_id=None).model_dump(by_alias=True, mode="json")
    assert data == {"id": value.hex, "parentId": None}


def test_hex_uuid_serialization_in_python_mode() -> None:
    """SSE 端点用 model_dump()（python 模式）再交给编码器，不能留下 UUID 对象。"""
    value = uuid4()
    data = _Out(id=value, parent_id=value).model_dump(by_alias=True)
    assert data == {"id": value.hex, "parentId": value.hex}
