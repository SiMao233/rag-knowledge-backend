"""阶段 5.6：失败状态的用量仍参与 Token/Cost 统计（现有口径回归）。"""

from decimal import Decimal

from app.modules.ai.analytics.registry import METRICS, MetricCode
from app.modules.usage import repository as usage_repository
from app.modules.usage import service as usage_service
from app.modules.usage.service import UsageService, UsageSource


class _FakeRepo:
    records: list = []

    def __init__(self, db) -> None:
        pass

    async def create(self, record):
        self.records.append(record)
        return record


async def test_failed_usage_still_records_tokens_and_cost(monkeypatch) -> None:
    _FakeRepo.records = []
    monkeypatch.setattr(usage_service, "UsageRepository", _FakeRepo)

    record = await UsageService(object()).record(
        UsageSource(
            input_tokens=1000,
            output_tokens=500,
            total_tokens=1500,
            input_price=Decimal("0.001"),
            output_price=Decimal("0.002"),
            call_type="summary",
            status=0,
        )
    )

    assert record is not None
    assert record.status == 0
    assert record.total_tokens == 1500
    assert record.total_cost > 0
    assert _FakeRepo.records == [record]


def test_token_and_cost_aggregations_ignore_status() -> None:
    for column in (
        usage_repository._INPUT_TOKENS_COL,
        usage_repository._OUTPUT_TOKENS_COL,
        usage_repository._TOTAL_TOKENS_COL,
        usage_repository._TOTAL_COST_COL,
    ):
        assert "status" not in str(column).lower()

    for code in (
        MetricCode.INPUT_TOKENS,
        MetricCode.OUTPUT_TOKENS,
        MetricCode.TOTAL_TOKENS,
        MetricCode.TOTAL_COST,
    ):
        assert "status" not in str(METRICS[code].expression()).lower()

    for code in (MetricCode.ERROR_COUNT, MetricCode.SUCCESS_RATE):
        assert "status" in str(METRICS[code].expression()).lower()
