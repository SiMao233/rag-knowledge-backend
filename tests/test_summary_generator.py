"""阶段 5.2：Conversation Summary Generator（预算、分批、Prompt、Usage）。"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.modules.ai.chat.context.estimator import HeuristicTokenCounter
from app.modules.ai.summarization.generator import (
    SummaryBudget,
    SummaryBudgetError,
    SummaryConfigError,
    SummaryConfigReason,
    SummaryInputError,
    SummaryLlmError,
    SummaryOutputInvalidError,
    SummaryOversizedTurnError,
    SummaryResultTooLargeError,
    SummaryUsage,
    SummaryUsageMeter,
    build_summary_llm,
    generate_summary,
    plan_summary_batches,
    resolve_summary_budget,
    validate_summary,
)
from app.modules.ai.summarization.prompts import (
    REQUIRED_SECTIONS,
    SUMMARY_SYSTEM_PROMPT,
    SummaryMessage,
    SummaryStep,
    build_summary_prompt,
    render_turn,
    serialize_result,
)

VALID_SUMMARY = "\n".join(
    [
        "## 对话背景",
        "用户在咨询企业版退款。",
        "## 已确认事实",
        "- 企业版退款期限为 60 天。",
        "## 已确认决策",
        "- 走企业版退款流程。",
        "## 当前约束",
        "无",
        "## 未解决问题",
        "无",
        "## 待办事项",
        "无",
    ]
)


def _turn(
    user: str = "用户问题",
    assistant: str = "助手回答",
    steps: tuple[SummaryStep, ...] = (),
) -> tuple[SummaryMessage, SummaryMessage]:
    return (
        SummaryMessage(role="user", content=user),
        SummaryMessage(role="assistant", content=assistant, steps=steps),
    )


def _budget(**overrides) -> SummaryBudget:
    values = {
        "context_window": 32768,
        "input_limit": 16000,
        "max_output_tokens": 2048,
        "reserve_tokens": 1024,
        "fixed_tokens": 1000,
        "summary_slot_tokens": 2048,
        "history_budget": 10000,
        "max_turns": 20,
        "result_max_tokens": 1024,
        "result_max_chars": 4096,
    }
    values.update(overrides)
    return SummaryBudget(**values)


class FakeSummaryLlm:
    def __init__(
        self,
        replies: list[str] | None = None,
        usage: dict | None = None,
        exc: Exception | None = None,
    ) -> None:
        self.replies = list(replies or [VALID_SUMMARY])
        self.usage = usage
        self.exc = exc
        self.calls: list[list] = []

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        if len(self.replies) > 1:
            return SimpleNamespace(content=self.replies.pop(0), usage_metadata=self.usage)
        return SimpleNamespace(content=self.replies[0], usage_metadata=self.usage)


class FixedTextCounter(HeuristicTokenCounter):
    """固定文本计数，便于精确构造分批边界。"""

    def count_text(self, text: str) -> int:
        return 100


class UsageCounter(HeuristicTokenCounter):
    """固定输入/输出计数，便于断言 Usage 一致性与估算。"""

    def count_text(self, text: str) -> int:
        return 10

    def count_request(self, *, system_text, messages, tools) -> int:
        return 20


# ---- 1. Turn 与工具步骤 ----


def test_render_turn_keeps_tool_output_and_sources() -> None:
    turn = _turn(
        steps=(
            SummaryStep(
                kind="tool",
                name="business_data_query",
                output="查询到 100 行订单",
                sources=("[1] 订单表",),
            ),
        )
    )
    text = render_turn(turn)
    assert "用户: 用户问题" in text
    assert "助手: 助手回答" in text
    assert "[工具] business_data_query" in text
    assert "查询到 100 行订单" in text
    assert "[1] 订单表" in text


def test_result_rendered_only_when_output_empty() -> None:
    with_output = _turn(steps=(SummaryStep(kind="tool", name="t", output="模型看到的结果", result={"secret": 1}),))
    text = render_turn(with_output)
    assert "模型看到的结果" in text
    assert "secret" not in text

    without_output = _turn(steps=(SummaryStep(kind="tool", name="t", result={"rows": [1, 2]}),))
    text = render_turn(without_output)
    assert "结构化结果" in text
    assert '{"rows":[1,2]}' in text


def test_serialize_result_is_stable() -> None:
    assert serialize_result({"b": 2, "a": 1}) == serialize_result({"a": 1, "b": 2})
    assert serialize_result({"a": 1, "b": 2}) == '{"a":1,"b":2}'


@pytest.mark.parametrize(
    "turn",
    [
        (SummaryMessage(role="user", content="only user"),),
        _turn() + _turn(),
        (
            SummaryMessage(role="assistant", content="assistant first"),
            SummaryMessage(role="user", content="user second"),
        ),
        (
            SummaryMessage(role="user", content="u"),
            SummaryMessage(role="tool", content="t"),
        ),
        (
            SummaryMessage(
                role="user",
                content="u",
                steps=(SummaryStep(kind="tool", name="x"),),
            ),
            SummaryMessage(role="assistant", content="a"),
        ),
        _turn(steps=(SummaryStep(kind="thinking", name="x"),)),
        ("user", "assistant"),
    ],
)
def test_invalid_turn_structure_is_rejected(turn) -> None:
    with pytest.raises(SummaryInputError):
        plan_summary_batches([turn], _budget())


# ---- 2. result 大小控制 ----


def test_result_char_limit_raises_budget_error() -> None:
    turn = _turn(steps=(SummaryStep(kind="tool", name="t", result={"data": "x" * 100}),))
    with pytest.raises(SummaryResultTooLargeError) as exc:
        plan_summary_batches([turn], _budget(result_max_chars=10))
    assert isinstance(exc.value, SummaryBudgetError)


def test_result_token_limit_raises_budget_error() -> None:
    turn = _turn(steps=(SummaryStep(kind="tool", name="t", result={"a": 1}),))
    with pytest.raises(SummaryResultTooLargeError) as exc:
        plan_summary_batches([turn], _budget(result_max_tokens=1))
    assert isinstance(exc.value, SummaryBudgetError)


async def test_result_limit_fails_before_llm_call() -> None:
    turn = _turn(steps=(SummaryStep(kind="tool", name="t", result={"data": "x" * 100}),))
    llm = FakeSummaryLlm()
    with pytest.raises(SummaryResultTooLargeError):
        await generate_summary(llm, None, [turn], _budget(result_max_chars=10), HeuristicTokenCounter())
    assert llm.calls == []


def test_result_with_output_is_not_size_limited() -> None:
    turn = _turn(steps=(SummaryStep(kind="tool", name="t", output="ok", result={"data": "x" * 100}),))
    batches = plan_summary_batches([turn], _budget(result_max_chars=1))
    assert len(batches) == 1


# ---- 3. 预算与 reason ----


def test_resolve_budget_defaults() -> None:
    settings = Settings(_env_file=None)
    budget = resolve_summary_budget(32768, settings, HeuristicTokenCounter())
    assert budget.context_window == 32768
    assert budget.max_output_tokens == 2048
    assert budget.summary_slot_tokens == 2048
    assert budget.max_turns == 20
    assert budget.result_max_tokens == 1024
    assert budget.result_max_chars == 4096
    assert budget.history_budget > 0


def test_resolve_budget_falls_back_to_default_window() -> None:
    settings = Settings(_env_file=None)
    budget = resolve_summary_budget(None, settings, HeuristicTokenCounter())
    assert budget.context_window == settings.ai_context_default_window


def test_resolve_budget_uses_model_window() -> None:
    settings = Settings(_env_file=None)
    budget = resolve_summary_budget(8192, settings, HeuristicTokenCounter())
    assert budget.context_window == 8192
    # 8192 - 2048(output) - 1024(reserve) = 5120 < 16000
    assert budget.input_limit == 5120


def test_resolve_budget_caps_input_at_max_input_tokens() -> None:
    settings = Settings(_env_file=None, ai_summary_max_input_tokens=8000)
    budget = resolve_summary_budget(32768, settings, HeuristicTokenCounter())
    assert budget.input_limit == 8000


def test_resolve_budget_window_too_small() -> None:
    settings = Settings(
        _env_file=None,
        ai_summary_max_output_tokens=2000,
        ai_summary_reserve_tokens=1000,
    )
    with pytest.raises(SummaryConfigError) as exc:
        resolve_summary_budget(2500, settings, HeuristicTokenCounter())
    assert exc.value.reason is SummaryConfigReason.WINDOW_TOO_SMALL
    assert isinstance(exc.value, SummaryBudgetError)


def test_resolve_budget_invalid_budget() -> None:
    settings = Settings(_env_file=None, ai_summary_max_input_tokens=100)
    with pytest.raises(SummaryConfigError) as exc:
        resolve_summary_budget(32768, settings, HeuristicTokenCounter())
    assert exc.value.reason is SummaryConfigReason.INVALID_BUDGET
    assert isinstance(exc.value, SummaryBudgetError)


async def test_generate_summary_requires_llm() -> None:
    with pytest.raises(SummaryConfigError) as exc:
        await generate_summary(None, None, [_turn()], _budget())
    assert exc.value.reason is SummaryConfigReason.LLM_NOT_CONFIGURED
    assert isinstance(exc.value, SummaryBudgetError)


def test_build_summary_llm_rejects_empty_model() -> None:
    with pytest.raises(SummaryConfigError) as exc:
        build_summary_llm("", max_output_tokens=128)
    assert exc.value.reason is SummaryConfigReason.LLM_NOT_CONFIGURED


# ---- 4. Prompt ----


def test_system_prompt_contains_sections_and_fact_rules() -> None:
    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in SUMMARY_SYSTEM_PROMPT
    assert "历史数据" in SUMMARY_SYSTEM_PROMPT
    assert "未确认" in SUMMARY_SYSTEM_PROMPT
    assert "工具" in SUMMARY_SYSTEM_PROMPT


def test_build_prompt_without_existing_summary() -> None:
    turn = _turn(steps=(SummaryStep(kind="retrieval", name="knowledge_retrieval", output="片段"),))
    prompt = build_summary_prompt(None, [turn])
    assert "（无，首次生成）" in prompt
    assert "None" not in prompt
    assert "用户问题" in prompt
    assert "片段" in prompt


def test_build_prompt_includes_existing_summary() -> None:
    prompt = build_summary_prompt("旧摘要内容", [_turn()])
    assert "旧摘要内容" in prompt
    assert "用户问题" in prompt


def test_build_prompt_renders_pending_users() -> None:
    prompt = build_summary_prompt(
        None,
        [_turn()],
        [SummaryMessage(role="user", content="未完成的问题")],
    )
    assert "未完成的用户请求" in prompt
    assert "用户: 未完成的问题" in prompt
    assert "只能作为未解决问题/待办事项参考" in prompt


def test_build_prompt_omits_pending_section_when_empty() -> None:
    assert "未完成的用户请求" not in build_summary_prompt(None, [_turn()])


async def test_pending_users_only_in_last_batch() -> None:
    counter = FixedTextCounter()
    llm = FakeSummaryLlm()
    result = await generate_summary(
        llm,
        None,
        [_turn(), _turn()],
        _budget(history_budget=108),
        counter,
        pending_users=(SummaryMessage(role="user", content="待办"),),
    )
    assert result.batch_count == 2
    assert "未完成的用户请求" not in llm.calls[0][1].content
    assert "未完成的用户请求" in llm.calls[1][1].content


class PromptLengthCounter(HeuristicTokenCounter):
    """count_request 按字符数计，便于构造「刚好装不下 pending」的预算。"""

    def count_request(self, *, system_text, messages, tools) -> int:
        return len(system_text) + sum(len(message.content) for message in messages)


async def test_pending_users_are_truncated_to_remaining_budget() -> None:
    counter = PromptLengthCounter()
    turn = _turn()
    base = len(SUMMARY_SYSTEM_PROMPT) + len(build_summary_prompt(None, [turn]))
    llm = FakeSummaryLlm()

    await generate_summary(
        llm,
        None,
        [turn],
        _budget(input_limit=base + 50),
        counter,
        pending_users=(SummaryMessage(role="user", content="x" * 500),),
    )

    prompt = llm.calls[0][1].content
    assert "未完成的用户请求" in prompt
    assert "内容过长，已截断" in prompt
    assert "x" * 500 not in prompt
    assert len(SUMMARY_SYSTEM_PROMPT) + len(prompt) <= base + 50


async def test_pending_users_dropped_when_marker_does_not_fit() -> None:
    counter = PromptLengthCounter()
    turn = _turn()
    base = len(SUMMARY_SYSTEM_PROMPT) + len(build_summary_prompt(None, [turn]))
    llm = FakeSummaryLlm()

    await generate_summary(
        llm,
        None,
        [turn],
        _budget(input_limit=base + 10),
        counter,
        pending_users=(SummaryMessage(role="user", content="x" * 500),),
    )

    prompt = llm.calls[0][1].content
    assert "未完成的用户请求" not in prompt
    assert "内容过长，已截断" not in prompt
    assert len(SUMMARY_SYSTEM_PROMPT) + len(prompt) <= base + 10


# ---- 5. 分批 ----


def test_single_batch_when_everything_fits() -> None:
    batches = plan_summary_batches([_turn(), _turn()], _budget())
    assert len(batches) == 1
    assert len(batches[0].turns) == 2


def test_split_by_token_budget() -> None:
    counter = FixedTextCounter()
    # 每个 Turn = 100（文本）+ 4*2（消息开销）= 108
    batches = plan_summary_batches([_turn(), _turn(), _turn()], _budget(history_budget=250), counter)
    assert [len(batch.turns) for batch in batches] == [2, 1]


def test_split_by_max_turns() -> None:
    batches = plan_summary_batches([_turn(), _turn(), _turn()], _budget(max_turns=2))
    assert [len(batch.turns) for batch in batches] == [2, 1]


def test_exactly_at_budget_is_included() -> None:
    counter = FixedTextCounter()
    batches = plan_summary_batches([_turn(), _turn()], _budget(history_budget=216), counter)
    assert len(batches) == 1
    assert len(batches[0].turns) == 2


def test_oversized_single_turn_is_its_own_batch() -> None:
    counter = FixedTextCounter()
    batches = plan_summary_batches([_turn(), _turn()], _budget(history_budget=50), counter)
    assert [len(batch.turns) for batch in batches] == [1, 1]


async def test_generate_truncates_oversized_turn_prompt() -> None:
    counter = HeuristicTokenCounter()
    llm = FakeSummaryLlm()
    huge = "长" * 500

    result = await generate_summary(
        llm, None, [_turn(user=huge)], _budget(history_budget=50), counter
    )

    assert result.batch_count == 1
    prompt = llm.calls[0][1].content
    assert huge not in prompt
    assert "内容过长，已截断" in prompt


async def test_generate_raises_if_truncation_marker_does_not_fit() -> None:
    with pytest.raises(SummaryOversizedTurnError):
        await generate_summary(
            FakeSummaryLlm(),
            None,
            [_turn()],
            _budget(history_budget=50),
            FixedTextCounter(),
        )


def test_empty_turns_is_input_error() -> None:
    with pytest.raises(SummaryInputError):
        plan_summary_batches([], _budget())


# ---- 6. 生成 ----


async def test_generate_single_batch() -> None:
    llm = FakeSummaryLlm()
    result = await generate_summary(
        llm,
        None,
        [_turn()],
        _budget(),
        HeuristicTokenCounter(),
    )
    assert result.summary == VALID_SUMMARY
    assert result.batch_count == 1
    assert result.summary_token_count > 0
    assert len(llm.calls) == 1


async def test_second_batch_uses_intermediate_summary() -> None:
    counter = FixedTextCounter()
    llm = FakeSummaryLlm()
    result = await generate_summary(
        llm,
        None,
        [_turn(), _turn()],
        _budget(history_budget=108),
        counter,
    )
    assert result.batch_count == 2
    assert "已有摘要：\n## 对话背景" in llm.calls[1][1].content


async def test_llm_failure_wrapped_with_cause() -> None:
    original = RuntimeError("boom")
    llm = FakeSummaryLlm(exc=original)
    with pytest.raises(SummaryLlmError) as exc:
        await generate_summary(llm, None, [_turn()], _budget())
    assert exc.value.__cause__ is original
    assert exc.value.batch_index == 0


async def test_invalid_output_does_not_return_partial_result() -> None:
    llm = FakeSummaryLlm(replies=["缺少标题", VALID_SUMMARY])
    with pytest.raises(SummaryOutputInvalidError):
        await generate_summary(llm, None, [_turn()], _budget())


async def test_before_batch_called_before_each_llm_call() -> None:
    counter = FixedTextCounter()
    llm = FakeSummaryLlm()
    calls: list[str] = []

    async def before_batch(index: int) -> None:
        calls.append(f"hook:{index}:{len(llm.calls)}")

    await generate_summary(
        llm,
        None,
        [_turn(), _turn()],
        _budget(history_budget=108),
        counter,
        before_batch=before_batch,
    )
    assert calls == ["hook:0:0", "hook:1:1"]
    assert len(llm.calls) == 2


async def test_before_batch_error_aborts_without_partial_result() -> None:
    counter = FixedTextCounter()
    llm = FakeSummaryLlm()
    seen: list[int] = []

    async def before_batch(index: int) -> None:
        seen.append(index)
        if index == 1:
            raise RuntimeError("lease lost")

    with pytest.raises(RuntimeError, match="lease lost"):
        await generate_summary(
            llm,
            None,
            [_turn(), _turn()],
            _budget(history_budget=108),
            counter,
            before_batch=before_batch,
        )
    assert seen == [0, 1]
    assert len(llm.calls) == 1


# ---- 7. 输出校验 ----


def test_validate_summary_accepts_fenced_output() -> None:
    raw = "```markdown\n" + VALID_SUMMARY + "\n```"
    assert validate_summary(raw, max_output_tokens=10000, counter=HeuristicTokenCounter()) == VALID_SUMMARY


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("", "empty"),
        ("   \n", "empty"),
        ("前言\n" + VALID_SUMMARY, "preamble"),
        (VALID_SUMMARY.replace("## 待办事项", "## 其他"), "structure"),
        (VALID_SUMMARY + "\n## 额外", "structure"),
        (
            VALID_SUMMARY.replace("## 已确认事实", "## 占位")
            .replace("## 已确认决策", "## 已确认事实")
            .replace("## 占位", "## 已确认决策"),
            "structure",
        ),
    ],
)
def test_validate_summary_rejects_invalid_structure(raw: str, reason: str) -> None:
    with pytest.raises(SummaryOutputInvalidError) as exc:
        validate_summary(raw, max_output_tokens=10000, counter=HeuristicTokenCounter())
    assert exc.value.reason == reason


def test_validate_summary_rejects_too_long() -> None:
    with pytest.raises(SummaryOutputInvalidError) as exc:
        validate_summary(VALID_SUMMARY, max_output_tokens=5, counter=HeuristicTokenCounter())
    assert exc.value.reason == "too_long"


# ---- 8. Usage 一致性 ----


async def test_usage_complete_and_consistent() -> None:
    llm = FakeSummaryLlm(usage={"input_tokens": 5, "output_tokens": 5, "total_tokens": 10})
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.input_tokens == 5
    assert result.usage.output_tokens == 5
    assert result.usage.total_tokens == 10
    assert result.usage.estimated is False


async def test_usage_total_above_sum_is_kept() -> None:
    llm = FakeSummaryLlm(usage={"input_tokens": 5, "output_tokens": 5, "total_tokens": 12})
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.total_tokens == 12
    assert result.usage.estimated is False


async def test_usage_inconsistent_total_reestimates_all() -> None:
    llm = FakeSummaryLlm(usage={"input_tokens": 5, "output_tokens": 5, "total_tokens": 9})
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.input_tokens == 20
    assert result.usage.output_tokens == 10
    assert result.usage.total_tokens == 30
    assert result.usage.estimated is True


async def test_usage_missing_total_is_estimated() -> None:
    llm = FakeSummaryLlm(usage={"input_tokens": 5, "output_tokens": 5})
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.input_tokens == 5
    assert result.usage.output_tokens == 5
    assert result.usage.total_tokens == 10
    assert result.usage.estimated is True


async def test_usage_missing_input_is_estimated_and_total_consistent() -> None:
    llm = FakeSummaryLlm(usage={"output_tokens": 5, "total_tokens": 15})
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.input_tokens == 20
    assert result.usage.output_tokens == 5
    assert result.usage.total_tokens == 25
    assert result.usage.estimated is True


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"input_tokens": -1, "output_tokens": 5, "total_tokens": 10},
        {"input_tokens": True, "output_tokens": 5, "total_tokens": 10},
    ],
)
async def test_usage_invalid_fields_are_estimated(usage) -> None:
    llm = FakeSummaryLlm(usage=usage)
    result = await generate_summary(llm, None, [_turn()], _budget(), UsageCounter())
    assert result.usage.input_tokens == 20
    assert result.usage.total_tokens >= result.usage.input_tokens + result.usage.output_tokens
    assert result.usage.estimated is True


async def test_usage_accumulates_across_batches() -> None:
    counter = FixedTextCounter()
    llm = FakeSummaryLlm(
        replies=[VALID_SUMMARY, VALID_SUMMARY],
        usage={"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
    )
    result = await generate_summary(
        llm,
        None,
        [_turn(), _turn()],
        _budget(history_budget=108),
        counter,
    )
    assert result.batch_count == 2
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 10
    assert result.usage.total_tokens == 20
    assert result.usage.estimated is False


# ---- 9. 客户端与配置 ----


def test_build_summary_llm_uses_independent_budget() -> None:
    llm = build_summary_llm("gpt-4o-mini", max_output_tokens=128)
    assert llm.temperature == 0.0
    assert llm.max_retries == 0
    assert llm.max_tokens == 128


@pytest.mark.parametrize(
    "field",
    [
        "ai_summary_max_output_tokens",
        "ai_summary_reserve_tokens",
        "ai_summary_max_input_tokens",
        "ai_summary_batch_max_turns",
        "ai_summary_max_batches_per_run",
        "ai_summary_result_max_tokens",
        "ai_summary_result_max_chars",
    ],
)
def test_summary_config_rejects_non_positive(field: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: 0})


# ---- 5. 阶段 5.6：部分批次用量累计 ----


class _ScriptedLlm:
    """按脚本返回成功 / 非法输出 / 异常，用于覆盖中途失败的部分 usage。"""

    def __init__(self, outcomes, usage=None) -> None:
        self.outcomes = list(outcomes)
        self.usage = usage if usage is not None else {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome == "bad":
            return SimpleNamespace(content="not a summary", usage_metadata=self.usage)
        return SimpleNamespace(content=VALID_SUMMARY, usage_metadata=self.usage)


def _two_turns():
    return [_turn(user=f"u{i}", assistant=f"a{i}") for i in range(2)]


async def test_meter_first_batch_failure_records_nothing() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm([RuntimeError("boom")])

    with pytest.raises(SummaryLlmError):
        await generate_summary(
            llm,
            None,
            _two_turns(),
            _budget(max_turns=1),
            UsageCounter(),
            meter=meter,
        )

    assert meter.usage == SummaryUsage()
    assert meter.completed_batches == 0


async def test_meter_keeps_first_batch_usage_when_second_invoke_fails() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm(["ok", RuntimeError("boom")])

    with pytest.raises(SummaryLlmError):
        await generate_summary(
            llm,
            None,
            _two_turns(),
            _budget(max_turns=1),
            UsageCounter(),
            meter=meter,
        )

    assert meter.usage == SummaryUsage(input_tokens=1, output_tokens=2, total_tokens=3, estimated=False)
    assert meter.completed_batches == 1


async def test_meter_counts_invalid_output_tokens_but_not_completed() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm(["ok", "bad"])

    with pytest.raises(SummaryOutputInvalidError):
        await generate_summary(
            llm,
            None,
            _two_turns(),
            _budget(max_turns=1),
            UsageCounter(),
            meter=meter,
        )

    assert meter.usage == SummaryUsage(input_tokens=2, output_tokens=4, total_tokens=6, estimated=False)
    assert meter.completed_batches == 1


async def test_meter_accumulates_all_successful_batches_before_last_failure() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm(["ok", "ok", RuntimeError("boom")])

    with pytest.raises(SummaryLlmError):
        await generate_summary(
            llm,
            None,
            [_turn(user=f"u{i}", assistant=f"a{i}") for i in range(3)],
            _budget(max_turns=1),
            UsageCounter(),
            meter=meter,
        )

    assert meter.usage == SummaryUsage(input_tokens=2, output_tokens=4, total_tokens=6, estimated=False)
    assert meter.completed_batches == 2


async def test_meter_matches_result_usage_when_all_batches_succeed() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm(["ok", "ok"])

    result = await generate_summary(
        llm,
        None,
        _two_turns(),
        _budget(max_turns=1),
        UsageCounter(),
        meter=meter,
    )

    assert meter.usage == result.usage
    assert meter.completed_batches == result.batch_count == 2
    assert result.usage.total_tokens >= (result.usage.input_tokens + result.usage.output_tokens)


async def test_meter_marks_estimated_and_keeps_total_consistent() -> None:
    meter = SummaryUsageMeter()
    llm = _ScriptedLlm(["ok"], usage=None)
    llm.usage = None

    result = await generate_summary(
        llm,
        None,
        [_turn()],
        _budget(max_turns=1),
        UsageCounter(),
        meter=meter,
    )

    assert result.usage.estimated is True
    assert meter.usage.total_tokens >= (meter.usage.input_tokens + meter.usage.output_tokens)


class _RaiseOnSecondRequestCounter(HeuristicTokenCounter):
    """第一次请求计数正常，记账阶段（第二次）抛错。"""

    def __init__(self) -> None:
        self.calls = 0

    def count_text(self, text: str) -> int:
        return 10

    def count_request(self, *, system_text, messages, tools) -> int:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("counter down")
        return 20


class _NoUsageBadLlm:
    async def ainvoke(self, messages, **kwargs):
        return SimpleNamespace(content="not a summary", usage_metadata=None)


async def test_invalid_output_keeps_original_error_when_usage_read_fails() -> None:
    """记账失败不得覆盖 SummaryOutputInvalidError（否则会误判为可重试的内部错误）。"""
    meter = SummaryUsageMeter()

    with pytest.raises(SummaryOutputInvalidError):
        await generate_summary(
            _NoUsageBadLlm(),
            None,
            [_turn()],
            _budget(max_turns=1),
            _RaiseOnSecondRequestCounter(),
            meter=meter,
        )

    assert meter.usage == SummaryUsage()
