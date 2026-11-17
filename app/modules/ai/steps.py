"""AI 对话「思考 / 检索 / 工具」统一时间线的共享 Schema 与纯函数。

放在 ai 根目录而非 chat/schema.py：chat 与 conversation 两个子包都要用（出参同构），
而现有依赖方向是 chat → conversation，若放 chat 再由 conversation 反向 import 会形成模块环。

`kind` 语义（三者混排在同一条 `steps` 时间线里，务必与前端对齐）：
- `thinking`：模型的思考文本片段，**只带 {start, end} 区间**，文本本体在同消息的 `reasoning` 字段里。
  切分**只由动作锚点驱动**（`reasoning_offset` 落在思考内部才下刀）：思考中间没有动作落点时，
  整段思考就是一个区间 —— 不做「空行 / 编号行」这类启发式切分，避免把连续思考切成一堆无意义气泡；
- `retrieval`：**后端**在进入模型前无条件执行的预检索（读了 config.knowledge_ids），
  它不是模型发起的工具调用，UI 上不应表述为「模型调用了工具」；
- `tool`：**模型**通过 tool_calls 自主发起的工具调用（knowledge_retrieval / web_search）。

存储分层（重要）：DB 的 `ai_message.steps` **只存动作**（retrieval / tool，各带 `reasoning_offset` 锚点）；
`thinking` 条目**不落库**，由 `build_timeline()` 在读时（或流式 done 时）派生。好处：
零迁移、老消息立即获得时间线、切分规则改进后历史消息自动跟随。

来源（`sources`）：知识库检索类动作步骤自带 `AiSourceOut` 列表（每个命中 chunk 一条）。
与 `thinking` 相反，`sources` 是**落库快照**——写入时定格，文档之后改名/删除不影响历史消息
（保留「模型当时看到的内容」），因此历史接口无需回查 MySQL。其 `index` 就是提示词与正文里 `[n]` 的 n，
**在单次请求内全局唯一**（预检索块与工具返回块共用一个计数器，前端据此把正文角标换成可点击来源卡片）。

⚠️ 契约影响：`steps` 是「思考 + 动作」的混合时间线，因此
- `steps.length` **不等于**动作数，统计动作要 `filter(kind != "thinking")`；
- 渲染 thinking 必须同时取同消息的 `reasoning` 字段（`reasoning[start:end]`）。
"""

from enum import StrEnum

from pydantic import Field

from app.common.enums import CapabilityCode
from app.common.schema import ApiOutModel


class StepKind(StrEnum):
    """步骤类型：思考片段 / 后端预检索 / 模型发起的工具调用。"""

    THINKING = "thinking"
    RETRIEVAL = "retrieval"
    TOOL = "tool"


class ResultKind(StrEnum):
    """工具结构化结果（`result.kind`）的**已登记类型**（单一真相源）。

    为什么需要登记：工具把结构化数据放进 `ToolMessage.artifact`，而 artifact 是任意对象
    （知识库检索放的是 `sources` 列表）。为避免把**普通字典**误判成结构化结果，
    只有 `kind` 命中本枚举的 dict 才会被识别为 `result`；新增类型必须在此登记，
    否则按非结构化 artifact 忽略（并记 debug 日志）。

    `table`：二维表格（列定义 + 行数据），前端据此渲染表格 / 自行选图。
    `series`：多指标 × 单维度（分类轴 + 每个指标一个系列），前端据此渲染多系列图 / 宽表。
    """

    TABLE = "table"
    SERIES = "series"


# 工具结构化结果（`steps[].result`）的尺寸上限（UTF-8 字节）。
# 工具侧先按**最终 JSON 的实际字节数**缩减行数（见 analytics.query.fit_result）；
# 这里保留最终守卫：任何来源的 artifact 超限时只丢弃 result，避免撑大 SSE 帧与
# `ai_message.steps`（JSON 列）。两处共用同一个常量，避免各写一份。
RESULT_MAX_BYTES = 64 * 1024


class SourceType(StrEnum):
    """来源类型：当前仅知识库检索；`WEB` 为后续联网搜索预留。"""

    KNOWLEDGE = "knowledge"
    WEB = "web"


class AiSourceOut(ApiOutModel):
    """一次检索命中的**来源条目**（一个 chunk 一条，挂在对应动作步骤的 `sources` 上）。

    与提示词编号的关系（前端做引用角标高亮的依据）：`index` 就是提示词与正文里 `[n]` 的 n，
    **在单次请求内全局唯一**——预检索块与工具返回块共用一个计数器，不会各自从 1 重新开始，
    因此正文里出现 `[3]` 时能唯一映射到某条来源。

    存储差异（务必与 `thinking` 区分）：`sources` 是**落库快照**，不是读时派生，
    文档改名/删除后历史消息仍显示当时的文档名。
    """

    index: int = Field(
        description="1-based 引用编号，等于提示词与正文角标里的 [n]（单次请求内全局唯一）"
    )
    type: str = Field(
        default=SourceType.KNOWLEDGE.value, description="来源类型，当前恒为 knowledge"
    )
    chunk_id: str | None = Field(default=None, description="切分块 ID（Qdrant payload 的 chunk_id）")
    document_id: str | None = Field(default=None, description="来源文档 ID（sys_knowledge_document）")
    document_name: str = Field(default="", description="来源文档名；文档已删除 / 查不到时为空串")
    knowledge_base_id: str | None = Field(default=None, description="来源知识库 ID")
    knowledge_base_name: str = Field(default="", description="来源知识库名；查不到时为空串")
    seq_no: int | None = Field(default=None, description="该切分块在文档内的序号（从 1 开始）")
    score: float | None = Field(default=None, description="向量检索相似度（已通过阈值过滤）")
    file_id: str | None = Field(
        default=None,
        description=(
            "源文件 ID，前端可拼 /file/preview/{fileId} 在线预览或 /file/{fileId}/download 下载"
        ),
    )
    content: str = Field(default="", description="命中片段正文（已截断，避免消息体积膨胀）")


class AiStepOut(ApiOutModel):
    """时间线中的一条：思考片段（thinking）或一次动作调用（retrieval / tool）。

    平铺超集：不同 `kind` 下有意义的字段不同，**前端必须按 `kind` 分支**：
    - `thinking`：只读 `start` / `end`（配合同消息的 `reasoning` 字段做 slice），其余为 null；
    - `retrieval` / `tool`：只读 `name` / `output` / `cost_ms` / `reasoning_offset`，
      知识库检索类还会带 `sources`；`start` / `end` 为 null。
    """

    step_id: str = Field(
        description=(
            "步骤唯一 ID。动作取 tool_call_id（预检索为服务端生成值）；"
            "thinking 为基于位置的**确定性** ID（每次读取结果一致，不能是随机值）"
        )
    )
    kind: str = Field(
        default=StepKind.TOOL.value,
        description="thinking（思考片段）/ retrieval（后端预检索）/ tool（模型发起的工具调用）",
    )
    status: str = Field(default="done", description="状态：固定 done（历史数据不存在 running）")

    # ---- 动作（retrieval / tool）专用 ----
    name: str = Field(default="", description="工具名；thinking 条目为空串")
    capability: CapabilityCode | None = Field(
        default=None,
        description="工具能力（来自 Registry）；thinking 条目为 null",
    )
    output: str | None = Field(default=None, description="结果摘要（超长已截断）")
    cost_ms: int | None = Field(default=None, description="该步耗时（毫秒）")
    reasoning_offset: int | None = Field(
        default=None,
        description="该动作被触发时已产出的推理字符数；thinking 条目为 null（老数据缺失按 0 处理）",
    )
    sources: list[AiSourceOut] | None = Field(
        default=None,
        description=(
            "检索来源列表（每 chunk 一条）。仅知识库检索类动作有值；"
            "无命中、非检索类工具或第二期及更早的历史数据为 null"
        ),
    )
    result: dict | None = Field(
        default=None,
        description=(
            "工具的结构化结果（旁路，不进模型上下文）：`kind` 区分类型，当前仅 `table`。"
            "键名在落库、SSE 事件与历史读回三处完全一致（camelCase，原样透传）；"
            "非结构化工具与老数据为 null。"
        ),
    )

    # ---- thinking 专用 ----
    start: int | None = Field(default=None, description="思考片段在 reasoning 中的起始下标")
    end: int | None = Field(default=None, description="思考片段在 reasoning 中的结束下标（不含）")


# ---- 纯函数：时间线合并（思考切分只由动作锚点驱动）----


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """去掉 [start, end) 首尾空白，返回新区间。"""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_at(segments: list[tuple[int, int]], cuts: set[int]) -> list[tuple[int, int]]:
    """在给定位置切开片段（保证动作能插在思考中间）。"""
    out: list[tuple[int, int]] = []
    for start, end in segments:
        prev = start
        for point in sorted(p for p in cuts if start < p < end):
            out.append((prev, point))
            prev = point
        out.append((prev, end))
    return out


def build_timeline(steps: list[dict] | None, reasoning: str | None) -> list[dict]:
    """把「动作步骤」与「思考片段」合并成一条按位置排序的时间线（纯函数）。

    - `steps`：落库形态的动作列表（retrieval / tool），各带 `reasoning_offset`；缺失按 0 处理；
    - `reasoning`：思考全文；**切分只由动作锚点驱动** —— 只在有动作落点的位置分开，
      没有动作落在思考中间就保持一整块（不再按空行 / 编号行做启发式切分）；
    - **同一位置时动作在前**：offset=P 表示 `reasoning[0:P]` 在动作之前、`reasoning[P:]` 在其后。

    锚点只认**落在思考内部**的位置（`0 < offset < len(text)`）：预检索的 offset 恒为 0，
    它劈不开任何片段，因此「只是自动检索过」不会把思考切碎。

    返回的 dict 键为 snake_case（出参由 Pydantic 转驼峰），只含 `AiStepOut` 的字段。
    """
    text = reasoning or ""

    actions: list[tuple[int, dict]] = []
    for step in steps or []:
        if not step:
            continue
        offset = int(step.get("reasoning_offset") or 0)
        offset = max(0, min(offset, len(text)))
        payload = {
            "step_id": step.get("step_id") or "step",
            "kind": step.get("kind") or StepKind.TOOL.value,
            "status": step.get("status") or "done",
            "name": step.get("name") or "",
            "capability": step.get("capability"),
            "output": step.get("output"),
            "cost_ms": step.get("cost_ms"),
            "reasoning_offset": offset,
            # 来源是落库快照，原样透传（第二期及更早的数据没有该键 → None）
            "sources": step.get("sources"),
            # 结构化结果同样是落库快照，原样透传（无 result 的工具 / 老数据 → None）
            "result": step.get("result"),
        }
        actions.append((offset, payload))

    # 只在思考**内部**下刀；没有内部锚点 → 整块（空思考则无片段）
    cuts = {pos for pos, _ in actions if 0 < pos < len(text)}
    segments: list[tuple[int, int]] = []
    for start, end in _split_at([(0, len(text))], cuts):
        start, end = _trim(text, start, end)
        if end > start:
            segments.append((start, end))

    # (位置, 次序, 载荷)：次序 0=动作、1=思考片段，同位置时动作排前面
    events: list[tuple[int, int, dict]] = [(pos, 0, payload) for pos, payload in actions]
    events += [
        (
            start,
            1,
            {
                "step_id": f"reasoning-{start}",
                "kind": StepKind.THINKING.value,
                "status": "done",
                "start": start,
                "end": end,
            },
        )
        for start, end in segments
    ]
    events.sort(key=lambda item: (item[0], item[1]))
    return [payload for _pos, _order, payload in events]
