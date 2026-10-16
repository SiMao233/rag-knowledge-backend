"""AI 工具注册表元数据：内置工具「是什么」的唯一来源。

与 `app/modules/ai/tools.py` 的分工（**不要打破**）：
- 本模块只放元数据（name / capability / description / available），**不依赖 langchain**；
- 工具实现（工厂闭包）统一放 `tools.py::TOOL_FACTORIES`，用**同名 key** 关联；
- 因此元数据只有一份定义，**导入顺序不影响注册结果**（历史实现曾在 tools.py 用
  `TOOL_REGISTRY.update()` 覆盖占位条目，导致只 import registry 的调用方拿到占位文案）；
- 一致性由 `tests/test_tool_registry.py` 守卫：`available=True` 的条目必须有对应工厂。

`available` 语义：**静态就绪度** —— 该工具当前是否已有可执行实现。
它不代表每次调用都一定成功（不探测外部服务健康状态）；占位 / 未实现工具为 False。
"""

from dataclasses import dataclass

from app.common.enums import CapabilityCode

KNOWLEDGE_RETRIEVAL_TOOL = "knowledge_retrieval"
WEB_SEARCH_TOOL = "web_search"
BUSINESS_DATA_QUERY_TOOL = "business_data_query"


@dataclass(frozen=True)
class ToolSpec:
    """工具元数据（只描述「是什么」，不含实现）。"""

    name: str
    capability: CapabilityCode
    description: str
    available: bool = True


TOOL_REGISTRY: dict[str, ToolSpec] = {
    KNOWLEDGE_RETRIEVAL_TOOL: ToolSpec(
        name=KNOWLEDGE_RETRIEVAL_TOOL,
        capability=CapabilityCode.KNOWLEDGE_RETRIEVAL,
        description="从知识库中检索与问题相关的资料片段。",
    ),
    WEB_SEARCH_TOOL: ToolSpec(
        name=WEB_SEARCH_TOOL,
        capability=CapabilityCode.WEB_SEARCH,
        description="联网搜索最新信息（尚未实现，当前为占位）。",
        available=False,
    ),
    BUSINESS_DATA_QUERY_TOOL: ToolSpec(
        name=BUSINESS_DATA_QUERY_TOOL,
        capability=CapabilityCode.BUSINESS_QUERY,
        description="按指标与维度查询平台运营数据（当前为 AI 用量：调用次数 / Token / 成本 / 失败次数）。",
    ),
}


def tool_capability(tool_name: str | None) -> CapabilityCode | None:
    """Resolve the tool capability label from the registry.

    Unknown tools are treated as having no registry capability and thus are ignored by
    grounding / capability checks rather than being assigned a fake capability.
    """
    if not tool_name:
        return None
    spec = TOOL_REGISTRY.get(tool_name)
    return spec.capability if spec else None
