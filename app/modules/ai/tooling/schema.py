"""AI 工具元数据出参模型（工具选择器数据源）。

继承 `ApiOutModel`：代码内 snake_case，JSON 出参统一驼峰（本模型字段均为单词，
驼峰与下划线同形，无需额外别名处理）。
"""

from pydantic import Field

from app.common.enums import CapabilityCode
from app.common.schema import ApiOutModel


class AiToolOption(ApiOutModel):
    """工具下拉选项（Agent 工具选择器数据源）。"""

    name: str = Field(description="工具名（与 AgentConfig.tools 中的字符串一致）")
    capability: CapabilityCode = Field(description="工具所属能力（用于前端分组 / 展示）")
    description: str = Field(description="工具用途说明（展示用，非模型提示词）")
    available: bool = Field(
        description=(
            "静态就绪度：该工具当前是否已有可执行实现（占位 / 未实现为 false）；"
            "不代表每次调用都一定成功（不探测外部服务健康状态）"
        )
    )
