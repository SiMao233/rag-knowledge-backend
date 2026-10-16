"""AI 工具元数据 API：工具选择器数据源（只读，无业务数据）。

鉴权：**仅需登录**（本模块只暴露工具静态元数据，不涉及业务数据、不触发工具执行），
不挂权限码，与“工具清单是前端渲染选择器的公共基础数据”这一用途相匹配。

数据源：`ai/tooling/registry.py` 的 `TOOL_REGISTRY`（元数据唯一来源），不查数据库；
因此本模块**没有 service / repository 层** —— 映射逻辑是一行纯函数式转换，
加一层空壳 service 只会增加维护成本。
"""

from fastapi import APIRouter, Depends

from app.common.response import ApiResponse, success
from app.middleware.authentication import get_current_user
from app.modules.ai.tooling.registry import TOOL_REGISTRY
from app.modules.ai.tooling.schema import AiToolOption

router = APIRouter(prefix="/tools", tags=["AI能力"], dependencies=[Depends(get_current_user)])


@router.get(
    "/options",
    response_model=ApiResponse[list[AiToolOption]],
    summary="工具下拉选项",
)
async def list_tool_options() -> ApiResponse[list[AiToolOption]]:
    """列出所有已注册工具（含尚未实现的占位工具，用 `available=false` 标注）。

    2026-10-14 备注：当前有 3 个内置工具（`knowledge_retrieval` / `web_search` /
    `business_data_query`），其中 `web_search` 是占位实现。工具本身是**代码注册表**而非数据库实体，
    因为工具名必须是 Python 函数名、入参 Schema 由 docstring + type hint 生成。
    """
    return success(
        data=[
            AiToolOption(
                name=spec.name,
                capability=spec.capability,
                description=spec.description,
                available=spec.available,
            )
            for spec in TOOL_REGISTRY.values()
        ]
    )
