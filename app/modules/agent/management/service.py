"""Agent Service 层：业务规则、权限判断、流程编排。"""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.common.enums import AgentStatus, AgentVersionStatus
from app.common.pagination import PageParams, PageResult
from app.core.exceptions import BizError, NotFoundError, ValidateError
from app.modules.agent.management.model import Agent, AgentVersion
from app.modules.agent.management.repository import AgentRepository, AgentVersionRepository
from app.modules.agent.management.schema import (
    AgentConfig,
    AgentCreate,
    AgentOut,
    AgentPublish,
    AgentQuery,
    AgentRunOut,
    AgentRunRequest,
    AgentUpdate,
    AgentVersionOut,
    AgentVersionSwitch,
)

# 状态转换白名单（通过 update.status 字段切换；发布走 publish 单独处理）
_STATUS_TRANSITIONS: dict[str, set[str]] = {
    AgentStatus.DRAFT.value: {AgentStatus.RUNNING.value},
    AgentStatus.RUNNING.value: {AgentStatus.PAUSED.value},  # 运行中只能暂停，不能直接停止
    AgentStatus.PAUSED.value: {AgentStatus.RUNNING.value, AgentStatus.STOPPED.value},
    AgentStatus.PENDING.value: {AgentStatus.STOPPED.value},
    AgentStatus.STOPPED.value: set(),  # 终态
}

# 可批量更新的简单字段（config/status 单独处理）
_SIMPLE_FIELDS = ("name", "description", "icon_id", "model_id", "organization_id")


def _validate_tool_names(config: AgentConfig | None) -> None:
    """写侧校验：配置里的工具名必须都已注册。

    - 拒绝未知工具名：否则运行时会被静默忽略（工具不生效且无任何提示），排查成本高；
    - **只在写路径调用**：历史配置可能含已下线 / 拼错的工具名，读侧必须保持可读；
    - 运行时行为不变：`build_tools` 对未知工具名仍静默跳过（作为兵底）；
    - 延迟导入 `ai.tooling.registry`：避免 agent ↔ ai 的顶层循环依赖
      （与本文件其它 ai 调用保持同一模式）。
    """
    if config is None:
        return
    tool_names = [name for name in (config.tools or []) if name]
    if not tool_names:
        return

    from app.modules.ai.tooling.registry import TOOL_REGISTRY

    unknown = sorted({name for name in tool_names if name not in TOOL_REGISTRY})
    if unknown:
        raise ValidateError(f"存在未注册的工具名：{', '.join(unknown)}")


class AgentService:
    """Agent 管理服务（配置 + 版本 + 触发运行）。"""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.repo = AgentRepository(db)
        self.version_repo = AgentVersionRepository(db)

    # 分页查询 Agent 列表
    async def list_page(self, query: AgentQuery) -> PageResult[AgentOut]:
        page_params = PageParams(page=query.page, pageSize=query.pageSize)
        page = await self.repo.list_page(
            page_params,
            keyword=query.keyword,
            status=query.status,
            organization_id=query.organization_id,
        )
        return PageResult(
            list=[AgentOut.model_validate(item) for item in page.list],
            total=page.total,
            page=page.page,
            pageSize=page.pageSize,
        )

    # 查询单个 Agent 详情
    async def get(self, agent_id: UUID) -> AgentOut:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        return AgentOut.model_validate(agent)

    # 创建 Agent（草稿，current_version 为空串=未发布）
    async def create(self, req: AgentCreate, creator_id: UUID | None) -> AgentOut:
        if await self.repo.get_by_code(req.code):
            raise BizError("Agent 编码已存在")
        # 写侧校验工具名（读侧不校验，保证历史配置可读）
        _validate_tool_names(req.config)
        agent = Agent(
            name=req.name,
            code=req.code,
            description=req.description,
            icon_id=req.icon_id,
            model_id=req.model_id,
            organization_id=req.organization_id,
            # mode="json"：把 knowledge_ids 等 UUID 对象转成字符串，否则 JSON 列序列化报错
            config=req.config.model_dump(mode="json"),
            status=AgentStatus.DRAFT.value,
            current_version="",
            creator_id=creator_id,
        )
        return AgentOut.model_validate(await self.repo.create(agent))

    # 更新 Agent（改配置后进入待发布；draft 尚未发布过，保持 draft；stopped 为终态不可修改）
    # 返回 (更新后的 Agent, 变更前状态)：供 API 层记录状态流转日志
    async def update(self, agent_id: UUID, req: AgentUpdate) -> tuple[AgentOut, str]:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        # 停止是终态：不可修改配置、不可切换状态
        if agent.status == AgentStatus.STOPPED.value:
            raise BizError("Agent 已停止，不可修改")
        old_status = agent.status

        # model_id 是运行时行为的核心绑定字段：即便没有配置修改，也必须按版本流修正状态。
        # draft 可直接编辑；其它状态一旦变更 model_id，就必须进入 pending，避免绕过发布。
        model_id_changed = (
            "model_id" in req.model_fields_set and req.model_id != agent.model_id
        )

        # 简单字段批量赋值（config/status 单独处理）
        for field in _SIMPLE_FIELDS:
            value = getattr(req, field)
            if value is not None:
                setattr(agent, field, value)

        if req.config is not None:
            # 写侧校验工具名（读侧不校验，保证历史配置可读）
            _validate_tool_names(req.config)
            # mode="json"：把 knowledge_ids 等 UUID 对象转成字符串，否则 JSON 列序列化报错
            agent.config = req.config.model_dump(mode="json")
            # 修改配置后进入待发布（draft 尚未发布过，保持 draft）
            # shortcut: pending 统一按「线上跑 current_version」处理；paused 改配置也会恢复旧版本，
            # 需要区分「暂停中改配置」时再加独立 dirty/pending 字段（迁移）。
            if agent.status != AgentStatus.DRAFT.value:
                agent.status = AgentStatus.PENDING.value

        # model_id 改动也必须遵循版本发布流程：running/paused/... -> pending
        if model_id_changed and agent.status not in (AgentStatus.DRAFT.value, AgentStatus.PENDING.value):
            agent.status = AgentStatus.PENDING.value

        if req.status is not None:
            # 状态转换白名单校验（如：运行中不能直接停止，需先暂停）
            allowed = _STATUS_TRANSITIONS.get(agent.status, set())
            if req.status.value not in allowed:
                raise BizError(f"不允许从 {agent.status} 切换到 {req.status.value}")
            agent.status = req.status.value
        return AgentOut.model_validate(await self.repo.update(agent)), old_status

    # 删除 Agent（仅草稿 / 停止状态可删除；pending 仍在服务旧版本，按线上处理）
    # 返回被删除对象，供 API 层写入操作日志摘要
    async def delete(self, agent_id: UUID) -> Agent:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        if agent.status not in (
            AgentStatus.DRAFT.value,
            AgentStatus.STOPPED.value,
        ):
            raise BizError("仅草稿或停止状态的 Agent 可删除")
        await self.repo.delete(agent)
        return agent

    # 发布：draft/pending → running，用用户指定的版本号生成快照
    async def publish(self, agent_id: UUID, req: AgentPublish) -> AgentVersionOut:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        if agent.status not in (AgentStatus.DRAFT.value, AgentStatus.PENDING.value):
            raise BizError("仅草稿或待发布状态的 Agent 可发布")
        # 版本号唯一性校验（同 Agent 下）
        if await self.version_repo.get_by_version(agent_id, req.version):
            raise BizError(f"版本号 {req.version} 已存在")
        version = AgentVersion(
            agent_id=agent_id,
            version=req.version,
            config=dict(agent.config),
            changelog=req.changelog,
            status=AgentVersionStatus.PUBLISHED.value,
        )
        created = await self.version_repo.create(version)
        agent.current_version = req.version
        agent.status = AgentStatus.RUNNING.value
        await self.repo.update(agent)
        return AgentVersionOut.model_validate(created)

    # 版本列表
    async def list_versions(self, agent_id: UUID) -> list[AgentVersionOut]:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        versions = await self.version_repo.list_by_agent(agent_id)
        return [AgentVersionOut.model_validate(v) for v in versions]

    # 切换版本（回滚）：current_version 立即指向目标版本（pending 仍服务该版本）
    # 返回 (更新后的 Agent, 回滚前版本号)：供 API 层记录版本回滚日志
    async def switch_version(
        self, agent_id: UUID, req: AgentVersionSwitch
    ) -> tuple[AgentOut, str]:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        # 停止是终态：不可回滚
        if agent.status == AgentStatus.STOPPED.value:
            raise BizError("Agent 已停止，不可回滚")
        if not agent.current_version:
            raise BizError("Agent 尚未发布，无法切换版本")
        target = await self.version_repo.get_by_version(agent_id, req.version)
        if not target:
            raise BizError(f"目标版本 {req.version} 不存在")
        if req.version == agent.current_version:
            raise BizError("目标版本已是当前版本")
        old_version = agent.current_version
        # 回滚：恢复配置到目标版本快照；pending 仍服务 current_version
        agent.config = dict(target.config)
        agent.current_version = req.version
        agent.status = AgentStatus.PENDING.value
        return AgentOut.model_validate(await self.repo.update(agent)), old_version

    # 触发运行：同步调用 AI 对话，返回模型回复（测试运行，不落库会话）
    async def run(self, agent_id: UUID, req: AgentRunRequest, user_id: UUID | None) -> AgentRunOut:
        agent = await self.repo.get_by_id(agent_id)
        if not agent:
            raise NotFoundError("Agent 不存在")
        if agent.status in (
            AgentStatus.PAUSED.value,
            AgentStatus.STOPPED.value,
        ):
            raise BizError("Agent 已暂停/停止，无法运行")
        if not agent.current_version:
            raise BizError("Agent 尚未发布，无法运行")
        # 延迟导入：避免 agent.management 与 ai 模块循环依赖
        from app.modules.ai.chat.service import AiChatService

        # 不传 user_id：测试运行不落库会话，避免产生孤儿会话
        out = await AiChatService(self.db).chat(agent_id, req.input, None)
        return AgentRunOut(run_id="", status="success", reply=out.reply, model=out.model)
