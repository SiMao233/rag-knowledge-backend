"""权限码与 seed 权限树必须同步，避免接口要求了界面上不存在的权限。"""

from app.core.seed import PERMISSION_TREE
from app.modules.agent.management.codes import PermissionCode as AgentPermissionCode
from app.modules.agent.model.codes import PermissionCode as ModelPermissionCode
from app.modules.ai.codes import PermissionCode as AiPermissionCode
from app.modules.knowledge.codes import PermissionCode as KnowledgePermissionCode
from app.modules.system.organization.codes import PermissionCode as OrganizationPermissionCode
from app.modules.system.permission.codes import PermissionCode as SystemPermissionCode
from app.modules.usage.codes import PermissionCode as UsagePermissionCode

CODE_CLASSES = (
    AgentPermissionCode,
    ModelPermissionCode,
    AiPermissionCode,
    KnowledgePermissionCode,
    OrganizationPermissionCode,
    SystemPermissionCode,
    UsagePermissionCode,
)


def _tree_codes(nodes: list[dict]) -> set[str]:
    codes: set[str] = set()
    for node in nodes:
        codes.add(node["code"])
        codes |= _tree_codes(node.get("children", []))
    return codes


def test_all_permission_codes_are_seeded() -> None:
    seeded = _tree_codes(PERMISSION_TREE)
    declared = {
        value
        for cls in CODE_CLASSES
        for name, value in vars(cls).items()
        if name.isupper() and isinstance(value, str)
    }
    assert declared <= seeded
