"""ARQ 后台任务 Worker 入口。

启动方式（项目根目录执行）：:

    uv run arq app.tasks.worker.WorkerSettings

任务队列基于项目已有的 Redis（配置见 app/core/config.py 的 redis_*）。
当前注册的任务：
- `process_document`：后台处理知识库文档（解析 → 切分 → embedding → 写 Qdrant → 双写 MySQL）。
- `summarize_conversation`：会话增量摘要（增量消息 → LLM → 原子提交摘要与游标）。
- `recover_ai_summaries`（cron）：巡检遗留 RUNNING / 丢失入队的摘要记录并补入队。
"""

from zoneinfo import ZoneInfo

from arq import create_pool, cron, func
from arq.connections import RedisSettings

from app.core.config import get_settings


def _redis_settings() -> RedisSettings:
    """从应用配置构造 ARQ Redis 连接参数。"""
    settings = get_settings()
    return RedisSettings(
        host=settings.redis_host,
        port=settings.redis_port,
        database=settings.redis_db,
        password=settings.redis_password,
    )


async def enqueue_job(function: str, *args, job_id: str | None = None) -> None:
    """入队 ARQ 任务（每次新建连接，入队后关闭）。

    ⚠️ `job_id` 慎用：ARQ 的重复判定是「job_key 或 result_key 存在」，而 result_key
    的 TTL 是 WorkerSettings.keep_result（默认 1 小时）。因此传入固定 job_id 会让
    **任务结束后 1 小时内的同 ID 入队被静默丢弃**（返回 None，不报错），
    表现为「重试接口调了但任务没跑」。当前 process_document 一律不传 job_id，
    其并发保护由任务内的 CAS 抢占（DocumentRepository.mark_parsing）承担。
    """
    redis = await create_pool(_redis_settings())
    try:
        await redis.enqueue_job(function, *args, _job_id=job_id)
    finally:
        await redis.aclose()


async def process_document(ctx: dict, document_id: str) -> dict:
    """后台处理知识库文档（ARQ 任务）。

    由 `app/modules/knowledge/service.py` 入队调用；延迟导入避免循环依赖。
    """
    from app.modules.knowledge.service import process_document_task

    return await process_document_task(document_id)


async def summarize_conversation(ctx: dict, conversation_id: str) -> dict:
    """会话增量摘要（ARQ 任务）。延迟导入避免 worker 启动时的循环依赖。"""
    from app.modules.ai.summarization.service import run_summary_task

    return await run_summary_task(ctx, conversation_id)


async def reconcile_ai_chat_audit(ctx: dict) -> int:
    """巡检遗留 running 审计记录（进程崩溃/强杀兜底）。"""
    from app.modules.ai.audit.service import reconcile_stale

    return await reconcile_stale()


async def cleanup_ai_chat_audit(ctx: dict) -> int:
    """按保留期限分批清理审计记录。"""
    from app.modules.ai.audit.service import cleanup_expired

    return await cleanup_expired()


async def recover_ai_summaries(ctx: dict) -> int:
    """巡检遗留 RUNNING / 丢失入队的摘要记录并补入队。"""
    from app.modules.ai.summarization.service import recover_stale_summaries

    return await recover_stale_summaries()


class WorkerSettings:
    """ARQ Worker 配置。"""

    functions = [
        process_document,
        func(
            summarize_conversation,
            name="summarize_conversation",
            max_tries=get_settings().ai_summary_max_tries,
        ),
    ]
    redis_settings = _redis_settings()
    # 并发任务数
    max_jobs = 10
    # 任务超时（秒）
    job_timeout = 300
    # cron 按显式时区计算：hour=3 即北京时间 03:00（不依赖容器默认时区）
    timezone = ZoneInfo(get_settings().usage_timezone)
    cron_jobs = [
        # 每 10 分钟巡检一次遗留 running 记录
        cron(reconcile_ai_chat_audit, minute={0, 10, 20, 30, 40, 50}, timeout=60),
        # 每 5 分钟巡检一次遗留摘要（与审计的 0/10 分错开）
        cron(
            recover_ai_summaries,
            minute={2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57},
            timeout=60,
        ),
        # 每日 03:00（Asia/Shanghai）清理过期审计
        cron(cleanup_ai_chat_audit, hour=3, minute=0, timeout=300),
    ]
