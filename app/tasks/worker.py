"""ARQ 后台任务 Worker 入口。

启动方式（项目根目录执行）：:

    uv run arq app.tasks.worker.WorkerSettings

任务队列基于项目已有的 Redis（配置见 app/core/config.py 的 redis_*）。
当前注册的任务：
- `process_document`：后台处理知识库文档（解析 → 切分 → embedding → 写 Qdrant → 双写 MySQL）。
"""

from arq import create_pool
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


class WorkerSettings:
    """ARQ Worker 配置。"""

    functions = [process_document]
    redis_settings = _redis_settings()
    # 并发任务数
    max_jobs = 10
    # 任务超时（秒）
    job_timeout = 300
    # 定时任务（预留，后续文档切分/索引等）
    cron_jobs: list = []
