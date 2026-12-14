"""应用全局配置。

所有配置项均支持通过环境变量或 `.env` 文件覆盖（pydantic-settings v2）。
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置模型。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- 应用 ----
    app_name: str = "Business Backend"
    app_env: Literal["development", "testing", "production"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_api_prefix: str = "/api/v1"
    # 注意：该字段仅用于 docker-compose 的容器系统时区（TZ），Python 代码不读取它。
    # 应用内时间基准统一为 UTC（存储/输出均 UTC），前端负责转换为本地时区展示。
    app_timezone: str = "Asia/Shanghai"

    # 初始超管账号密码（仅 seed 初始化首次创建时使用，生产务必通过 .env 覆盖为强密码）
    app_admin_password: str = "Admin@123456"

    # ---- 数据库 (MySQL 8) ----
    # 注意：以下仅为本地开发占位默认值，不含任何真实凭据。
    # 真实连接信息请通过 .env 注入（.env 已被 .gitignore 忽略，不会提交到 Git）。
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "business_backend"
    db_echo: bool = False
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_recycle: int = 3600

    # ---- Redis ----
    redis_host: str = "127.0.0.1"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None
    # Redis 命令/连接超时（秒）：远程 Redis 不稳定时快速失败，避免请求无限挂起
    # 云 NAT/防火墙会静默丢弃空闲连接，超时需给网络抖动留余量，故设为 5s
    redis_socket_timeout: float = 5.0
    redis_socket_connect_timeout: float = 5.0

    # ---- JWT / 安全 ----
    # 生产环境务必在 .env 中设置强随机密钥，切勿使用默认值
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7

    # ---- 登录密码 RSA 加密 ----
    # 密钥对通过 `openssl genrsa` 生成，位于项目根 keys/ 目录（已 gitignore，勿提交）
    # 前端使用公钥加密密码，后端使用私钥解密后走 bcrypt 校验
    rsa_private_key_path: str = "keys/private.pem"
    rsa_public_key_path: str = "keys/public.pem"

    # ---- CORS ----
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])

    # ---- 文件存储 ----
    # 本地存储根目录（相对项目根；生产可改为对象存储，见 app/modules/file/storage.py 抽象）
    file_storage_dir: str = "storage"
    # 单文件大小上限（字节），默认 10MB
    file_max_size: int = 10 * 1024 * 1024
    # 允许上传的扩展名白名单（不含点）
    file_allowed_extensions: list[str] = Field(
        default_factory=lambda: [
            "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
            "txt", "md", "csv",
            "png", "jpg", "jpeg", "gif", "webp", "svg",
            "mp3", "mp4", "zip",
        ]
    )
    # 可选：对外公开访问的基础 URL（如 CDN / 网关前缀），为空则返回相对下载路径
    file_public_base_url: str = ""

    # ---- AI 能力（内嵌模块 app/modules/ai/）----
    # 注意：真实模型 API Key 由模型供应商（sys_model_provider.api_key）配置，
    # 此处仅放非敏感占位默认值；生产环境通过 .env 覆盖。
    # 默认模型标识（Agent 未绑定模型实例时的兜底；为空则要求 Agent 必须绑定）
    ai_default_model: str = ""
    # 单次 LLM 调用超时（秒）
    ai_request_timeout: float = 60.0
    # 失败重试次数
    ai_max_retries: int = 2
    # 对话最大历史轮数（保留最近 N 轮，用于上下文组装）
    ai_max_history_rounds: int = 10
    # 流式对话是否向模型请求 token 用量（OpenAI 兼容网关需支持 stream_options.include_usage；
    # 若网关不支持会返回 400，可在 .env 设 AI_STREAM_USAGE=false 关闭）
    ai_stream_usage: bool = True

    # ---- AI 对话上下文预算（阶段 1：防溢出）----
    # 只控制 history/RAG 的 token 预算；工具安全限制与输出上限独立生效
    ai_context_budget_enabled: bool = True
    # 模型上下文窗口来源：auto=可信时使用模型字段，model=强制使用，default=忽略模型字段
    ai_context_model_window_source: Literal["auto", "model", "default"] = "auto"
    # auto 模式下低于该值的模型窗口视为不可靠，回退默认窗口
    ai_context_min_model_window: int = Field(default=4096, gt=0)
    # 模型未配置可靠窗口时的兜底值
    ai_context_default_window: int = Field(default=32768, gt=0)
    # 系统最大输出 Token（夹紧 AgentConfig.max_tokens）
    ai_context_max_output_tokens: int = Field(default=8192, gt=0)
    # 估算误差、消息格式与协议开销的安全余量
    ai_context_reserve_tokens: int = Field(default=1024, gt=0)
    # 启用工具时为 Tool Schema 预留的预算（最终以实际工具定义估算为准）
    ai_context_tool_schema_tokens: int = Field(default=1500, gt=0)
    # 单次工具结果正文的硬上限（字符）
    ai_context_max_tool_output_chars: int = Field(default=3000, gt=0)
    # 单轮工具结果累计 Token 上限
    ai_context_tool_result_max_tokens: int = Field(default=12000, gt=0)
    # 单轮所有工具调用总次数上限
    ai_context_max_tool_calls: int = Field(default=8, gt=0)
    # 预检索 RAG 资料 Token 上限
    ai_context_rag_max_tokens: int = Field(default=4000, gt=0)
    # 单条历史消息字符上限
    ai_context_max_message_chars: int = Field(default=2000, gt=0)
    # 会话摘要注入上下文：摘要块（标记 + 正文）Token 上限；超限丢弃摘要并回退完整历史
    ai_context_summary_max_tokens: int = Field(default=2560, gt=0)

    # ---- AI 对话审计（ai_chat_audit）----
    # 总开关：关闭后不创建/更新审计记录，聊天行为完全不变
    ai_audit_enabled: bool = True
    # 正文采集模式：off=仅元数据；summary=脱敏+截断后的关键节点；full=放宽截断上限
    ai_audit_content_mode: Literal["off", "summary", "full"] = "summary"
    # 是否把模型原始 reasoning 写入审计（仅 content_mode=full 时生效；默认关闭）
    ai_audit_store_reasoning: bool = False
    # 审计保留天数（从 started_at 计算）
    ai_audit_retention_days: int = Field(default=90, gt=0)
    # running 记录超过该分钟数视为遗留（进程崩溃/强杀），由巡检标记 abandoned
    ai_audit_stale_minutes: int = Field(default=30, gt=0)
    # 开始记录超时 / 结束收尾总预算（毫秒）；结束预算均分给回复落库、用量和审计
    ai_audit_start_timeout_ms: int = Field(default=500, gt=0)
    ai_audit_finish_timeout_ms: int = Field(default=2000, gt=0)
    # 正文与快照上限（summary 模式；full 模式按 4 倍放宽）
    ai_audit_max_text_chars: int = Field(default=8000, gt=0)
    ai_audit_max_snippet_chars: int = Field(default=500, gt=0)
    ai_audit_max_tool_chars: int = Field(default=2000, gt=0)
    ai_audit_max_snapshot_bytes: int = Field(default=262144, gt=0)
    # 清理任务：每批行数与单次最多批次数（避免长事务/长时间锁表）
    ai_audit_cleanup_batch: int = Field(default=500, gt=0)
    ai_audit_cleanup_max_batches: int = Field(default=20, gt=0)

    # ---- AI 会话摘要（ai_conversation_summary；阶段 5.2：摘要生成）----
    # 摘要输出上限；推理模型的 reasoning token 与正文共用该预算
    ai_summary_max_output_tokens: int = Field(default=2048, gt=0)
    # 窗口安全余量（估算误差与协议开销）
    ai_summary_reserve_tokens: int = Field(default=1024, gt=0)
    # 摘要输入硬上限；与模型窗口取较小值
    ai_summary_max_input_tokens: int = Field(default=16000, gt=0)
    # 单批最大完整 Turn 数
    ai_summary_batch_max_turns: int = Field(default=20, gt=0)
    # 单次 Worker 最多处理批次数；与 ai_request_timeout 相乘应小于 job_timeout=300
    ai_summary_max_batches_per_run: int = Field(default=4, gt=0)
    # 结构化 result 旁路的独立上限（仅 output 为空时使用；超限直接失败，不截断）
    ai_summary_result_max_tokens: int = Field(default=1024, gt=0)
    ai_summary_result_max_chars: int = Field(default=4096, gt=0)

    # ---- AI 会话摘要触发 / Worker（阶段 5.3）----
    # 总开关；默认关闭，验证后再开启
    ai_summary_enabled: bool = False
    # 未摘要完整 Turn 达到该值或 Token 达到阈值即触发（OR）
    ai_summary_trigger_tokens: int = Field(default=6000, gt=0)
    ai_summary_trigger_turns: int = Field(default=6, gt=0)
    # 始终保留最近 N 轮不摘要（0 表示全部可摘要）
    ai_summary_keep_recent_turns: int = Field(default=2, ge=0)
    # Worker 租约时长（秒）；需高于 job_timeout=300，但不等于任务完成保证
    ai_summary_lease_seconds: int = Field(default=330, gt=0)
    # 聊天落库后触发的最长等待（毫秒）
    ai_summary_trigger_timeout_ms: int = Field(default=1000, gt=0)
    # ARQ 最大尝试次数（1 = 不重试）
    ai_summary_max_tries: int = Field(default=2, gt=0)
    # 摘要审计/用量旁路写入超时（毫秒）；失败只记日志
    ai_summary_audit_timeout_ms: int = Field(default=1000, gt=0)

    # ---- 联网搜索（web_search 工具）----
    # 搜索服务 API Key（Tavily / 阿里云百炼 / 博查等，.env 注入，勿硬编码）
    web_search_api_key: str = ""
    # 单次搜索返回结果条数
    web_search_max_results: int = 5

    # ---- 向量检索（Qdrant，RAG）----
    # Qdrant 服务地址（本机 docker 为 127.0.0.1:6333；远程/容器内按部署调整）
    qdrant_host: str = "127.0.0.1"
    qdrant_port: int = 6333
    # 是否使用 HTTPS（远程 Qdrant Cloud 需 true）
    qdrant_https: bool = False
    # API Key（Qdrant Cloud / 自建鉴权时使用，本地可留空）
    qdrant_api_key: str | None = None
    # 单一 collection 名（所有知识库向量共存，payload 按 knowledge_base_id 过滤）
    qdrant_collection: str = "knowledge_chunks"

    # ---- 文档切分（RAG 索引）----
    # 切分块大小（字符）与重叠
    chunk_size: int = 800
    chunk_overlap: int = 120
    # embedding 批量向化的单批条数（OpenAI 兼容接口对单次 input 数组有上限，
    # 大文档一次性提交会 400/413，故顺序分批）
    embedding_batch_size: int = 16
    # 文档处于 parsing 状态超过该分钟数视为僵尸（worker 崩溃/被杀），
    # 允许通过重试接口重新入队，否则文档会永久卡死无法恢复
    index_stale_minutes: int = 15

    # ---- RAG 检索 ----
    # 每次检索返回的 top-k 块数
    rag_top_k: int = 4
    # 相似度阈值（低于该分数的结果丢弃；0~1，越大越严格）
    # 注意：文本 embedding 的余弦相似度普遍偏低（相关片段通常 0.25~0.6，无关 0.1~0.25），
    # 设 0.7 会导致几乎永远 0 命中（表现为"没检索/检索不到"），故默认取 0.3，可按模型实测调整。
    rag_score_threshold: float = 0.3
    # ---- Hybrid 检索（向量 + 关键词 + RRF 融合）----
    # 是否启用 Hybrid（置 false 即回退纯向量检索，便于对比排查与故障降级）
    rag_hybrid_enabled: bool = True
    # 关键词路召回条数
    rag_keyword_top_k: int = 8
    # 单次查询抽取的关键词上限（优先级：标识符 > 拉丁词 > 数字 > CJK 二元滑窗）
    rag_keyword_max_terms: int = 8
    # 向量路过取条数：先过取再融合，避免阈值过滤后候选过少
    rag_vector_fetch_k: int = 12
    # RRF 常数 k（原论文取 60；越小越偏向各路的高排名结果）
    rag_rrf_k: int = 60
    # RRF 各路权重（向量路 / 关键词路）
    rag_vector_weight: float = 1.0
    rag_keyword_weight: float = 1.0
    # 融合输出的候选池条数（仅在启用 Reranker 时生效）：
    # 召回阶段应该“宁多勿漏”，把候选池放大交给 Reranker 精排，再截断到 rag_top_k。
    # 未启用 Reranker 时融合直接输出 rag_top_k，不产生额外开销。
    rag_candidate_k: int = 30

    # ---- RAG 重排序（Reranker：Hybrid 负责召回，Reranker 负责精排）----
    # 总开关。默认关闭：Reranker 是新增的外部依赖，先关着保证行为与改造前一致；
    # 验证通过后再置 true。关闭时走 NoopReranker，不产生任何外部调用。
    rag_rerank_enabled: bool = False
    # rerank 模型实例的解析方式（复用 sys_model_provider / sys_model_instance，无需迁移）：
    # 先按 rerank_provider_code 找供应商（承载专用 base_url 与 api_key），
    # 再按 rerank_model_code 找其下的模型实例。任一为空则视为未配置 → 降级为 Noop。
    # ⚠️ rerank 的 base_url 与 embedding 不同（如百炼为 compatible-api/v1），需单独建供应商。
    rerank_provider_code: str = ""
    rerank_model_code: str = ""
    # 相关性分数阈值：低于该分数的候选丢弃。默认 0 表示不过滤
    # （不同 rerank 模型的分数分布差异大，先上线观察日志里的实际分布再调）。
    rag_rerank_score_threshold: float = 0.0
    # 单次 rerank 请求超时（秒）。Reranker 串行阻塞首 token，超时必须快速降级。
    rag_rerank_timeout: float = 5.0
    # 可选英文指令（instruct），用于引导排序策略；为空则用模型默认的「问答检索」策略。
    rag_rerank_instruct: str = ""

    # ---- RAG 查询改写（Query Rewrite：多轮指代 / 省略问题的检索前补全）----
    # 总开关。默认关闭：改写会多一次 LLM 往返（串行阻塞首 token），
    # 关闭时零外部调用，行为与改造前完全一致。
    rag_query_rewrite_enabled: bool = False
    # 参与改写的历史轮数：1 个完整 round = 用户 1 条 + 助手 1 条（取最近 N 轮）
    rag_query_rewrite_history_rounds: int = 2
    # 改写请求超时（秒）。改写串行阻塞首 token，超时必须快速降级（已禁用 SDK 重试）。
    # 实测耗时分布 1230~4386ms（波动大，推理模型 reasoning 长度不定）：设 4s 会偶发误杀，
    # 表现为「同一个问题时好时坏」；改写只影响检索质量，多等两秒优于随机失效。
    rag_query_rewrite_timeout: float = 6.0
    # 改写输出的 token 上限。
    # ⚠️ 推理模型（如 deepseek-v4-flash）的 reasoning token 与正文**共用**该预算：
    # 实测设 128 时 reasoning 会吃光预算，正文为空 + finish_reason=length，
    # 表现为「每次都被判定为非法输出 → 恒降级回原问题」。使用推理模型时请在
    # .env 调到 1024 左右（实测 1024 下改写全部正常返回）。
    rag_query_rewrite_max_tokens: int = 1024
    # 改写结果字符上限：超出视为异常输出 → 回退原问题
    rag_query_rewrite_max_chars: int = 200

    # ---- RAG Grounding（证据接地：严格提示词 + 引用审计 + 证据不足拒答）----
    # 总开关：开启后注入 GROUNDING_RULES（禁止用预训练知识扩展事实、强制标注 [n] 引用），
    # 并对回答做引用合法性审计（**只上报与记日志，不改写正文**）。
    # 关闭时不注入规则、不产出 grounding 出参，行为与改造前一致。
    rag_grounding_enabled: bool = True
    # 证据不足时由**后端直接拒答**：返回固定文案，不调用 Chat LLM，也不调用 Rewrite LLM。
    # 关闭时退化为「强约束提示词 + 无证据说明」，由模型自行拒答（概率性，无硬保证）。
    rag_abstain_enabled: bool = True
    # 相关性阈值：**只对最高 rerank 分数生效**（命中为空时无条件拒答，不看阈值）。
    # 依据：实测 qwen3-rerank 对相关片段的打分区间约 0.48~0.89，故取低于下沿的 0.35 作为初始校准值，
    # 上线后按日志里的真实分数分布调整（正常问答被误拒 → 调低；无关问题仍作答 → 调高）。
    # ⚠️ 向量余弦（实测相关片段仅 0.25~0.6）不可用作阈值，故**不参与**判定：
    #    未启用 Reranker（所有命中都没有 rerank_score）时一律 fail-open，不拒答。
    rag_abstain_min_score: float = 0.35
    # 拒答文案（面向用户，前端直接展示）；措辞与提示词里的拒答要求保持一致
    rag_abstain_message: str = "根据当前知识库，我无法确认这个问题。"

    # ---- 业务数据分析（business_data_query 工具；阶段 1 只覆盖平台自有运营数据）----
    # 总开关（kill-switch）。关闭时工具**仍然存在**，但被调用时直接返回「未启用」文案：
    # 不静默消失（静默会让模型以为可以查，转而编造数字），也不影响其它工具与对话主流程。
    analytics_enabled: bool = True
    # 单次数据查询超时（秒）：超时抛 TimeoutError，由工具异常中间件转成可读文案
    analytics_timeout_s: float = 10.0
    # 单次返回的分组数上限（模型请求的 limit 会被夹紧到该值，不报错）；
    # 结构化结果另受 64 KiB 字节预算约束（超出时继续少返回几行，并标记 truncated）
    analytics_max_rows: int = 100
    # 查询时间跨度上限（天）：与 usage 的 MAX_RANGE_DAYS 口径一致，防止全表扫描
    analytics_max_range_days: int = 366
    # 单轮对话内 business_data_query 的调用次数上限（防模型反复查数据烧 token）
    analytics_max_tool_calls: int = 3

    # ---- 用量统计 ----
    # 业务时区：用于把 UTC 时间切成"自然日"（usage_date）后按天聚合；
    # 仅用量统计模块读取，与 app_timezone（仅供容器 TZ）相互独立。
    usage_timezone: str = "Asia/Shanghai"

    # ---- 日志 ----
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _reject_default_secrets_in_production(self) -> "Settings":
        """生产环境禁止使用仓库里公开的默认凭据。"""
        if self.app_env == "production":
            if not self.jwt_secret_key or self.jwt_secret_key == "change-me-in-production":
                raise ValueError("生产环境必须设置 JWT_SECRET_KEY")
            if not self.app_admin_password or self.app_admin_password == "Admin@123456":
                raise ValueError("生产环境必须设置 APP_ADMIN_PASSWORD")
        return self

    @property
    def database_url(self) -> str:
        """构造 MySQL 异步连接串（aiomysql 驱动）。"""
        password = self.db_password or ""
        return (
            f"mysql+aiomysql://{self.db_user}:{password}@{self.db_host}:{self.db_port}"
            f"/{self.db_name}?charset=utf8mb4"
        )

    @property
    def redis_url(self) -> str:
        """构造 Redis 连接串。"""
        auth = f":{self.redis_password}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache
def get_settings() -> Settings:
    """获取全局配置单例（进程内缓存，避免重复解析 .env）。"""
    return Settings()
