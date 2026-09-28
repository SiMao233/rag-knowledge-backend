"""RAG 检索失败归因 CLI：把「未召回」与「召回但排后」分开统计（**只读报告，不重新检索**）。

与 `scripts/rag_eval.py` 互补（不重复）：

    rag_eval.py      → 「这次改动是变好了还是变差了？」（需真实环境，约 20s）
    rag_diagnose.py  → 「**为什么**没命中，该动哪个旋钮？」（离线读 JSON，秒级，零外部依赖）

读的是 `rag_eval.py` 产出的报告 `evals/runs/*.json`（含逐题 top-10 命中明细），
因此**不需要** MySQL / Qdrant / embedding / 模型网关，可在任何机器上复算历史报告。

判定口径（与报告里的 `hit@K` 严格一致：都用「首个命中证据的排名」）：

    first_rank <= 线上 top_k        → 命中
    first_rank >  线上 top_k        → **召回但排后**（排序问题 → 开 Reranker / 放大候选池）
    first_rank 缺失，候选池非空     → 候选池内无目标证据（阈值 / 过取 / 真召回不足）
    first_rank 缺失，候选池为空     → **完全未召回**（链路排查）

⚠️ 归因用的是**报告里记录的当时配置**（`meta.config`），不是当前 `.env`：用今天的配置
去诊断昨天的报告会得出方向相反的结论。

用法（建议在项目根目录执行）：

    .venv/bin/python scripts/rag_diagnose.py                       # 诊断最新一次评测
    .venv/bin/python scripts/rag_diagnose.py --list                # 列出可用报告
    .venv/bin/python scripts/rag_diagnose.py --report evals/baselines/default.json
    .venv/bin/python scripts/rag_diagnose.py --category keyword --category anaphora
    .venv/bin/python scripts/rag_diagnose.py --detail 0            # 只看汇总

退出码：0 = 正常；2 = 参数 / 文件 / 格式错误。
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)  # 数据集与报告都是相对路径，统一在项目根目录解析

from app.modules.ai.rag.diagnosis import diagnose_report, render_diagnosis  # noqa: E402
from app.modules.ai.rag.evaluation import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    DatasetError,
    EvalReport,
    load_golden_file,
)

RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
BASELINES_DIR = PROJECT_ROOT / "evals" / "baselines"


def _fail(message: str) -> None:
    print(f"❌ {message}", file=sys.stderr)
    raise SystemExit(2)


def _list_reports() -> int:
    """列出可用的报告（runs 目录全部 + baselines 目录全部）。"""
    for title, directory in (("运行报告 (runs)", RUNS_DIR), ("基线 (baselines)", BASELINES_DIR)):
        files = sorted(directory.glob("*.json")) if directory.is_dir() else []
        print(f"{title}：{directory}")
        if not files:
            print("  （空）")
            continue
        for path in files:
            print(f"  {path.name}  ({path.stat().st_size / 1024:.0f} KB)")
    return 0


def _resolve_report(value: str) -> Path:
    """`latest` → runs 目录最新一份；其它 → baselines/<名>.json、runs 内同名文件或直接当路径。"""
    if value == "latest":
        candidates = sorted(RUNS_DIR.glob("eval-*.json"))
        if not candidates:
            _fail(f"没有可用的历史运行（{RUNS_DIR} 为空）—— 先跑 scripts/rag_eval.py")
        return candidates[-1]
    for candidate in (BASELINES_DIR / f"{value}.json", RUNS_DIR / value, Path(value)):
        if candidate.is_file():
            return candidate
    _fail(f"报告不存在：{value}（试过 baselines/、runs/ 与直接路径）")
    raise  # pragma: no cover


def _load_report(path: Path) -> EvalReport:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"报告不是合法 JSON：{path}：{exc}")
        raise  # pragma: no cover
    if not isinstance(data, dict) or "per_question" not in data:
        _fail(f"报告结构不符合预期（缺 per_question）：{path}")
    return EvalReport.from_dict(data)


def _load_questions(path: str | None) -> tuple[dict, bool]:
    """加载 Golden Dataset 得到 `{id: GoldenQuestion}`（失败则降级为空，不中断归因）。

    期望文档名（`expected_source`）不在报告里，只能回数据集取；它用于判断
    「期望文档是否进过候选池」—— 这一条曾直接定位出「语料被删导致指标下滑」。
    """
    if not path:
        return {}, False
    try:
        golden = load_golden_file(path)
    except DatasetError as exc:
        print(f"⚠️  数据集加载失败，跳过期望文档比对：{exc}", file=sys.stderr)
        return {}, False
    return {question.id: question for question in golden.questions}, True


def _filter_categories(report: EvalReport, categories: list[str]) -> EvalReport:
    """只保留指定分类的题（统计分母随之变化，输出里会标注）。"""
    wanted = set(categories)
    kept = [
        record for record in report.per_question or [] if str(record.get("category") or "") in wanted
    ]
    if not kept:
        found = sorted({str(r.get("category") or "") for r in report.per_question or []})
        _fail(f"过滤后没有题目：{', '.join(sorted(wanted))}（报告里有 {', '.join(found)})")
    return EvalReport(
        meta=report.meta,
        retrieval=report.retrieval,
        answers=report.answers,
        per_question=kept,
    )


def _report_label(path: Path, report: EvalReport) -> str:
    """报告来源标签（带 ts / tag，避免脱离上下文解读归因）。"""
    meta = report.meta or {}
    extras = [item for item in (meta.get("tag"), meta.get("ts")) if item]
    return str(path) + (f"  [{' | '.join(str(x) for x in extras)}]" if extras else "")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RAG 检索失败归因（未召回 vs 召回但排后，只读评测报告）"
    )
    parser.add_argument("--report", default="latest", help="latest | 名称 | 路径（默认 latest）")
    parser.add_argument("--list", action="store_true", help="列出可用报告后退出")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Golden Dataset 路径")
    parser.add_argument("--no-dataset", action="store_true", help="不加载数据集（跳过期望文档比对）")
    parser.add_argument("--top-k", type=int, default=None, help="覆盖线上 top_k（默认读报告 meta）")
    parser.add_argument(
        "--candidate-k", type=int, default=None, help="覆盖候选池 rag_candidate_k（默认读报告 meta）"
    )
    parser.add_argument("--category", action="append", default=[], help="只看指定分类（可重复）")
    parser.add_argument("--detail", type=int, default=12, help="逐题明细条数，0 = 不输出（默认 12）")
    args = parser.parse_args()

    if args.list:
        return _list_reports()

    path = _resolve_report(args.report)
    report = _load_report(path)
    if args.category:
        report = _filter_categories(report, args.category)

    questions, loaded = ({}, False) if args.no_dataset else _load_questions(args.dataset)
    diagnosis = diagnose_report(
        report,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        questions=questions,
        source=_report_label(path, report),
    )

    print(render_diagnosis(diagnosis, limit=max(0, args.detail)))
    if args.category:
        print(f"\n（已按分类过滤：{', '.join(sorted(set(args.category)))}）")
    if not loaded and not args.no_dataset:
        print("\n（数据集不可用 → 已跳过期望文档比对；其余归因不受影响）")

    if not diagnosis.failures:
        print(f"\n✅ 参评 {len(diagnosis.evaluated)} 题全部命中 top_k（{diagnosis.context.top_k}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
