"""阶段 3 评测：规则 / 纯 LLM / 混合解析对比。

运行：
    ./.venv/Scripts/python.exe eval/compare_parsers.py
输出：
    reports/eval_stage3.json / reports/eval_stage3.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agent.nlu.hybrid import parse_hybrid  # noqa: E402
from agent.nlu.llm_parser import LLMParser  # noqa: E402
from agent.nlu.rules import parse  # noqa: E402
from agent.schema import Strategy  # noqa: E402
from agent.tools.screen import screen  # noqa: E402

QUERIES = ROOT / "eval" / "dev_queries.jsonl"
REPORT_JSON = ROOT / "reports" / "eval_stage3.json"
REPORT_MD = ROOT / "reports" / "eval_stage3.md"


def _fmt_val(value) -> str:
    if isinstance(value, list):
        return "[" + ",".join(
            f"{float(x):g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
            for x in value
        ) + "]"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):g}"
    return str(value)


def strategy_slots(strategy: Strategy) -> set[str]:
    out: set[str] = set()
    for cond in strategy.conditions:
        out.add(f"cond:{cond.field}:{cond.op}:{_fmt_val(cond.value)}")
    for name in strategy.universe.industries:
        out.add(f"industry:{name}")
    for name in strategy.universe.exclude_industries:
        out.add(f"exclude_industry:{name}")
    if set(strategy.universe.boards) != {"main", "gem", "star"}:
        out.add("boards:" + ",".join(sorted(strategy.universe.boards)))
    if strategy.ranking:
        out.add(f"rank:{strategy.ranking.by}:{strategy.ranking.order}")
    out.add(f"limit:{strategy.limit}")
    if strategy.risk.exclude_high:
        out.add("risk:exclude_high")
    if strategy.constraints.max_price is not None:
        out.add(f"max_price:{_fmt_val(strategy.constraints.max_price)}")
    if strategy.constraints.budget is not None:
        out.add(f"budget:{_fmt_val(strategy.constraints.budget)}")
    for code in strategy.constraints.holdings_exclude:
        out.add(f"holding:{code}")
    return out


def _tokens(result) -> int:
    meta = result.meta or {}
    usage = meta.get("usage") or (meta.get("llm") or {}).get("usage") or {}
    return int(usage.get("total_tokens", 0) or 0)


def run_mode(mode: str, text: str, llm_parser: LLMParser):
    t0 = time.time()
    try:
        if mode == "rules":
            result = parse(text)
        elif mode == "llm":
            result = llm_parser.parse(text)
        else:
            result = parse_hybrid(text, llm_parser=llm_parser, mode="hybrid")
        return result, time.time() - t0, None
    except Exception as exc:  # noqa: BLE001
        return None, time.time() - t0, f"{type(exc).__name__}: {exc}"


def evaluate_query(mode: str, query: dict, llm_parser: LLMParser) -> dict:
    gold = Strategy.model_validate(query["gold"])
    result, latency, error = run_mode(mode, query["text"], llm_parser)
    row = {
        "id": query["id"],
        "text": query["text"],
        "mode": mode,
        "ok": result is not None,
        "error": error,
        "latency_s": round(latency, 3),
        "tokens": _tokens(result) if result else 0,
    }
    if result is None:
        row.update({
            "slot_f1": 0.0, "slot_exact": False,
            "exec_exact": False, "exec_jaccard": 0.0,
            "unsupported_expected": query.get("unsupported_expected", False),
            "unsupported_hit": False, "unsupported_fp": False,
            "predicted_slots": [], "gold_slots": sorted(strategy_slots(gold)),
        })
        return row

    gold_slots = strategy_slots(gold)
    pred_slots = strategy_slots(result.strategy)
    inter = gold_slots & pred_slots
    precision = len(inter) / len(pred_slots) if pred_slots else 0.0
    recall = len(inter) / len(gold_slots) if gold_slots else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    gold_res = screen(gold)
    pred_res = screen(result.strategy)
    gold_codes = tuple(gold_res.table.index.astype(str))
    pred_codes = tuple(pred_res.table.index.astype(str))
    gold_set, pred_set = set(gold_codes), set(pred_codes)
    jaccard = len(gold_set & pred_set) / len(gold_set | pred_set) if (gold_set | pred_set) else 1.0

    expected_unsupported = bool(query.get("unsupported_expected", False))
    pred_unsupported = bool(result.unsupported)
    row.update({
        "slot_f1": round(f1, 4),
        "slot_exact": gold_slots == pred_slots,
        "exec_exact": gold_codes == pred_codes,
        "exec_jaccard": round(jaccard, 4),
        "unsupported_expected": expected_unsupported,
        "unsupported_hit": expected_unsupported and pred_unsupported,
        "unsupported_fp": (not expected_unsupported) and pred_unsupported,
        "predicted_slots": sorted(pred_slots),
        "gold_slots": sorted(gold_slots),
        "predicted_limit": result.strategy.limit,
        "predicted_unsupported": result.unsupported,
        "source": result.source,
    })
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    ok = [r for r in rows if r["ok"]]
    expected_unsupported = [r for r in rows if r["unsupported_expected"]]
    expected_supported = [r for r in rows if not r["unsupported_expected"]]
    return {
        "n": n,
        "parse_success_rate": round(len(ok) / n, 4) if n else 0.0,
        "slot_f1": round(sum(r["slot_f1"] for r in rows) / n, 4) if n else 0.0,
        "slot_exact_rate": round(sum(1 for r in rows if r["slot_exact"]) / n, 4) if n else 0.0,
        "exec_exact_rate": round(sum(1 for r in rows if r["exec_exact"]) / n, 4) if n else 0.0,
        "exec_jaccard": round(sum(r["exec_jaccard"] for r in rows) / n, 4) if n else 0.0,
        "unsupported_recall": round(
            sum(1 for r in expected_unsupported if r["unsupported_hit"]) / len(expected_unsupported), 4
        ) if expected_unsupported else None,
        "unsupported_fp_rate": round(
            sum(1 for r in expected_supported if r["unsupported_fp"]) / len(expected_supported), 4
        ) if expected_supported else None,
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 3) if n else 0.0,
        "total_tokens": sum(r["tokens"] for r in rows),
    }


def main() -> None:
    queries = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line.strip()]
    llm_parser = LLMParser()
    all_rows: dict[str, list[dict]] = {}
    summaries: dict[str, dict] = {}

    for mode in ["rules", "llm", "hybrid"]:
        rows = [evaluate_query(mode, q, llm_parser) for q in queries]
        all_rows[mode] = rows
        summaries[mode] = summarize(rows)
        print(f"\n=== {mode} ===")
        for r in rows:
            status = "OK" if r["ok"] else "FAIL"
            print(f"{r['id']} {status} F1={r['slot_f1']:.2f} exec={r['exec_jaccard']:.2f} "
                  f"unsup={r['unsupported_hit']} {r['text'][:24]}")
            if r.get("error"):
                print("   error:", r["error"][:160])

    print("\n=== SUMMARY ===")
    header = (f"{'mode':<8}{'parse_ok':>9}{'slot_F1':>9}{'slot_exact':>11}"
              f"{'exec_exact':>11}{'exec_jac':>9}{'unsup_rec':>10}{'unsup_fp':>9}"
              f"{'latency':>9}{'tokens':>8}")
    print(header)
    for mode, s in summaries.items():
        print(f"{mode:<8}{s['parse_success_rate']:>9.2f}{s['slot_f1']:>9.3f}"
              f"{s['slot_exact_rate']:>11.2f}{s['exec_exact_rate']:>11.2f}"
              f"{s['exec_jaccard']:>9.3f}"
              f"{(s['unsupported_recall'] if s['unsupported_recall'] is not None else -1):>10.2f}"
              f"{(s['unsupported_fp_rate'] if s['unsupported_fp_rate'] is not None else -1):>9.2f}"
              f"{s['avg_latency_s']:>9.3f}{s['total_tokens']:>8}")

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps({
        "summary": summaries,
        "rows": all_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 阶段 3 评测：规则 vs LLM vs 混合", "",
             "| 模式 | 解析成功 | 槽位 F1 | 槽位完全一致 | 执行完全一致 | 执行 Jaccard | 不支持召回 | 不支持误报 | 平均耗时(s) | tokens |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mode, s in summaries.items():
        ur = "—" if s["unsupported_recall"] is None else f"{s['unsupported_recall']:.2f}"
        uf = "—" if s["unsupported_fp_rate"] is None else f"{s['unsupported_fp_rate']:.2f}"
        lines.append(
            f"| {mode} | {s['parse_success_rate']:.2f} | {s['slot_f1']:.3f} | "
            f"{s['slot_exact_rate']:.2f} | {s['exec_exact_rate']:.2f} | "
            f"{s['exec_jaccard']:.3f} | {ur} | {uf} | {s['avg_latency_s']:.3f} | {s['total_tokens']} |"
        )
    lines.append("")
    lines.append("> 评测集：`eval/dev_queries.jsonl`，20 条；LLM 结果缓存在 `data/llm_cache/`。")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入 {REPORT_JSON} 和 {REPORT_MD}")


if __name__ == "__main__":
    main()
