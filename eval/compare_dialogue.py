"""阶段 4 评测：多轮子集（澄清召回、多余澄清率、修订准确率）。

运行：
    ./.venv/Scripts/python.exe eval/compare_dialogue.py
输出：
    reports/eval_stage4.json / reports/eval_stage4.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agent.dialogue.manager import DialogueManager  # noqa: E402
from agent.nlu.rules import parse  # noqa: E402
from agent.schema import Strategy  # noqa: E402
from agent.tools.screen import screen  # noqa: E402

QUERIES = ROOT / "eval" / "multiturn_queries.jsonl"
REPORT_JSON = ROOT / "reports" / "eval_stage4.json"
REPORT_MD = ROOT / "reports" / "eval_stage4.md"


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


def evaluate_query(query: dict) -> dict:
    manager = DialogueManager()
    predicted_clarify: list[str] = []
    actions: list[str] = []
    errors: list[str] = []
    for turn_text in query["turns"]:
        try:
            outcome = manager.handle_turn(turn_text, parse_fn=parse)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
            break
        actions.append(outcome.action)
        for q in outcome.questions:
            if q.slot not in predicted_clarify:
                predicted_clarify.append(q.slot)

    gold = Strategy.model_validate(query["gold"])
    gold_slots = strategy_slots(gold)
    expected_slots = set(query.get("expect_clarify", []))
    pred_slots_set = set(predicted_clarify)

    row = {
        "id": query["id"],
        "type": query.get("type", ""),
        "turns": query["turns"],
        "expect_actions": query.get("expect_actions", []),
        "actions": actions,
        "actions_exact": actions == query.get("expect_actions", []),
        "expected_clarify": sorted(expected_slots),
        "predicted_clarify": sorted(pred_slots_set),
        "clarify_hit": len(pred_slots_set & expected_slots),
        "clarify_false": len(pred_slots_set - expected_slots),
        "clarify_missed": len(expected_slots - pred_slots_set),
        "errors": errors,
    }
    if manager.current_strategy is None:
        row.update({
            "ok": False, "slot_f1": 0.0, "slot_exact": False,
            "exec_exact": False, "exec_jaccard": 0.0,
            "gold_slots": sorted(gold_slots), "predicted_slots": [],
        })
        return row

    pred_strategy = manager.current_strategy
    pred_slots = strategy_slots(pred_strategy)
    inter = gold_slots & pred_slots
    precision = len(inter) / len(pred_slots) if pred_slots else 0.0
    recall = len(inter) / len(gold_slots) if gold_slots else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    gold_codes = tuple(screen(gold).table.index.astype(str))
    pred_codes = tuple(screen(pred_strategy).table.index.astype(str))
    gold_set, pred_set = set(gold_codes), set(pred_codes)
    jaccard = len(gold_set & pred_set) / len(gold_set | pred_set) if (gold_set | pred_set) else 1.0
    row.update({
        "ok": not errors,
        "slot_f1": round(f1, 4),
        "slot_exact": gold_slots == pred_slots,
        "exec_exact": gold_codes == pred_codes,
        "exec_jaccard": round(jaccard, 4),
        "gold_slots": sorted(gold_slots),
        "predicted_slots": sorted(pred_slots),
    })
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    exp_slots = sum(len(r["expected_clarify"]) for r in rows)
    hit_slots = sum(r["clarify_hit"] for r in rows)
    pred_slots = sum(len(r["predicted_clarify"]) for r in rows)
    false_slots = sum(r["clarify_false"] for r in rows)

    no_ambig_rows = [r for r in rows if not r["expected_clarify"]]
    no_ambig_clean = sum(1 for r in no_ambig_rows if not r["predicted_clarify"])

    revision_rows = [r for r in rows if "revise" in r.get("expect_actions", [])]
    revision_ok = sum(
        1 for r in revision_rows
        if r["actions_exact"] and r.get("slot_exact") and r.get("exec_exact")
    )
    return {
        "n": n,
        "slot_f1": round(sum(r["slot_f1"] for r in rows) / n, 4) if n else 0.0,
        "slot_exact_rate": round(sum(1 for r in rows if r.get("slot_exact")) / n, 4) if n else 0.0,
        "exec_exact_rate": round(sum(1 for r in rows if r.get("exec_exact")) / n, 4) if n else 0.0,
        "exec_jaccard": round(sum(r["exec_jaccard"] for r in rows) / n, 4) if n else 0.0,
        "clarify_recall": round(hit_slots / exp_slots, 4) if exp_slots else None,
        "clarify_extra_rate": round(false_slots / pred_slots, 4) if pred_slots else 0.0,
        "over_clarify_query_rate": round(
            1 - no_ambig_clean / len(no_ambig_rows), 4
        ) if no_ambig_rows else None,
        "revision_accuracy": round(revision_ok / len(revision_rows), 4) if revision_rows else None,
        "revise_n": len(revision_rows),
    }


def main() -> None:
    queries = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [evaluate_query(q) for q in queries]
    summary = summarize(rows)

    for r in rows:
        print(f"{r['id']} {r['type']:<8} actions={r['actions']} "
              f"clarify={r['predicted_clarify']}/{r['expected_clarify']} "
              f"slot_exact={r.get('slot_exact')} exec={r.get('exec_jaccard')}")
        if not r.get("slot_exact"):
            print("   gold:", r.get("gold_slots"))
            print("   pred:", r.get("predicted_slots"))
        if r["errors"]:
            print("   errors:", r["errors"])

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps({
        "summary": summary,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(v):
        return "—" if v is None else f"{v:.2f}"

    lines = [
        "# 阶段 4 评测：主动澄清 + 多轮修订",
        "",
        f"- 评测集：`eval/multiturn_queries.jsonl`，{summary['n']} 条多轮样本（规则解析离线执行）",
        f"- 评测脚本：`eval/compare_dialogue.py`",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 最终策略槽位 F1 | {summary['slot_f1']:.3f} |",
        f"| 最终槽位完全一致率 | {summary['slot_exact_rate']:.2f} |",
        f"| 最终执行完全一致率 | {summary['exec_exact_rate']:.2f} |",
        f"| 最终执行 Jaccard | {summary['exec_jaccard']:.3f} |",
        f"| 澄清召回（该问的问了） | {pct(summary['clarify_recall'])} |",
        f"| 多余澄清率（误追问/总追问） | {summary['clarify_extra_rate']:.2f} |",
        f"| 无歧义查询误追问率 | {pct(summary['over_clarify_query_rate'])} |",
        f"| 修订准确率（动作+槽位+执行全对） | {pct(summary['revision_accuracy'])}（n={summary['revise_n']}） |",
        "",
        "> 说明：Jaccard 阈值 0.8，一次最多追问 2 个问题；“多余澄清率”指追问了不在期望集合内的槽位占比。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入 {REPORT_JSON} 和 {REPORT_MD}")


if __name__ == "__main__":
    main()
