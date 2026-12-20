"""阶段 5 评测：记忆召回/偏好合并准确率 + 价量回测演示。

运行：
    ./.venv/Scripts/python.exe eval/compare_memory.py
输出：
    reports/eval_stage5.json / reports/eval_stage5.md
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
eval_dir = Path(__file__).resolve().parent
if str(eval_dir) not in sys.path:
    sys.path.insert(1, str(eval_dir))
sys.stdout.reconfigure(encoding="utf-8")

from agent.dialogue.manager import DialogueManager  # noqa: E402
from agent.nlu.rules import parse  # noqa: E402
from agent.schema import Strategy  # noqa: E402
from agent.store.memory import MemoryStore  # noqa: E402
from agent.tools.backtest import backtest  # noqa: E402
from agent.tools.screen import screen  # noqa: E402
from compare_dialogue import strategy_slots  # noqa: E402

QUERIES = ROOT / "eval" / "memory_queries.jsonl"
REPORT_JSON = ROOT / "reports" / "eval_stage5.json"
REPORT_MD = ROOT / "reports" / "eval_stage5.md"

BACKTEST_DEMOS = [
    ("bt01", "按60日涨幅排序，找10只"),
    ("bt02", "按5日涨幅排序，找10只"),
    ("bt03", "市值50到500亿，按60日涨幅排序，找10只"),
    ("bt04", "半导体，按60日涨幅排序，找5只"),
    ("bt05", "市盈率低于30，按60日涨幅排序，找10只"),
]


def evaluate_memory(query: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "memory.sqlite"
        seed_store = MemoryStore(db_path)
        seed_mgr = DialogueManager(memory=seed_store, session_id="seed")
        for text in query.get("history", []):
            seed_mgr.handle_turn(text, parse_fn=parse)

        recall_mgr = DialogueManager(memory=MemoryStore(db_path), session_id="recall")
        outcome = recall_mgr.handle_turn(query["turn"], parse_fn=parse)

    gold = Strategy.model_validate(query["gold"])
    gold_slots = strategy_slots(gold)
    pred_strategy = outcome.strategy
    pred_slots = strategy_slots(pred_strategy)
    inter = gold_slots & pred_slots
    precision = len(inter) / len(pred_slots) if pred_slots else 0.0
    recall = len(inter) / len(gold_slots) if gold_slots else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    gold_codes = tuple(screen(gold).table.index.astype(str))
    pred_codes = tuple(screen(pred_strategy).table.index.astype(str))
    gs, ps = set(gold_codes), set(pred_codes)
    jaccard = len(gs & ps) / len(gs | ps) if (gs | ps) else 1.0
    changes = outcome.changes or []
    source_shown = any("记忆偏好" in c and "来源：" in c for c in changes)
    return {
        "id": query["id"],
        "type": query.get("type", ""),
        "turn": query["turn"],
        "expect_action": query.get("expect_action", ""),
        "action": outcome.action,
        "action_ok": outcome.action == query.get("expect_action", ""),
        "changes": changes,
        "source_shown": source_shown,
        "slot_f1": round(f1, 4),
        "slot_exact": gold_slots == pred_slots,
        "exec_exact": gold_codes == pred_codes,
        "exec_jaccard": round(jaccard, 4),
        "gold_slots": sorted(gold_slots),
        "predicted_slots": sorted(pred_slots),
    }


def evaluate_backtest_demo(demo_id: str, text: str) -> dict:
    strategy = parse(text).strategy
    bt = backtest(strategy)
    return {
        "id": demo_id,
        "text": text,
        "eligible": bt.eligible,
        "reasons": bt.reasons,
        "n_selected": bt.n_selected,
        "n_evaluated": bt.n_evaluated,
        "n_missing_price": bt.n_missing_price,
        "avg_return_pct": bt.avg_return_pct,
        "median_return_pct": bt.median_return_pct,
        "benchmark_return_pct": bt.benchmark_return_pct,
        "excess_return_pct": bt.excess_return_pct,
        "win_rate": bt.win_rate,
        "worst_return_pct": bt.worst_return_pct,
        "downside_ratio": bt.downside_ratio,
        "max_drawdown_pct": bt.max_drawdown_pct,
        "drawdown_note": bt.drawdown_note,
        "caveats": bt.caveats,
    }


def summarize(rows: list[dict], backtests: list[dict]) -> dict:
    n = len(rows)
    recall_rows = [r for r in rows if r["expect_action"] == "recall"]
    no_cue_rows = [r for r in rows if r["type"] == "no_cue"]
    bt_rows = [b for b in backtests if b["eligible"]]
    return {
        "n": n,
        "action_accuracy": round(sum(1 for r in rows if r["action_ok"]) / n, 4) if n else 0.0,
        "slot_f1": round(sum(r["slot_f1"] for r in rows) / n, 4) if n else 0.0,
        "slot_exact_rate": round(sum(1 for r in rows if r["slot_exact"]) / n, 4) if n else 0.0,
        "exec_exact_rate": round(sum(1 for r in rows if r["exec_exact"]) / n, 4) if n else 0.0,
        "exec_jaccard": round(sum(r["exec_jaccard"] for r in rows) / n, 4) if n else 0.0,
        "recall_trigger_accuracy": round(
            sum(1 for r in recall_rows if r["action"] == "recall") / len(recall_rows), 4
        ) if recall_rows else None,
        "preference_merge_accuracy": round(
            sum(1 for r in recall_rows if r["slot_exact"] and r["exec_exact"]) / len(recall_rows), 4
        ) if recall_rows else None,
        "source_display_rate": round(
            sum(1 for r in recall_rows if r["source_shown"]) / len(recall_rows), 4
        ) if recall_rows else None,
        "no_silent_apply_rate": round(
            sum(1 for r in no_cue_rows if r["slot_exact"]) / len(no_cue_rows), 4
        ) if no_cue_rows else None,
        "backtest_eligible_rate": round(len(bt_rows) / len(backtests), 4) if backtests else None,
        "backtest_reject_fundamental": any(
            (not b["eligible"]) and any("pe" in r for r in b["reasons"]) for b in backtests
        ),
    }


def main() -> None:
    queries = [
        json.loads(line)
        for line in QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [evaluate_memory(q) for q in queries]
    backtests = [evaluate_backtest_demo(i, t) for i, t in BACKTEST_DEMOS]
    summary = summarize(rows, backtests)

    for r in rows:
        print(f"{r['id']} {r['type']:<8} action={r['action']} "
              f"slot_exact={r['slot_exact']} exec={r['exec_jaccard']} "
              f"source={r['source_shown']}")
        if not r["slot_exact"]:
            print("   gold:", r["gold_slots"])
            print("   pred:", r["predicted_slots"])
    print("\n--- backtest demos ---")
    for b in backtests:
        print(f"{b['id']} eligible={b['eligible']} avg={b['avg_return_pct']} "
              f"bench={b['benchmark_return_pct']} excess={b['excess_return_pct']} "
              f"win={b['win_rate']} {b['text']}")
    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps({
        "summary": summary,
        "memory_rows": rows,
        "backtest_rows": backtests,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(v):
        return "—" if v is None else f"{v:.2f}"

    lines = [
        "# 阶段 5 评测：SQLite 记忆 / 偏好召回 + 价量回测演示",
        "",
        f"- 记忆评测集：`eval/memory_queries.jsonl`，{summary['n']} 条（规则解析离线执行）",
        f"- 回测演示：{len(backtests)} 条策略（基线 2026-10-09 → 当前 2026-12-14）",
        "",
        "## 一、记忆与偏好召回",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 动作准确率（recall/new 判定） | {summary['action_accuracy']:.2f} |",
        f"| 最终策略槽位 F1 | {summary['slot_f1']:.3f} |",
        f"| 最终槽位完全一致率 | {summary['slot_exact_rate']:.2f} |",
        f"| 最终执行完全一致率 | {summary['exec_exact_rate']:.2f} |",
        f"| 召回触发准确率 | {pct(summary['recall_trigger_accuracy'])} |",
        f"| 偏好合并准确率（槽位+执行全对） | {pct(summary['preference_merge_accuracy'])} |",
        f"| 偏好来源展示率 | {pct(summary['source_display_rate'])} |",
        f"| 无召回口令时不静默套用（准确率） | {pct(summary['no_silent_apply_rate'])} |",
        "",
        "## 二、价量回测演示（仅演示，不构成收益承诺）",
        "",
        "| 用例 | 策略 | 可回测 | 入选/可算 | 组合等权收益 | 基准等权收益 | 超额 | 胜率 | 最差个股 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b in backtests:
        if b["eligible"]:
            lines.append(
                f"| {b['id']} | {b['text']} | 是 | {b['n_selected']}/{b['n_evaluated']} | "
                f"{b['avg_return_pct']:+.2f}% | {b['benchmark_return_pct']:+.2f}% | "
                f"{b['excess_return_pct']:+.2f}% | {b['win_rate']:.0%} | {b['worst_return_pct']:+.2f}% |"
            )
        else:
            lines.append(
                f"| {b['id']} | {b['text']} | 否 | — | — | — | — | — | — |"
            )
    lines += [
        "",
        "被拒绝的回测原因示例：",
        "",
    ]
    for b in backtests:
        if not b["eligible"]:
            lines.append(f"- `{b['text']}`：" + "；".join(b["reasons"]))
    lines += [
        "",
        "> 说明：仅有两个时点快照，无法计算真实最大回撤（没有日频净值路径）；"
        "回测结果只统计期末仍有价格的股票，存在幸存者偏差与样本期短的问题；"
        "财务、质量、风险类字段因前视偏差被拒绝参与价量回测。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入 {REPORT_JSON} 和 {REPORT_MD}")


if __name__ == "__main__":
    main()
