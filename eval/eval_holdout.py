"""最终 Holdout 盲测（一次性评估，不用于调参）。

注意：本脚本只在代码冻结后运行一次；失败样例写入报告即可，不据此修改规则/Prompt。
运行：
    ./.venv/Scripts/python.exe eval/eval_holdout.py
输出：
    reports/eval_holdout.json / reports/eval_holdout.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(1, str(EVAL_DIR))
sys.stdout.reconfigure(encoding="utf-8")

from agent.dialogue.manager import DialogueManager  # noqa: E402
from agent.llm.client import get_api_key  # noqa: E402
from agent.nlu.llm_parser import LLMParser  # noqa: E402
from compare_parsers import evaluate_query, summarize as summarize_single  # noqa: E402
from eval_stage6 import _parse_fn, evaluate_multiturn_case, summarize_multiturn  # noqa: E402

HOLDOUT_SINGLE = EVAL_DIR / "holdout_single.jsonl"
HOLDOUT_MULTI = EVAL_DIR / "holdout_multiturn.jsonl"
EXISTING_FILES = [
    EVAL_DIR / "dev_queries.jsonl",
    EVAL_DIR / "multiturn_queries.jsonl",
    EVAL_DIR / "memory_queries.jsonl",
    EVAL_DIR / "test_single.jsonl",
    EVAL_DIR / "test_multiturn.jsonl",
]
REPORT_JSON = ROOT / "reports" / "eval_holdout.json"
REPORT_MD = ROOT / "reports" / "eval_holdout.md"

MODES = ["rules", "hybrid"]


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def check_overlap(single: list[dict], multi: list[dict]) -> dict:
    existing_texts: set[str] = set()
    for path in EXISTING_FILES:
        for item in _load_jsonl(path):
            if "text" in item:
                existing_texts.add(item["text"])
            for key in ("turns", "history"):
                existing_texts.update(item.get(key, []) or [])
            if item.get("turn"):
                existing_texts.add(item["turn"])
    holdout_texts: set[str] = set()
    for item in single:
        holdout_texts.add(item["text"])
    for item in multi:
        for key in ("turns", "history"):
            holdout_texts.update(item.get(key, []) or [])
    return {
        "overlap": sorted(holdout_texts & existing_texts),
        "holdout_texts_n": len(holdout_texts),
    }


def evaluate_guidance(entry: dict, mode: str) -> dict:
    manager = DialogueManager()
    outcome = manager.handle_turn(entry["text"], parse_fn=_parse_fn(mode))
    note = outcome.result.notes[0] if outcome.result.notes else ""
    expect_action = entry.get("expect_action", "guidance")
    ok = outcome.action == expect_action and not manager.history
    expect_note = entry.get("expect_note_contains")
    note_ok = True
    if expect_note:
        note_ok = expect_note in note
        ok = ok and note_ok
    return {
        "id": entry["id"],
        "kind": "guidance",
        "text": entry["text"],
        "expect_action": expect_action,
        "action": outcome.action,
        "ok": ok,
        "note_ok": note_ok,
        "history_len": len(manager.history),
        "note": note[:160],
    }


def main() -> None:
    single = _load_jsonl(HOLDOUT_SINGLE)
    multi = _load_jsonl(HOLDOUT_MULTI)
    overlap = check_overlap(single, multi)
    if overlap["overlap"]:
        print("WARNING overlap:", overlap["overlap"])

    screen_entries = [x for x in single if x.get("kind", "screen") == "screen"]
    guidance_entries = [x for x in single if x.get("kind") == "guidance"]

    results: dict = {"overlap": overlap, "modes": {}}
    llm_parser = LLMParser() if get_api_key() else None
    for mode in MODES:
        screen_rows = [
            evaluate_query(mode, e, llm_parser) if (mode == "rules" or llm_parser) else {
                "id": e["id"], "ok": False, "error": "未配置 API Key",
                "slot_f1": 0.0, "slot_exact": False, "exec_exact": False,
                "exec_jaccard": 0.0, "unsupported_expected": e.get("unsupported_expected", False),
                "unsupported_hit": False, "unsupported_fp": False,
                "latency_s": 0.0, "tokens": 0, "text": e["text"],
                "predicted_slots": [], "gold_slots": [],
            }
            for e in screen_entries
        ]
        guidance_rows = [evaluate_guidance(e, mode) for e in guidance_entries]
        multi_rows = [evaluate_multiturn_case(c, mode=mode) for c in multi]
        screen_summary = summarize_single(screen_rows)
        guidance_pass = (
            round(sum(1 for r in guidance_rows if r["ok"]) / len(guidance_rows), 4)
            if guidance_rows else None
        )
        multi_summary = summarize_multiturn(multi_rows)
        results["modes"][mode] = {
            "single_screen_summary": screen_summary,
            "guidance_pass_rate": guidance_pass,
            "multi_summary": multi_summary,
            "screen_rows": screen_rows,
            "guidance_rows": guidance_rows,
            "multi_rows": multi_rows,
        }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(v):
        return "—" if v is None else f"{v:.2f}"

    lines = [
        "# Holdout 盲测结果（一次性）",
        "",
        f"- 单轮 holdout：`eval/holdout_single.jsonl`，{len(screen_entries)} 条筛选/不支持 + {len(guidance_entries)} 条引导",
        f"- 多轮/记忆 holdout：`eval/holdout_multiturn.jsonl`，{len(multi)} 条",
        f"- 与既有 dev/test 集文本重叠：{len(overlap['overlap'])} 条",
        "- 说明：代码冻结后一次性评估；失败项仅记录错误分析，不据此回改规则与 Prompt。",
        "",
        "## 一、单轮筛选/不支持",
        "",
        "| 模式 | 解析成功 | 槽位 F1 | 槽位完全一致 | 执行完全一致 | 执行 Jaccard | 不支持召回 | 不支持误报 | 平均耗时(s) | tokens |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        s = results["modes"][mode]["single_screen_summary"]
        ur = "—" if s["unsupported_recall"] is None else f"{s['unsupported_recall']:.2f}"
        uf = "—" if s["unsupported_fp_rate"] is None else f"{s['unsupported_fp_rate']:.2f}"
        lines.append(
            f"| {mode} | {s['parse_success_rate']:.2f} | {s['slot_f1']:.3f} | "
            f"{s['slot_exact_rate']:.2f} | {s['exec_exact_rate']:.2f} | {s['exec_jaccard']:.3f} | "
            f"{ur} | {uf} | {s['avg_latency_s']:.3f} | {s['total_tokens']} |"
        )
    lines += [
        "",
        "## 二、引导（问候/能力/超出职责/空查询）",
        "",
        "| 模式 | 引导通过率 |",
        "|---|---|",
    ]
    for mode in MODES:
        lines.append(f"| {mode} | {pct(results['modes'][mode]['guidance_pass_rate'])} |")
    lines += [
        "",
        "## 三、多轮/记忆",
        "",
        "| 模式 | 动作准确率 | 槽位完全一致 | 执行完全一致 | 澄清召回 | 多余澄清率 | 修订准确率 | 记忆召回准确率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        s = results["modes"][mode]["multi_summary"]
        lines.append(
            f"| {mode} | {s['action_accuracy']:.2f} | {pct(s['slot_exact_rate'])} | "
            f"{pct(s['exec_exact_rate'])} | {pct(s['clarify_recall'])} | "
            f"{s['clarify_extra_rate']:.2f} | {pct(s['revision_accuracy'])} | "
            f"{pct(s['memory_recall_accuracy'])} |"
        )
    lines += ["", "## 四、失败样例（仅记录，不用于调参）", ""]
    for mode in MODES:
        block = results["modes"][mode]
        s_fail = [
            r for r in block["screen_rows"]
            if (not r.get("slot_exact")) or (not r.get("exec_exact"))
            or (r.get("unsupported_hit") != r.get("unsupported_expected"))
            or ((not r.get("unsupported_expected")) and r.get("unsupported_fp"))
        ]
        g_fail = [r for r in block["guidance_rows"] if not r["ok"]]
        m_fail = [
            r for r in block["multi_rows"]
            if not (r.get("actions_exact") and r.get("slot_exact") and r.get("exec_exact"))
        ]
        lines.append(f"- **[{mode}]** 单轮失败 {len(s_fail)}：")
        for r in s_fail:
            lines.append(
                f"  - {r['id']} {r.get('text', '')}：gold={r.get('gold_slots')}，"
                f"pred={r.get('predicted_slots')}，unsupported={r.get('predicted_unsupported')}"
            )
        lines.append(f"- **[{mode}]** 引导失败 {len(g_fail)}：")
        for r in g_fail:
            lines.append(f"  - {r['id']} {r['text']}：action={r['action']}，note={r.get('note')}")
        lines.append(f"- **[{mode}]** 多轮失败 {len(m_fail)}：")
        for r in m_fail:
            lines.append(
                f"  - {r['id']}：actions={r.get('actions')}，clarify={r.get('predicted_clarify')}/"
                f"{r.get('expected_clarify')}，gold={r.get('gold_slots')}，pred={r.get('predicted_slots')}"
            )
    lines += [
        "",
        "## 五、说明",
        "",
        "- 本次为冻结代码后的首次也是唯一一次 holdout 运行；结果未用于调参。",
        "- 样本量有限（单轮 24 + 多轮 12），单条样本对比例影响较大；失败案例可作为后续改进输入，但需另建新 holdout 验证。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        mode: {
            "single": results["modes"][mode]["single_screen_summary"],
            "guidance": results["modes"][mode]["guidance_pass_rate"],
            "multi": results["modes"][mode]["multi_summary"],
        }
        for mode in MODES
    }, ensure_ascii=False, indent=2))
    print(f"\n已写入 {REPORT_JSON} 和 {REPORT_MD}")


if __name__ == "__main__":
    main()
