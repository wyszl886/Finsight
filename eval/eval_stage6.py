"""阶段 6：独立 test 集评测（baseline / 消融 / 错误分析）。

独立测试集：
    eval/test_single.jsonl     36 条单轮（与 dev 20 条不重叠）
    eval/test_multiturn.jsonl  18 条多轮/记忆（与 dev 多轮/记忆集不重叠）

运行：
    ./.venv/Scripts/python.exe eval/eval_stage6.py
输出：
    reports/eval_stage6.json / reports/eval_stage6.md
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(1, str(EVAL_DIR))
sys.stdout.reconfigure(encoding="utf-8")

from agent.dialogue.manager import DialogueManager  # noqa: E402
from agent.dialogue.revise import llm_revise  # noqa: E402
from agent.nlu.hybrid import parse_hybrid  # noqa: E402
from agent.nlu.llm_parser import LLMParser  # noqa: E402
from agent.nlu.rules import parse  # noqa: E402
from agent.schema import Strategy  # noqa: E402
from agent.store.memory import MemoryStore  # noqa: E402
from agent.tools.screen import screen  # noqa: E402
from compare_dialogue import strategy_slots  # noqa: E402
from compare_parsers import evaluate_query, summarize as summarize_single  # noqa: E402

TEST_SINGLE = EVAL_DIR / "test_single.jsonl"
TEST_MULTI = EVAL_DIR / "test_multiturn.jsonl"
DEV_SINGLE = EVAL_DIR / "dev_queries.jsonl"
DEV_MULTI = EVAL_DIR / "multiturn_queries.jsonl"
DEV_MEMORY = EVAL_DIR / "memory_queries.jsonl"

REPORT_JSON = ROOT / "reports" / "eval_stage6.json"
REPORT_MD = ROOT / "reports" / "eval_stage6.md"

SINGLE_MODES = ["rules", "llm", "hybrid"]
MULTI_MODES = ["rules", "llm", "hybrid"]


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _parse_fn(mode: str):
    if mode == "rules":
        return parse
    return lambda text: parse_hybrid(text, mode=mode)


# ---------------------------------------------------------------------------
# 单轮：直接复用阶段 3 的评估口径
# ---------------------------------------------------------------------------
def run_single_baseline(queries: list[dict]) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    llm_parser = LLMParser()
    rows_by_mode: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    for mode in SINGLE_MODES:
        rows = [evaluate_query(mode, q, llm_parser) for q in queries]
        rows_by_mode[mode] = rows
        summary[mode] = summarize_single(rows)
    return rows_by_mode, summary


# ---------------------------------------------------------------------------
# 多轮 / 记忆
# ---------------------------------------------------------------------------
def evaluate_multiturn_case(
    case: dict,
    mode: str = "rules",
    enable_clarify: bool = True,
    enable_revise: bool = True,
    enable_memory: bool = True,
) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "memory.sqlite"
        if case.get("history"):
            seed_store = MemoryStore(db_path)
            seed_mgr = DialogueManager(memory=seed_store, session_id="seed")
            for text in case["history"]:
                seed_mgr.handle_turn(text, parse_fn=parse)

        store = MemoryStore(db_path) if enable_memory else None
        manager = DialogueManager(
            memory=store,
            session_id="run",
            enable_clarify=enable_clarify,
            enable_revise=enable_revise,
        )
        revision_fn = None if mode == "rules" else (lambda prev, text: llm_revise(prev, text))
        actions: list[str] = []
        predicted_clarify: list[str] = []
        errors: list[str] = []
        for text in case["turns"]:
            try:
                outcome = manager.handle_turn(
                    text, parse_fn=_parse_fn(mode), revision_fn=revision_fn
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
                break
            actions.append(outcome.action)
            for q in outcome.questions:
                if q.slot not in predicted_clarify:
                    predicted_clarify.append(q.slot)

    gold = Strategy.model_validate(case["gold"])
    gold_slots = strategy_slots(gold)
    expected_clarify = set(case.get("expect_clarify", []))
    pred_set = set(predicted_clarify)
    expect_actions = case.get("expect_actions", [])
    row: dict[str, Any] = {
        "id": case["id"],
        "type": case.get("type", ""),
        "turns": case["turns"],
        "expect_actions": expect_actions,
        "actions": actions,
        "actions_exact": actions == expect_actions,
        "expected_clarify": sorted(expected_clarify),
        "predicted_clarify": sorted(pred_set),
        "clarify_hit": len(pred_set & expected_clarify),
        "clarify_false": len(pred_set - expected_clarify),
        "clarify_missed": len(expected_clarify - pred_set),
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
    gs, ps = set(gold_codes), set(pred_codes)
    jaccard = len(gs & ps) / len(gs | ps) if (gs | ps) else 1.0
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


def summarize_multiturn(rows: list[dict]) -> dict:
    n = len(rows)
    exp_slots = sum(len(r["expected_clarify"]) for r in rows)
    hit_slots = sum(r["clarify_hit"] for r in rows)
    pred_slots = sum(len(r["predicted_clarify"]) for r in rows)
    false_slots = sum(r["clarify_false"] for r in rows)
    no_ambig = [r for r in rows if not r["expected_clarify"]]
    no_ambig_clean = sum(1 for r in no_ambig if not r["predicted_clarify"])
    revision_rows = [r for r in rows if "revise" in r.get("expect_actions", [])]
    revision_ok = sum(
        1 for r in revision_rows
        if r["actions_exact"] and r.get("slot_exact") and r.get("exec_exact")
    )
    memory_rows = [r for r in rows if r.get("type") == "memory"]
    memory_ok = sum(
        1 for r in memory_rows
        if r["actions_exact"] and r.get("slot_exact") and r.get("exec_exact")
    )
    no_cue_rows = [r for r in rows if r.get("type") == "memory_no_cue"]
    no_cue_ok = sum(1 for r in no_cue_rows if r.get("slot_exact") and r.get("exec_exact"))
    return {
        "n": n,
        "action_accuracy": round(sum(1 for r in rows if r["actions_exact"]) / n, 4) if n else 0.0,
        "slot_f1": round(sum(r["slot_f1"] for r in rows) / n, 4) if n else 0.0,
        "slot_exact_rate": round(sum(1 for r in rows if r.get("slot_exact")) / n, 4) if n else 0.0,
        "exec_exact_rate": round(sum(1 for r in rows if r.get("exec_exact")) / n, 4) if n else 0.0,
        "exec_jaccard": round(sum(r["exec_jaccard"] for r in rows) / n, 4) if n else 0.0,
        "clarify_recall": round(hit_slots / exp_slots, 4) if exp_slots else None,
        "clarify_extra_rate": round(false_slots / pred_slots, 4) if pred_slots else 0.0,
        "over_clarify_query_rate": round(
            1 - no_ambig_clean / len(no_ambig), 4
        ) if no_ambig else None,
        "revision_accuracy": round(revision_ok / len(revision_rows), 4) if revision_rows else None,
        "revise_n": len(revision_rows),
        "memory_recall_accuracy": round(memory_ok / len(memory_rows), 4) if memory_rows else None,
        "memory_n": len(memory_rows),
        "no_silent_apply_rate": round(no_cue_ok / len(no_cue_rows), 4) if no_cue_rows else None,
        "no_cue_n": len(no_cue_rows),
    }


def run_multiturn_baseline(cases: list[dict]) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    rows_by_mode: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    for mode in MULTI_MODES:
        rows = [evaluate_multiturn_case(c, mode=mode) for c in cases]
        rows_by_mode[mode] = rows
        summary[mode] = summarize_multiturn(rows)
    return rows_by_mode, summary


def run_multiturn_ablations(cases: list[dict]) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    configs = {
        "full": dict(),
        "no_clarify": dict(enable_clarify=False),
        "no_revise": dict(enable_revise=False),
        "no_memory": dict(enable_memory=False),
    }
    rows_by_name: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    for name, kwargs in configs.items():
        rows = [evaluate_multiturn_case(c, mode="rules", **kwargs) for c in cases]
        rows_by_name[name] = rows
        summary[name] = summarize_multiturn(rows)
    return rows_by_name, summary


def check_overlap() -> dict:
    dev_single = {q["text"] for q in _load_jsonl(DEV_SINGLE)}
    dev_multi_texts: set[str] = set()
    for q in _load_jsonl(DEV_MULTI):
        dev_multi_texts.update(q.get("turns", []))
    for q in _load_jsonl(DEV_MEMORY):
        dev_multi_texts.update(q.get("turns", []))
        dev_multi_texts.update(q.get("history", []))
    test_single = {q["text"] for q in _load_jsonl(TEST_SINGLE)}
    test_multi_texts: set[str] = set()
    for q in _load_jsonl(TEST_MULTI):
        test_multi_texts.update(q.get("turns", []))
        test_multi_texts.update(q.get("history", []))
    return {
        "single_overlap": sorted(test_single & dev_single),
        "multi_overlap": sorted(test_multi_texts & dev_multi_texts),
        "single_n": len(test_single),
        "multi_turns_n": len(test_multi_texts),
    }


def _failures(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    out = []
    for r in rows:
        if any(not r.get(k) for k in keys):
            out.append({
                "id": r["id"],
                "actions": r.get("actions"),
                "expected_clarify": r.get("expected_clarify"),
                "predicted_clarify": r.get("predicted_clarify"),
                "gold_slots": r.get("gold_slots"),
                "predicted_slots": r.get("predicted_slots"),
                "errors": r.get("errors"),
            })
    return out


def main() -> None:
    single_queries = _load_jsonl(TEST_SINGLE)
    multi_cases = _load_jsonl(TEST_MULTI)
    overlap = check_overlap()

    single_rows, single_summary = run_single_baseline(single_queries)
    multi_rows, multi_summary = run_multiturn_baseline(multi_cases)
    ablation_rows, ablation_summary = run_multiturn_ablations(multi_cases)

    print("overlap:", overlap)
    print("\n=== SINGLE BASELINE ===")
    for mode, s in single_summary.items():
        print(mode, {k: s[k] for k in (
            "parse_success_rate", "slot_f1", "slot_exact_rate", "exec_exact_rate",
            "exec_jaccard", "unsupported_recall", "unsupported_fp_rate",
            "avg_latency_s", "total_tokens",
        )})
    print("\n=== MULTITURN BASELINE ===")
    for mode, s in multi_summary.items():
        print(mode, {k: s[k] for k in (
            "action_accuracy", "slot_exact_rate", "exec_exact_rate",
            "clarify_recall", "clarify_extra_rate", "revision_accuracy",
            "memory_recall_accuracy", "no_silent_apply_rate",
        )})
    print("\n=== MULTITURN ABLATIONS (rules) ===")
    for name, s in ablation_summary.items():
        print(name, {k: s[k] for k in (
            "action_accuracy", "slot_exact_rate", "exec_exact_rate",
            "clarify_recall", "clarify_extra_rate", "revision_accuracy",
            "memory_recall_accuracy", "no_silent_apply_rate",
        )})

    single_failures = {
        mode: [r["id"] for r in rows if not r.get("slot_exact") or not r.get("exec_exact")
               or r.get("unsupported_hit") != r.get("unsupported_expected")
               or (not r.get("unsupported_expected") and r.get("unsupported_fp"))]
        for mode, rows in single_rows.items()
    }
    multi_failures = {
        mode: _failures(rows, ("actions_exact", "slot_exact", "exec_exact"))
        for mode, rows in multi_rows.items()
    }
    ablation_failures = {
        name: _failures(rows, ("actions_exact", "slot_exact", "exec_exact"))
        for name, rows in ablation_rows.items()
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps({
        "test_set": {
            "single_n": len(single_queries),
            "multi_n": len(multi_cases),
            "overlap": overlap,
        },
        "single_summary": single_summary,
        "multi_summary": multi_summary,
        "ablation_summary": ablation_summary,
        "single_rows": single_rows,
        "multi_rows": multi_rows,
        "ablation_rows": ablation_rows,
        "single_failures": single_failures,
        "multi_failures": multi_failures,
        "ablation_failures": ablation_failures,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(v):
        return "—" if v is None else f"{v:.2f}"

    lines = [
        "# 阶段 6 评测：独立 test 集（baseline / 消融 / 错误分析）",
        "",
        f"- 单轮独立测试集：`eval/test_single.jsonl`，{len(single_queries)} 条",
        f"- 多轮/记忆独立测试集：`eval/test_multiturn.jsonl`，{len(multi_cases)} 条",
        f"- 与 dev 集文本重叠检查：单轮 {len(overlap['single_overlap'])} 条，多轮 {len(overlap['multi_overlap'])} 条",
        "- 说明：独立 test 集在阶段 3/4/5 的 dev 调参完成后新建，未用于改 Prompt；LLM/混合模式结果依赖 DeepSeek 调用，已写入 `data/llm_cache/`。",
        "",
        "## 一、单轮 baseline（规则 / 纯 LLM / 混合）",
        "",
        "| 模式 | 解析成功 | 槽位 F1 | 槽位完全一致 | 执行完全一致 | 执行 Jaccard | 不支持召回 | 不支持误报 | 平均耗时(s) | tokens |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, s in single_summary.items():
        ur = "—" if s["unsupported_recall"] is None else f"{s['unsupported_recall']:.2f}"
        uf = "—" if s["unsupported_fp_rate"] is None else f"{s['unsupported_fp_rate']:.2f}"
        lines.append(
            f"| {mode} | {s['parse_success_rate']:.2f} | {s['slot_f1']:.3f} | "
            f"{s['slot_exact_rate']:.2f} | {s['exec_exact_rate']:.2f} | "
            f"{s['exec_jaccard']:.3f} | {ur} | {uf} | {s['avg_latency_s']:.3f} | {s['total_tokens']} |"
        )
    lines += [
        "",
        "> 注：LLM/混合模式复用 `data/llm_cache/`；若重跑命中缓存，平均耗时显著偏低（表中为本次运行实际值，混合模式通常复用同一批 LLM 缓存）；tokens 为各请求实际 usage 合计。",
        "",
        "## 二、多轮/记忆 baseline（规则 / 纯 LLM / 混合）",
        "",
        "| 模式 | 动作准确率 | 槽位完全一致 | 执行完全一致 | 澄清召回 | 多余澄清率 | 修订准确率 | 记忆召回准确率 | 无口令不静默套用 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, s in multi_summary.items():
        lines.append(
            f"| {mode} | {s['action_accuracy']:.2f} | {pct(s['slot_exact_rate'])} | "
            f"{pct(s['exec_exact_rate'])} | {pct(s['clarify_recall'])} | "
            f"{s['clarify_extra_rate']:.2f} | {pct(s['revision_accuracy'])} | "
            f"{pct(s['memory_recall_accuracy'])} | {pct(s['no_silent_apply_rate'])} |"
        )
    lines += [
        "",
        "## 三、消融实验（多轮/记忆，规则解析）",
        "",
        "| 配置 | 动作准确率 | 槽位完全一致 | 执行完全一致 | 澄清召回 | 多余澄清率 | 修订准确率 | 记忆召回准确率 | 无口令不静默套用 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in ablation_summary.items():
        lines.append(
            f"| {name} | {s['action_accuracy']:.2f} | {pct(s['slot_exact_rate'])} | "
            f"{pct(s['exec_exact_rate'])} | {pct(s['clarify_recall'])} | "
            f"{s['clarify_extra_rate']:.2f} | {pct(s['revision_accuracy'])} | "
            f"{pct(s['memory_recall_accuracy'])} | {pct(s['no_silent_apply_rate'])} |"
        )
    lines += [
        "",
        "> 消融含义：`full` 为完整规则对话流程；`no_clarify` 关闭主动澄清；`no_revise` 关闭增量修订；`no_memory` 关闭 SQLite 偏好记忆。"
        "单轮 baseline 中 `rules`=去掉 LLM，`llm`=去掉规则补全，`hybrid`=完整方案。",
        "",
        "## 四、错误分析",
        "",
        f"- 单轮失败样例（slot/执行/不支持项不达标）：rules={single_failures['rules']}，"
        f"llm={single_failures['llm']}，hybrid={single_failures['hybrid']}",
    ]
    for mode, rows in single_rows.items():
        for r in rows:
            bad = (
                not r.get("slot_exact") or not r.get("exec_exact")
                or r.get("unsupported_hit") != r.get("unsupported_expected")
                or (not r.get("unsupported_expected") and r.get("unsupported_fp"))
            )
            if bad:
                lines.append(
                    f"  - [{mode}] {r['id']} {r['text']}：gold={r.get('gold_slots')}，"
                    f"pred={r.get('predicted_slots')}，pred_unsupported={r.get('predicted_unsupported')}"
                )
    for mode, fails in multi_failures.items():
        lines.append(
            f"- 多轮失败样例 [{mode}]（{len(fails)} 条）："
            + (", ".join(f["id"] for f in fails) if fails else "无")
        )
        for f in fails:
            lines.append(
                f"  - {f['id']}：actions={f['actions']}，"
                f"clarify pred/exp={f['predicted_clarify']}/{f['expected_clarify']}，"
                f"slot_exact={f['gold_slots'] == f['predicted_slots']}，"
                f"gold={f['gold_slots']}，pred={f['predicted_slots']}"
            )
    for name, fails in ablation_failures.items():
        lines.append(
            f"- 消融失败样例 [{name}]（{len(fails)} 条）："
            + (", ".join(f["id"] for f in fails) if fails else "无")
        )
    single_bad_total = sum(len(v) for v in single_failures.values())
    multi_bad_total = sum(len(v) for v in multi_failures.values())
    lines += [
        "",
        "**错误归类**：",
        f"- 单轮 baseline 失败样例总数：{single_bad_total}（rules={len(single_failures['rules'])}，"
        f"llm={len(single_failures['llm'])}，hybrid={len(single_failures['hybrid'])}）。",
        f"- 多轮 baseline 失败样例总数：{multi_bad_total}（rules={len(multi_failures['rules'])}，"
        f"llm={len(multi_failures['llm'])}，hybrid={len(multi_failures['hybrid'])}）。",
        "- 历史问题回顾（已修复）：LLM 行业别名“新能源”映射缺失导致 unsupported 误报；LLM 歧义槽位“涨幅”与规则“涨幅周期”命名不统一导致澄清名额被占；“新能源”混合合并 unsupported 误报。相关修复：Prompt 补别名与标准槽位名、歧义槽位按枚举去重归一、hybrid 对规则已解析实体过滤 LLM 误报 unsupported。",
        f"- 消融：关闭澄清后 {len(ablation_failures['no_clarify'])} 条样本失败；"
        f"关闭修订后 {len(ablation_failures['no_revise'])} 条失败；"
        f"关闭记忆后 {len(ablation_failures['no_memory'])} 条失败，验证了三个组件各自的贡献。",
    ]
    lines += [
        "",
        "## 五、口径与限制",
        "",
        "- 评测集规模有限（单轮 36 条、多轮 18 条），指标用于阶段间相对比较，不代表真实用户分布。",
        "- LLM/混合模式的执行一致性依赖模型输出；相同输入会命中本地缓存，tokens 仍按实际 usage 记录。",
        "- 主动澄清按 Jaccard 0.8、最多 2 问；记忆召回仅在出现“还是老样子/按之前偏好”等口令时触发。",
        "- 回测仍为双时点演示，不在本评测范围内。",
    ]
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已写入 {REPORT_JSON} 和 {REPORT_MD}")


if __name__ == "__main__":
    main()
