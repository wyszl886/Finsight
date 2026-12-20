"""语策 Streamlit 界面（阶段 4）：解析 → 澄清/修订 → 策略卡 → 股票表 → 命中解释。

启动：
    streamlit run agent/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from agent.auto_update import ensure_fresh_data, get_status
from agent.dialogue.manager import DialogueManager, TurnOutcome
from agent.dialogue.revise import llm_revise
from agent.llm.client import clear_api_key, get_api_key, mask_api_key, save_api_key
from agent.nlu.hybrid import parse_hybrid
from agent.nlu.llm_parser import reset_llm_parser
from agent.nlu.nlg import (
    ACTION_LABELS,
    build_summary,
    render_candidate_caption,
)
from agent.nlu.rules import parse as parse_rules
from agent.store.memory import MemoryStore
from agent.tools.backtest import DEFAULT_BASE_DATE, DEFAULT_END_DATE, backtest
from agent.tools.explain import explain_stock
from agent.tools.risk import risk_label, rule_table
from agent.tools.screen import screen

st.set_page_config(page_title="语策 · 自然语言选股", page_icon="📈", layout="wide")

EXAMPLES = [
    "市盈率低于30，找5只",
    "银行",
    "汽车，按60日涨幅排序，找5只",
    "我只有5000块，想找几只便宜又稳的股票",
]


def _init_state() -> None:
    if "manager" not in st.session_state:
        st.session_state.manager = DialogueManager(memory=MemoryStore())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "booted" not in st.session_state:
        st.session_state.boot_status = ensure_fresh_data()
        st.session_state.booted = True
    for key in [
        "last_text", "processed_text", "processed_mode",
        "last_result", "last_screen", "last_outcome", "last_backtest",
    ]:
        if key not in st.session_state:
            st.session_state[key] = None


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _parse_fn(mode: str):
    if mode == "rules":
        return parse_rules
    return lambda text: parse_hybrid(text, mode=mode)


def _revision_fn(mode: str):
    if mode == "rules":
        return None
    return lambda prev, text: llm_revise(prev, text)


def render_clarifications(outcome: TurnOutcome) -> None:
    """展示待澄清问题；提交后把选择合并进当前策略。"""
    if not outcome.questions:
        return
    manager: DialogueManager = st.session_state.manager
    st.info("这句话存在歧义，下面按默认值先给出了结果。选择后会立即重新筛选：")
    choices: dict[str, str] = {}
    for q in outcome.questions:
        keys = [o.key for o in q.options]
        labels = {o.key: f"{o.label}（{o.n_results} 只）" for o in q.options}
        default_idx = keys.index(q.default_key) if q.default_key in keys else 0
        choice = st.radio(
            q.question,
            options=keys,
            index=default_idx,
            format_func=lambda k, labels=labels: labels[k],
            key=f"clarify_{manager.turn}_{q.slot}_{q.type}",
        )
        st.caption(
            f"两种解释结果集 Jaccard = {q.jaccard:.2f}（影响度 {q.impact:.2f}，越小差异越大）"
        )
        choices[q.slot] = choice
    if st.button("应用选择", key="apply_clarify", type="primary"):
        new_outcome = manager.answer_questions(choices)
        if new_outcome is not None:
            res = screen(new_outcome.strategy)
            st.session_state.last_outcome = new_outcome
            st.session_state.last_result = new_outcome.result
            st.session_state.last_screen = res
            st.session_state.last_backtest = None
            st.session_state.messages.append({
                "role": "assistant",
                "content": build_summary(new_outcome, res),
            })
            st.rerun()


def render_backtest(bt) -> None:
    if not bt.eligible:
        st.warning("该策略不适合价量回测：" + "；".join(bt.reasons))
        return
    st.caption(
        f"区间：{bt.base_date} → {bt.end_date}；入选 {bt.n_selected} 只，"
        f"可计算收益 {bt.n_evaluated} 只，缺少期末价格 {bt.n_missing_price} 只（已剔除）"
    )
    if bt.avg_return_pct is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("组合等权收益", f"{bt.avg_return_pct:+.2f}%")
        c2.metric(
            "基准等权收益",
            f"{bt.benchmark_return_pct:+.2f}%" if bt.benchmark_return_pct is not None else "—",
        )
        c3.metric(
            "超额收益",
            f"{bt.excess_return_pct:+.2f}%" if bt.excess_return_pct is not None else "—",
        )
        c4.metric("胜率", f"{bt.win_rate * 100:.1f}%" if bt.win_rate is not None else "—")
        st.caption(
            f"组合中位数 {bt.median_return_pct:+.2f}%；最差个股 {bt.worst_return_pct:+.2f}%；"
            f"下跌占比 {bt.downside_ratio * 100:.1f}%"
            + (
                f"；基准下跌占比 {bt.benchmark_downside_ratio * 100:.1f}%"
                if bt.benchmark_downside_ratio is not None else ""
            )
        )
    else:
        st.info("没有可计算区间收益的样本。")
    st.caption("回撤：" + bt.drawdown_note)
    if bt.rows:
        st.dataframe(pd.DataFrame(bt.rows), hide_index=True, use_container_width=True)
    with st.expander("回测口径与风险提示", expanded=False):
        for item in bt.caveats:
            st.markdown(f"- {item}")


def render_result(result, res, outcome: TurnOutcome | None = None) -> None:
    if result.unsupported:
        st.warning("当前数据不支持：" + "；".join(result.unsupported))

    if outcome is not None and outcome.changes:
        with st.expander("本次变更（上一版 → 当前版）", expanded=True):
            for item in outcome.changes:
                st.markdown(f"- {item}")

    if result.ambiguities:
        with st.expander("歧义与默认处理", expanded=False):
            st.json(result.ambiguities)
    if outcome is not None and outcome.skipped:
        with st.expander("未追问的歧义（影响度不足）", expanded=False):
            st.json(outcome.skipped)

    with st.expander("策略 JSON（可编辑的中间表示）", expanded=False):
        st.json(result.strategy.model_dump())

    st.subheader("筛选过程")
    if res.condition_stats:
        stats = pd.DataFrame(res.condition_stats)[["text", "before", "after", "removed"]]
        stats.columns = ["条件", "条件前", "条件后", "剔除"]
        st.dataframe(stats, hide_index=True, use_container_width=True)
    for note in res.notes:
        st.caption("· " + note)

    st.subheader(f"候选股票（{res.n_returned} 只）")
    st.caption(render_candidate_caption(res, result.strategy))
    if res.n_returned == 0:
        st.info("没有满足全部条件的股票，可以放宽条件或换个说法。")
        return

    show = res.table.copy()
    show.insert(0, "代码", show.index.astype(str))
    show["风险"] = [risk_label(row) for _, row in show.iterrows()]
    cols = ["代码", "name", "industry", "price", "pe", "roe",
            "total_mv_yi", "ret_60_pct", "风险", "score"]
    show = show[[c for c in cols if c in show.columns]]
    show.columns = ["代码", "名称", "行业", "股价", "市盈率", "ROE%",
                    "总市值(亿)", "60日涨幅%", "风险", "得分"][:len(show.columns)]
    st.dataframe(show, hide_index=True, use_container_width=True)

    st.subheader("入选解释")
    options = [f"{code} {row['name']}" for code, row in res.table.iterrows()]
    selected = st.selectbox("选择一只股票查看命中的条件、因子与风险", options)
    code = selected.split()[0]
    row = res.table.loc[code]
    detail = explain_stock(row, res)

    m = detail["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("股价", _fmt(m.get("price")))
    c2.metric("市盈率", _fmt(m.get("pe")))
    c3.metric("ROE%", _fmt(m.get("roe")))
    c4.metric("总市值(亿)", _fmt(m.get("total_mv_yi"), 1))

    cond_df = pd.DataFrame(detail["conditions"])
    if not cond_df.empty:
        cond_df = cond_df[["text", "actual", "threshold", "passed"]]
        cond_df.columns = ["条件", "实际值", "阈值", "是否命中"]
        st.dataframe(cond_df, hide_index=True, use_container_width=True)

    st.write("因子分解：", detail["factors"])

    if detail["risk"]["risk_high"] > 0:
        st.error("风险：" + detail["risk"]["statement"])
    else:
        st.info("风险：" + detail["risk"]["statement"])

    st.divider()
    st.subheader("价量回测（演示）")
    st.caption(
        f"两时点验证：{DEFAULT_BASE_DATE} 按当前策略选股 → {DEFAULT_END_DATE} 计算区间收益。"
        "仅支持价量/动量类策略，财务、质量、风险类条件会被拒绝。"
    )
    if st.button("运行价量回测", key="run_backtest"):
        try:
            st.session_state.last_backtest = backtest(result.strategy)
        except Exception as exc:  # noqa: BLE001
            st.session_state.last_backtest = None
            st.error(f"回测失败：{type(exc).__name__}: {exc}")
    bt = st.session_state.get("last_backtest")
    if bt is not None:
        render_backtest(bt)


def _load_into_ui(manager: DialogueManager, session_id: str) -> bool:
    """把历史会话恢复到当前界面（对话记录 + 最近一次筛选结果）。"""
    if not manager.load_session(session_id):
        return False
    messages: list[dict] = []
    last_outcome: TurnOutcome | None = None
    last_res = None
    for turn in manager.history:
        outcome = TurnOutcome(
            result=turn.result,
            action=turn.action,
            changes=turn.changes,
            questions=[],
        )
        try:
            res = screen(turn.strategy)
        except Exception:  # noqa: BLE001
            res = None
        messages.append({"role": "user", "content": turn.text})
        if res is not None:
            messages.append({"role": "assistant", "content": build_summary(outcome, res)})
        else:
            action = ACTION_LABELS.get(turn.action, turn.action)
            messages.append({"role": "assistant", "content": f"**动作：** {action}（历史策略已恢复）"})
        last_outcome = outcome
        last_res = res
    st.session_state.messages = messages
    st.session_state.last_outcome = last_outcome
    st.session_state.last_result = last_outcome.result if last_outcome else None
    st.session_state.last_screen = last_res
    st.session_state.last_text = None
    st.session_state.processed_text = None
    st.session_state.last_backtest = None
    return True


def main() -> None:
    _init_state()
    status = get_status()
    manager: DialogueManager = st.session_state.manager

    with st.sidebar:
        st.header("解析方式")
        mode = st.radio(
            "选择解析器",
            ["hybrid", "rules", "llm"],
            format_func={"hybrid": "混合（LLM + 规则）", "rules": "仅规则（离线）",
                         "llm": "仅 LLM"}.get,
            index=0,
        )
        st.checkbox(
            "主动澄清（按影响度追问）",
            value=manager.enable_clarify,
            key="enable_clarify",
            on_change=lambda: setattr(
                st.session_state.manager, "enable_clarify", st.session_state.enable_clarify
            ),
        )
        if mode != "rules":
            if get_api_key():
                st.caption(f"API Key：已配置（{mask_api_key()}）")
            else:
                st.warning("未配置 DeepSeek API Key：混合模式会回落到规则解析，"
                           "仅 LLM 模式会失败。请在下方填写，或改用“仅规则”。")
        with st.expander("API Key 设置", expanded=not bool(get_api_key())):
            st.caption(f"当前：{mask_api_key()}")
            new_key = st.text_input(
                "DeepSeek API Key",
                type="password",
                placeholder="sk-...",
                key="api_key_input",
                help="保存后写入项目根目录 .env（已在 .gitignore 中排除），立即生效。",
            )
            c1, c2 = st.columns(2)
            if c1.button("保存 Key", use_container_width=True, key="save_api_key"):
                try:
                    save_api_key(new_key)
                    reset_llm_parser()
                    st.toast("API Key 已保存")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
            if c2.button("清除 Key", use_container_width=True, key="clear_api_key",
                         disabled=not bool(get_api_key())):
                clear_api_key()
                reset_llm_parser()
                st.toast("API Key 已清除")
                st.rerun()
        st.divider()
        st.header("对话")
        if st.button("撤销上一步", use_container_width=True, key="undo_turn",
                     disabled=not manager.can_undo):
            turn = manager.undo()
            if turn is not None:
                outcome = TurnOutcome(
                    result=turn.result,
                    action="undo",
                    changes=["已撤销到上一版策略"],
                    questions=[],
                )
                res = screen(outcome.strategy)
                st.session_state.last_outcome = outcome
                st.session_state.last_result = outcome.result
                st.session_state.last_screen = res
                st.session_state.last_text = None
                st.session_state.processed_text = None
                st.session_state.last_backtest = None
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": build_summary(outcome, res),
                })
                st.rerun()
        if st.button("新开对话", use_container_width=True, key="new_session"):
            manager.start_new_session()
            st.session_state.messages = []
            st.session_state.last_text = None
            st.session_state.processed_text = None
            st.session_state.last_result = None
            st.session_state.last_screen = None
            st.session_state.last_outcome = None
            st.session_state.last_backtest = None
            st.toast("已新开对话，旧对话保留在历史中")
            st.rerun()
        mem = getattr(manager, "memory", None)
        sessions = mem.list_sessions(limit=20) if mem is not None else []
        current_title = next(
            (s["title"] for s in sessions if s["session_id"] == manager.session_id), None
        )
        st.caption(f"当前会话：{current_title or '新对话（尚未发送消息）'}")
        with st.expander(f"历史对话（{len(sessions)}）", expanded=False):
            if not sessions:
                st.caption("暂无历史对话")
            else:
                for item in sessions:
                    active = item["session_id"] == manager.session_id
                    updated = str(item.get("updated_at", ""))[:16].replace("T", " ")
                    st.markdown(f"{'🟢 ' if active else ''}**{item['title']}**")
                    st.caption(
                        f"{item['n_turns']} 轮 · {updated} · 最近：{str(item.get('last_text', ''))[:24]}"
                    )
                    if st.button(
                        "当前对话" if active else "继续此对话",
                        key=f"hist_{item['session_id']}",
                        disabled=active,
                        use_container_width=True,
                    ):
                        if _load_into_ui(manager, item["session_id"]):
                            st.rerun()
        with st.expander("记忆与偏好", expanded=False):
            if mem is None:
                st.caption("未启用本地记忆")
            else:
                pref_lines = mem.format_preferences()
                if pref_lines:
                    for line in pref_lines:
                        st.markdown(f"- {line}")
                else:
                    st.caption("暂无偏好记忆：会从预算、风险偏好、排除行业、持仓中自动沉淀")
                st.caption(f"已持久化对话轮次：{mem.count_turns()}（历史对话保留在本地 SQLite）")
                st.caption("新会话说“还是老样子 / 按之前偏好”即可召回")
                if st.button("清空全部记忆（含历史对话）", use_container_width=True, key="clear_memory"):
                    mem.clear_all()
                    manager.start_new_session()
                    st.session_state.messages = []
                    st.session_state.last_text = None
                    st.session_state.processed_text = None
                    st.session_state.last_result = None
                    st.session_state.last_screen = None
                    st.session_state.last_outcome = None
                    st.session_state.last_backtest = None
                    st.toast("本地记忆与历史对话已清空")
                    st.rerun()
        if manager.current_strategy is not None:
            st.caption(
                f"当前策略：{len(manager.current_strategy.conditions)} 个条件，"
                f"返回 {manager.current_strategy.limit} 只，"
                f"排序 {manager.current_strategy.ranking.by if manager.current_strategy.ranking else 'score'}"
            )
        st.divider()
        st.header("数据状态")
        st.write(f"**快照交易日：** {status.get('current_trade_date') or '未知'}")
        if status.get("running"):
            st.info("后台更新中，当前沿用旧快照")
        elif status.get("stale"):
            st.warning(status.get("message", ""))
        else:
            st.success(status.get("message", ""))
        log_path = (status.get("state") or {}).get("log")
        if log_path:
            st.caption(f"日志：{Path(log_path).name}")
        if st.button("检查 / 触发更新", use_container_width=True):
            s = ensure_fresh_data()
            st.toast(f"更新状态：{s.get('action')}")
            st.rerun()
        st.divider()
        with st.expander("排雷规则（9 条）"):
            st.dataframe(rule_table(), hide_index=True, use_container_width=True)

    st.title("语策 · 说人话选股")
    st.caption("LLM 只做语义，计算交给工具。研究工具，不构成投资建议。")
    if status.get("stale") and not status.get("running"):
        st.warning(status.get("message", ""))

    st.write("试试这些说法：")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        if col.button(example, use_container_width=True):
            st.session_state.last_text = example

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("用一句话描述你的选股想法，例如：市盈率低于30，找5只")
    if prompt:
        st.session_state.last_text = prompt

    need_run = bool(st.session_state.last_text) and (
        st.session_state.processed_text != st.session_state.last_text
        or st.session_state.processed_mode != mode
        or (
            st.session_state.last_screen is not None
            and st.session_state.last_screen.data_date != (status.get("current_trade_date") or "")
        )
    )
    if need_run:
        text = st.session_state.last_text
        outcome: TurnOutcome | None = None
        try:
            outcome = manager.handle_turn(
                text, parse_fn=_parse_fn(mode), revision_fn=_revision_fn(mode)
            )
        except Exception as exc:  # noqa: BLE001
            st.session_state.messages.append({"role": "user", "content": text})
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"解析失败：{type(exc).__name__}: {str(exc)[:200]}",
            })
            st.session_state.processed_text = text
            st.session_state.processed_mode = mode
            st.session_state.last_outcome = None
            st.session_state.last_result = None
            st.session_state.last_screen = None
            st.session_state.last_backtest = None
            with st.chat_message("user"):
                st.markdown(text)
            with st.chat_message("assistant"):
                st.error(f"解析失败：{type(exc).__name__}: {str(exc)[:200]}")
        if outcome is not None and outcome.action == "guidance":
            summary = (
                outcome.result.notes[0]
                if outcome.result.notes
                else "没有识别到明确的筛选条件，请说明想筛选的指标、行业或排序。"
            )
            st.session_state.messages.append({"role": "user", "content": text})
            st.session_state.messages.append({"role": "assistant", "content": summary})
            st.session_state.processed_text = text
            st.session_state.processed_mode = mode
            # 引导不改变当前策略与上一次有效结果；只更新 last_outcome 以收起旧澄清问题
            st.session_state.last_outcome = outcome
            with st.chat_message("user"):
                st.markdown(text)
            with st.chat_message("assistant"):
                st.markdown(summary)
        elif outcome is not None:
            res = screen(outcome.strategy)
            summary = build_summary(outcome, res)
            st.session_state.messages.append({"role": "user", "content": text})
            st.session_state.messages.append({"role": "assistant", "content": summary})
            st.session_state.processed_text = text
            st.session_state.processed_mode = mode
            st.session_state.last_outcome = outcome
            st.session_state.last_result = outcome.result
            st.session_state.last_screen = res
            st.session_state.last_backtest = None
            with st.chat_message("user"):
                st.markdown(text)
            with st.chat_message("assistant"):
                st.markdown(summary)

    outcome = st.session_state.last_outcome
    if outcome is not None and outcome.questions:
        render_clarifications(outcome)

    if st.session_state.last_result is not None and st.session_state.last_screen is not None:
        render_result(
            st.session_state.last_result,
            st.session_state.last_screen,
            outcome,
        )


if __name__ == "__main__":
    main()
