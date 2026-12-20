"""模板式自然语言生成（NLG）。

原则：
- 所有数字（命中数、展示数、候选池数量等）只来自工具/筛选结果；
- 模板只负责把结构化策略与统计结果转成稳定的中文说明，不做自由发挥；
- 界面摘要、候选区标题与单测共用同一套渲染函数，保证文案与数据一致。
"""
from __future__ import annotations

from typing import Any

from .industry import display_industry

ACTION_LABELS: dict[str, str] = {
    "new": "新查询",
    "revise": "增量修订",
    "answer": "澄清回答",
    "recall": "偏好召回",
    "guidance": "引导",
    "undo": "撤销",
}

SORT_LABELS: dict[str, str] = {
    "score": "综合得分",
    "score_pct": "得分百分位",
    "pe": "市盈率",
    "pb": "市净率",
    "roe": "ROE",
    "gross_margin": "毛利率",
    "profit_yoy": "净利润同比",
    "revenue_yoy": "营收同比",
    "total_mv_yi": "总市值",
    "price": "股价",
    "amount_yi": "成交额",
    "turnover_20": "换手率",
    "pct_chg": "当日涨跌幅",
    "ret_5_pct": "5日涨幅",
    "ret_60_pct": "60日涨幅",
    "vol_20_pct": "20日波动率",
    "listed_days": "上市天数",
}

OP_SYMBOLS: dict[str, str] = {
    "lte": "≤", "lt": "<", "gte": "≥", "gt": ">", "eq": "=", "neq": "≠",
}


def _field_value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def format_condition(cond: Any) -> str:
    """把一个条件渲染成中文说明；优先使用条件自带的 text。"""
    text = _field_value(cond, "text", "")
    if text:
        return str(text)
    field = str(_field_value(cond, "field", ""))
    op = str(_field_value(cond, "op", ""))
    value = _field_value(cond, "value")
    label = SORT_LABELS.get(field, field)
    if op == "between" and isinstance(value, (list, tuple)) and len(value) == 2:
        return f"{label} {value[0]:g}–{value[1]:g}"
    if op in {"in", "not_in"} and isinstance(value, (list, tuple)):
        return f"{label} {'属于' if op == 'in' else '不属于'} {', '.join(str(x) for x in value)}"
    symbol = OP_SYMBOLS.get(op, op)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{label} {symbol} {float(value):g}"
    return f"{label} {symbol} {value}"


def render_conditions(strategy: Any) -> list[str]:
    conditions = _field_value(strategy, "conditions", []) or []
    return [format_condition(c) for c in conditions]


def render_changes(changes: list[str]) -> str:
    return "；".join(str(x) for x in (changes or []) if str(x).strip())


def describe_sort(strategy: Any) -> str:
    ranking = _field_value(strategy, "ranking")
    if ranking is None:
        return "综合得分降序"
    by = _field_value(ranking, "by", "score")
    order = _field_value(ranking, "order", "desc")
    label = SORT_LABELS.get(str(by), str(by))
    return f"{label}{'降序' if order == 'desc' else '升序'}"


def result_count(res: Any) -> int:
    matched = getattr(res, "n_matched", None)
    if matched is None:
        matched = getattr(res, "n_after_conditions", getattr(res, "n_returned", 0))
    return int(matched)


def render_industry_summary(strategy: Any, res: Any) -> str:
    universe = _field_value(strategy, "universe")
    industries = list(_field_value(universe, "industries", []) or [])
    if not industries:
        return ""
    names = "、".join(display_industry(x) for x in industries)
    return (
        f"**行业筛选：** {names} ｜ 共命中 {result_count(res)} 只，"
        f"展示前 {getattr(res, 'n_returned', 0)} 只"
    )


def render_result_line(strategy: Any, res: Any) -> str:
    matched = result_count(res)
    returned = getattr(res, "n_returned", 0)
    date = getattr(res, "data_date", "") or ""
    tail = f"；数据截至 {date}" if date else ""
    return (
        f"**结果：** 候选池 {getattr(res, 'n_universe', 0)} → "
        f"条件后 {getattr(res, 'n_after_conditions', 0)} → "
        f"命中 {matched} 只，展示 {returned} 只"
        f"（排序：{describe_sort(strategy)}{tail}）"
    )


def build_summary(outcome: Any, res: Any) -> str:
    """把一轮对话结果渲染为聊天区摘要（数字全部来自筛选结果）。"""
    result = outcome.result
    strategy = outcome.strategy
    lines: list[str] = []
    action = ACTION_LABELS.get(outcome.action, outcome.action)
    lines.append(f"**动作：** {action} ｜ **解析方式：** {result.source}")
    if outcome.changes:
        lines.append("**本次变更：** " + render_changes(outcome.changes))
    if result.recognized and outcome.action != "revise":
        lines.append("**识别：** " + "；".join(result.recognized))
    if result.unsupported:
        lines.append("**不支持：** " + "；".join(result.unsupported))
    if result.notes and outcome.action != "revise":
        lines.append("**说明：** " + "；".join(result.notes))
    industry_line = render_industry_summary(strategy, res)
    if industry_line:
        lines.append(industry_line)
    lines.append(render_result_line(strategy, res))
    return "\n\n".join(lines)


def render_candidate_caption(res: Any, strategy: Any) -> str:
    matched = result_count(res)
    returned = getattr(res, "n_returned", 0)
    return f"共命中 {matched} 只，当前展示前 {returned} 只，排序：{describe_sort(strategy)}"


__all__ = [
    "ACTION_LABELS", "OP_SYMBOLS", "SORT_LABELS", "build_summary",
    "describe_sort", "format_condition", "render_candidate_caption",
    "render_changes", "render_conditions", "render_industry_summary",
    "render_result_line", "result_count",
]
