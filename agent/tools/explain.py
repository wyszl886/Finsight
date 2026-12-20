"""入选解释：把每只股票的“命中条件、因子分解、风险”整理成结构化事实束。

所有数字直接取自工具结果，不经过 LLM。
"""
from __future__ import annotations

import pandas as pd

from .risk import risk_detail
from .screen import ScreenResult, evaluate_value

FACTOR_COLUMNS = [
    "sc_momentum", "sc_value", "sc_quality", "sc_growth", "sc_risk", "sc_technical",
]

KEY_METRICS = [
    "price", "total_mv_yi", "pe", "pb", "roe", "gross_margin",
    "ret_5_pct", "ret_60_pct", "vol_20_pct", "score", "score_pct",
]


def _num(value):
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def explain_stock(row: pd.Series, result: ScreenResult) -> dict:
    conditions = []
    for cond in result.applied_conditions:
        actual = row.get(cond.field)
        conditions.append({
            "text": cond.text or f"{cond.field} {cond.op} {cond.value}",
            "field": cond.field,
            "op": cond.op,
            "threshold": cond.value,
            "actual": _num(actual) if cond.field not in {"industry", "name", "risk_flags"} else actual,
            "passed": evaluate_value(actual, cond),
        })

    factors = {
        col: _num(row.get(col)) for col in FACTOR_COLUMNS if col in row.index
    }
    metrics = {
        col: _num(row.get(col)) for col in KEY_METRICS if col in row.index
    }

    return {
        "code": str(row.name),
        "name": str(row.get("name", "")),
        "industry": str(row.get("industry", "")),
        "conditions": conditions,
        "factors": factors,
        "metrics": metrics,
        "risk": risk_detail(row),
    }


def explain_candidates(result: ScreenResult, top: int | None = None) -> list[dict]:
    rows = result.table.head(top) if top is not None else result.table
    return [explain_stock(row, result) for _, row in rows.iterrows()]


__all__ = ["FACTOR_COLUMNS", "KEY_METRICS", "explain_stock", "explain_candidates"]
