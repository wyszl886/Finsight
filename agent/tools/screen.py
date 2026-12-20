"""筛选工具：在 3931×53 的截面表上执行策略 DSL。

执行顺序：
    候选池（板块/行业/ST）→ 条件（含隐式 PE>0）→ 风险过滤 → 个人约束 → 排序 → 截断

所有条件都是 AND；缺失值一律视为不满足。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .. import data_store
from ..schema import CATEGORICAL_FIELDS, Condition, Strategy

BOARD_PREFIXES: dict[str, tuple[str, ...]] = {
    "main": ("600", "601", "603", "605", "000", "001", "002", "003"),
    "gem": ("300", "301", "302"),
    "star": ("688", "689"),
}
BJ_PREFIXES = ("4", "8", "92")


def _data_version() -> str:
    pointer = data_store.load_pointer()
    if pointer:
        return f"{pointer.get('snapshot')}:{pointer.get('activated_at')}"
    return "fallback"


@lru_cache(maxsize=2)
def _load_scan_versioned(version: str) -> pd.DataFrame:
    df, _ = data_store.load_current_snapshot()
    return df


@lru_cache(maxsize=2)
def _data_meta_versioned(version: str) -> dict:
    _, meta = data_store.load_current_snapshot()
    return meta


def load_scan() -> pd.DataFrame:
    """加载当前快照；指针切换后自动加载新快照，索引统一为 6 位字符串代码。"""
    return _load_scan_versioned(_data_version())


def data_meta() -> dict:
    return _data_meta_versioned(_data_version())


def clear_cache() -> None:
    """手动清掉内存中的旧数据（切换快照后也可依赖版本号自动失效）。"""
    _load_scan_versioned.cache_clear()
    _data_meta_versioned.cache_clear()


def _missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return value is None


def _normalize_codes(codes: list[Any]) -> set[str]:
    out = set()
    for code in codes:
        s = str(code).strip()
        if s.isdigit():
            s = s.zfill(6)
        out.add(s)
    return out


def evaluate_value(value: Any, cond: Condition) -> bool:
    """判断单个值是否满足条件，供解释层复用。"""
    if _missing(value):
        return False

    if cond.field in CATEGORICAL_FIELDS:
        s = str(value)
        if cond.op == "eq":
            return s == cond.value
        if cond.op == "neq":
            return s != cond.value
        if cond.op == "in":
            return s in cond.value
        if cond.op == "not_in":
            return s not in cond.value
        if cond.op == "contains":
            return cond.value in s
        return False

    try:
        v = float(value)
    except (TypeError, ValueError):
        return False

    if cond.op == "eq":
        return math.isclose(v, float(cond.value), rel_tol=1e-9, abs_tol=1e-9)
    if cond.op == "neq":
        return not math.isclose(v, float(cond.value), rel_tol=1e-9, abs_tol=1e-9)
    if cond.op == "gt":
        return v > float(cond.value)
    if cond.op == "gte":
        return v >= float(cond.value)
    if cond.op == "lt":
        return v < float(cond.value)
    if cond.op == "lte":
        return v <= float(cond.value)
    if cond.op == "between":
        return float(cond.value[0]) <= v <= float(cond.value[1])
    if cond.op == "in":
        return any(math.isclose(v, float(x), rel_tol=1e-9, abs_tol=1e-9) for x in cond.value)
    if cond.op == "not_in":
        return not any(math.isclose(v, float(x), rel_tol=1e-9, abs_tol=1e-9) for x in cond.value)
    return False


def condition_mask(df: pd.DataFrame, cond: Condition) -> pd.Series:
    """向量化执行单个条件；NaN 不满足任何条件。"""
    field = cond.field

    if field in CATEGORICAL_FIELDS:
        raw = df[field]
        s = raw.astype(str)
        valid = raw.notna()
        if cond.op == "eq":
            m = s == cond.value
        elif cond.op == "neq":
            m = s != cond.value
        elif cond.op == "in":
            m = s.isin(cond.value)
        elif cond.op == "not_in":
            m = ~s.isin(cond.value)
        elif cond.op == "contains":
            m = s.str.contains(str(cond.value), regex=False, na=False)
        else:  # schema 已拦截
            raise ValueError(f"不支持的运算符: {cond.op}")
        return valid & m

    s = pd.to_numeric(df[field], errors="coerce").astype("float64")
    valid = s.notna()

    if cond.op == "eq":
        m = np.isclose(s, float(cond.value), rtol=1e-9, atol=1e-9)
    elif cond.op == "neq":
        m = ~np.isclose(s, float(cond.value), rtol=1e-9, atol=1e-9)
    elif cond.op == "gt":
        m = s > float(cond.value)
    elif cond.op == "gte":
        m = s >= float(cond.value)
    elif cond.op == "lt":
        m = s < float(cond.value)
    elif cond.op == "lte":
        m = s <= float(cond.value)
    elif cond.op == "between":
        m = s.between(float(cond.value[0]), float(cond.value[1]), inclusive="both")
    elif cond.op == "in":
        m = s.isin([float(x) for x in cond.value])
    elif cond.op == "not_in":
        m = ~s.isin([float(x) for x in cond.value])
    else:
        raise ValueError(f"不支持的运算符: {cond.op}")
    return pd.Series(m, index=df.index) & valid


def _ensures_positive_pe(cond: Condition) -> bool:
    if cond.field != "pe":
        return False
    if cond.op == "gt":
        return float(cond.value) >= 0
    if cond.op == "gte":
        return float(cond.value) > 0
    if cond.op == "between":
        return float(cond.value[0]) > 0
    if cond.op == "in":
        return all(float(x) > 0 for x in cond.value)
    return False


def _needs_positive_pe(strategy: Strategy) -> bool:
    pe_conditions = [c for c in strategy.conditions if c.field == "pe"]
    rank_by_pe = strategy.ranking is not None and strategy.ranking.by == "pe"
    if not pe_conditions and not rank_by_pe:
        return False
    return not any(_ensures_positive_pe(c) for c in pe_conditions)


@dataclass
class ScreenResult:
    strategy: Strategy
    table: pd.DataFrame
    applied_conditions: list[Condition]
    condition_stats: list[dict] = field(default_factory=list)
    n_universe: int = 0
    n_after_conditions: int = 0
    n_matched: int = 0
    notes: list[str] = field(default_factory=list)
    data_date: str = ""

    @property
    def n_returned(self) -> int:
        return len(self.table)

    def summary(self) -> dict:
        return {
            "data_date": self.data_date,
            "n_universe": self.n_universe,
            "n_after_conditions": self.n_after_conditions,
            "n_matched": self.n_matched,
            "n_returned": self.n_returned,
            "condition_stats": self.condition_stats,
            "notes": self.notes,
        }


def screen(
    strategy: Strategy | dict,
    df: pd.DataFrame | None = None,
    trade_date: str | None = None,
) -> ScreenResult:
    """执行策略，返回候选集与每一步的筛选统计。

    可选传入 df / trade_date 以在指定快照上执行（价量回测会在基线快照上调用）；
    不传时使用 data/current.json 指向的当前快照。
    """
    if isinstance(strategy, dict):
        strategy = Strategy.model_validate(strategy)

    if df is None:
        df = load_scan()
        meta = data_meta()
        data_date = str(meta.get("trade_date", ""))
    else:
        data_date = str(trade_date or "")
    notes: list[str] = []

    # 1) 候选池
    codes = df.index.astype(str)
    prefixes = tuple(
        p for board in strategy.universe.boards for p in BOARD_PREFIXES.get(board, ())
    )
    universe_mask = codes.str[:3].isin(prefixes)

    if strategy.universe.exclude_bj:
        universe_mask &= ~codes.str.startswith(BJ_PREFIXES)
    elif any(codes.str.startswith(BJ_PREFIXES)):
        notes.append("数据快照不含北交所，exclude_bj=false 实际无效")

    if strategy.universe.exclude_st:
        universe_mask &= ~df["name"].astype(str).str.contains("ST|退", case=False, regex=True, na=False)

    if strategy.universe.industries:
        known = set(df["industry"].dropna().astype(str).unique())
        unknown = [x for x in strategy.universe.industries if x not in known]
        if unknown:
            notes.append("行业名未匹配：" + "、".join(unknown) + "（当前为东财行业分类）")
        universe_mask &= df["industry"].isin(strategy.universe.industries)

    if strategy.universe.exclude_industries:
        universe_mask &= ~df["industry"].isin(strategy.universe.exclude_industries)

    n_universe = int(universe_mask.sum())

    # 2) 条件（隐式 PE>0 放最前）
    applied = list(strategy.conditions)
    if _needs_positive_pe(strategy):
        applied.insert(0, Condition(
            field="pe", op="gt", value=0, text="PE>0（自动排除亏损股）"
        ))
        notes.append("已自动加入 PE>0，避免把负 PE 的亏损股当成低估")

    current = universe_mask.copy()
    stats: list[dict] = []
    for cond in applied:
        before = int(current.sum())
        current &= condition_mask(df, cond)
        after = int(current.sum())
        stats.append({
            "text": cond.text or f"{cond.field} {cond.op} {cond.value}",
            "field": cond.field,
            "op": cond.op,
            "value": cond.value,
            "before": before,
            "after": after,
            "removed": before - after,
        })

    n_after_conditions = int(current.sum())

    # 3) 风险过滤
    before_risk = int(current.sum())
    if strategy.risk.exclude_high:
        current &= df["risk_high"].astype(int) <= strategy.risk.max_high
    if strategy.risk.exclude_medium:
        current &= df["risk_medium"].astype(int) == 0
    removed_risk = before_risk - int(current.sum())
    if removed_risk:
        notes.append(f"风险过滤剔除 {removed_risk} 只（risk_high>{strategy.risk.max_high}"
                     + ("，且排除中危" if strategy.risk.exclude_medium else "") + "）")
    if strategy.risk.exclude_high and not removed_risk:
        notes.append("风险过滤未剔除股票")

    # 4) 个人约束
    if strategy.constraints.max_price is not None:
        current &= pd.to_numeric(df["price"], errors="coerce") <= strategy.constraints.max_price
    if strategy.constraints.min_amount_yi is not None:
        current &= pd.to_numeric(df["amount_yi"], errors="coerce") >= strategy.constraints.min_amount_yi
    if strategy.constraints.holdings_exclude:
        excluded = _normalize_codes(strategy.constraints.holdings_exclude)
        current &= ~df.index.isin(excluded)
    if strategy.constraints.budget is not None:
        notes.append("预算约束将在解释层换算手数，本阶段不参与筛选")

    # 5) 排序与截断
    n_matched = int(current.sum())
    table = df.loc[current].copy()
    if strategy.ranking is not None:
        by, ascending = strategy.ranking.by, strategy.ranking.order == "asc"
    else:
        by, ascending = "score", False
    if by in table.columns:
        table = table.sort_values(by, ascending=ascending, na_position="last", kind="mergesort")
    table = table.head(strategy.limit)

    notes.append("候选池为 3931 只，已剔除 ST/退市、北交所、停牌与低流动性（5573→3931）")
    notes.append("风险规则将缺失数据视为未触发，risk_high=0 只表示未触发高危规则")
    if n_after_conditions == 0:
        notes.append("无股票满足全部条件，建议放宽条件或发起澄清")

    return ScreenResult(
        strategy=strategy,
        table=table,
        applied_conditions=applied,
        condition_stats=stats,
        n_universe=n_universe,
        n_after_conditions=n_after_conditions,
        n_matched=n_matched,
        notes=notes,
        data_date=data_date,
    )


__all__ = [
    "BOARD_PREFIXES", "ScreenResult", "clear_cache", "condition_mask", "data_meta",
    "evaluate_value", "load_scan", "screen",
]
