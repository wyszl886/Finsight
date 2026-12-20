"""阶段 5：价量回测（双快照验证，可选的演示功能）。

数据限制：
- 当前只随包附带两个时点快照：基线 2026-10-09 与当前 2026-12-14，没有日频价格序列；
- 因此这里做的是“两时点、单区间”的简单验证：在基线快照上按策略选股，
  用期末快照价格计算区间收益，并与全候选池等权基准对比；
- 只允许价量/动量类字段（以及行业/板块范围），拒绝财务/质量/风险类条件，
  避免用“当时尚未公布”的财报数据产生前视偏差；
- 没有日频净值路径，无法计算真实最大回撤，用最差个股收益与下跌占比作为风险参考。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .. import data_store
from ..schema import CATEGORICAL_FIELDS, Strategy
from .screen import screen

DEFAULT_BASE_DATE = "2026-10-09"
DEFAULT_END_DATE = "2026-12-14"

# 只允许价量/市值/行业板块等“市场可见”字段
PRICE_VOLUME_FIELDS: set[str] = {
    "price", "pct_chg", "amount_yi", "total_mv_yi",
    "ret_5_pct", "ret_60_pct", "vol_20_pct", "turnover_20",
}

CAVEATS = [
    "仅使用两个快照（基线 2026-10-09 → 当前 2026-12-14）构成一个区间，样本期短，结果仅用于演示。",
    "价格取自两期快照的 price 字段，未做跨期复权校验，分红/送转可能造成误差。",
    "仅统计期末仍在候选池的股票，期间退市或缺失的股票被剔除，存在幸存者偏差。",
    "只保留价量/动量类条件；财务、质量、风险类条件有前视偏差，已拒绝参与回测。",
    "不构成投资建议或收益承诺。",
]

DRAWDOWN_NOTE = (
    "仅有两个时点快照，没有日频净值路径，无法计算组合最大回撤；"
    "以下提供区间最差个股收益与下跌占比作为风险参考。"
)


@dataclass
class BacktestResult:
    eligible: bool
    reasons: list[str]
    strategy: Strategy
    base_date: str = DEFAULT_BASE_DATE
    end_date: str = DEFAULT_END_DATE
    n_selected: int = 0
    n_evaluated: int = 0
    n_missing_price: int = 0
    avg_return_pct: float | None = None
    median_return_pct: float | None = None
    win_rate: float | None = None
    worst_return_pct: float | None = None
    best_return_pct: float | None = None
    downside_ratio: float | None = None
    benchmark_return_pct: float | None = None
    benchmark_median_return_pct: float | None = None
    benchmark_downside_ratio: float | None = None
    excess_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    drawdown_note: str = DRAWDOWN_NOTE
    rows: list[dict[str, Any]] = field(default_factory=list)
    caveats: list[str] = field(default_factory=lambda: list(CAVEATS))

    def to_dict(self) -> dict[str, Any]:
        data = {
            "eligible": self.eligible,
            "reasons": self.reasons,
            "base_date": self.base_date,
            "end_date": self.end_date,
            "n_selected": self.n_selected,
            "n_evaluated": self.n_evaluated,
            "n_missing_price": self.n_missing_price,
            "avg_return_pct": self.avg_return_pct,
            "median_return_pct": self.median_return_pct,
            "win_rate": self.win_rate,
            "worst_return_pct": self.worst_return_pct,
            "best_return_pct": self.best_return_pct,
            "downside_ratio": self.downside_ratio,
            "benchmark_return_pct": self.benchmark_return_pct,
            "benchmark_median_return_pct": self.benchmark_median_return_pct,
            "benchmark_downside_ratio": self.benchmark_downside_ratio,
            "excess_return_pct": self.excess_return_pct,
            "max_drawdown_pct": self.max_drawdown_pct,
            "drawdown_note": self.drawdown_note,
            "rows": self.rows,
            "caveats": self.caveats,
            "strategy": self.strategy.model_dump(),
        }
        return data


def validate_price_volume_strategy(strategy: Strategy) -> tuple[bool, list[str]]:
    """检查策略是否只包含可回测的价量/市场类字段。"""
    reasons: list[str] = []
    allowed = PRICE_VOLUME_FIELDS | CATEGORICAL_FIELDS

    for cond in strategy.conditions:
        if cond.field not in allowed:
            reasons.append(
                f"条件字段 {cond.field} 属于财务/质量/因子类数据，存在前视偏差，不能用于价量回测"
            )

    if strategy.ranking is None:
        reasons.append("缺少价量排序字段（默认综合得分含财务因子），请明确指定如“按60日涨幅排序”")
    elif strategy.ranking.by not in PRICE_VOLUME_FIELDS:
        reasons.append(
            f"排序字段 {strategy.ranking.by} 不是价量字段，请改用 ret_5_pct / ret_60_pct 等"
        )

    if strategy.risk.exclude_high or strategy.risk.exclude_medium:
        reasons.append("风险过滤依赖财务/公告数据，不参与价量回测")
    if strategy.risk.max_high > 0:
        reasons.append("max_high 风险约束不参与价量回测")

    return len(reasons) == 0, reasons


def load_snapshot(trade_date: str) -> pd.DataFrame:
    path = data_store.SNAPSHOTS_DIR / f"scan_{trade_date}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"找不到快照：{path}")
    df = pd.read_parquet(path)
    df.index = df.index.astype(str)
    return df


def _safe_round(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _period_return(base: pd.DataFrame, end: pd.DataFrame, codes) -> pd.Series:
    codes = list(codes)
    if not codes:
        return pd.Series(dtype="float64")
    base_price = pd.to_numeric(base.loc[codes, "price"], errors="coerce")
    end_price = pd.to_numeric(end.loc[codes, "price"], errors="coerce")
    ret = (end_price / base_price - 1.0) * 100.0
    ret = ret.where(base_price > 0)
    return ret.dropna()


def backtest(
    strategy: Strategy | dict,
    base_date: str = DEFAULT_BASE_DATE,
    end_date: str = DEFAULT_END_DATE,
    base_df: pd.DataFrame | None = None,
    end_df: pd.DataFrame | None = None,
) -> BacktestResult:
    """在基线快照上选股，用期末快照计算区间收益。"""
    if isinstance(strategy, dict):
        strategy = Strategy.model_validate(strategy)

    eligible, reasons = validate_price_volume_strategy(strategy)
    if not eligible:
        return BacktestResult(
            eligible=False,
            reasons=reasons,
            strategy=strategy,
            base_date=base_date,
            end_date=end_date,
        )

    base = base_df if base_df is not None else load_snapshot(base_date)
    end = end_df if end_df is not None else load_snapshot(end_date)
    base = base.copy()
    end = end.copy()
    base.index = base.index.astype(str)
    end.index = end.index.astype(str)

    res = screen(strategy, df=base, trade_date=base_date)
    selected_codes = [str(c) for c in res.table.index]
    n_selected = len(selected_codes)

    rows: list[dict[str, Any]] = []
    missing = 0
    for code in selected_codes:
        if code not in end.index:
            missing += 1
            continue
        base_price = pd.to_numeric(base.loc[code, "price"], errors="coerce")
        end_price = pd.to_numeric(end.loc[code, "price"], errors="coerce")
        if pd.isna(base_price) or pd.isna(end_price) or float(base_price) <= 0:
            missing += 1
            continue
        ret = (float(end_price) / float(base_price) - 1.0) * 100.0
        name = base.loc[code, "name"] if "name" in base.columns else ""
        rows.append({
            "code": code,
            "name": str(name),
            "buy_price": round(float(base_price), 2),
            "sell_price": round(float(end_price), 2),
            "return_pct": round(ret, 2),
        })

    returns = pd.Series([r["return_pct"] for r in rows], dtype="float64")
    avg = float(returns.mean()) if len(returns) else None
    median = float(returns.median()) if len(returns) else None
    win_rate = float((returns > 0).mean()) if len(returns) else None
    worst = float(returns.min()) if len(returns) else None
    best = float(returns.max()) if len(returns) else None
    downside = float((returns < 0).mean()) if len(returns) else None

    common = base.index.intersection(end.index)
    bench = _period_return(base, end, common)
    bench_avg = float(bench.mean()) if len(bench) else None
    bench_median = float(bench.median()) if len(bench) else None
    bench_down = float((bench < 0).mean()) if len(bench) else None
    excess = avg - bench_avg if (avg is not None and bench_avg is not None) else None

    return BacktestResult(
        eligible=True,
        reasons=[],
        strategy=strategy,
        base_date=base_date,
        end_date=end_date,
        n_selected=n_selected,
        n_evaluated=len(rows),
        n_missing_price=missing,
        avg_return_pct=_safe_round(avg),
        median_return_pct=_safe_round(median),
        win_rate=_safe_round(win_rate, 4),
        worst_return_pct=_safe_round(worst),
        best_return_pct=_safe_round(best),
        downside_ratio=_safe_round(downside, 4),
        benchmark_return_pct=_safe_round(bench_avg),
        benchmark_median_return_pct=_safe_round(bench_median),
        benchmark_downside_ratio=_safe_round(bench_down, 4),
        excess_return_pct=_safe_round(excess),
        max_drawdown_pct=None,
        drawdown_note=DRAWDOWN_NOTE,
        rows=rows,
    )


def available_snapshot_dates() -> list[str]:
    if not data_store.SNAPSHOTS_DIR.exists():
        return []
    dates = []
    for path in data_store.SNAPSHOTS_DIR.glob("scan_*.parquet"):
        stem = path.stem  # scan_YYYY-MM-DD
        dates.append(stem.replace("scan_", ""))
    return sorted(dates)


__all__ = [
    "CAVEATS", "DEFAULT_BASE_DATE", "DEFAULT_END_DATE", "DRAWDOWN_NOTE",
    "PRICE_VOLUME_FIELDS", "BacktestResult", "available_snapshot_dates",
    "backtest", "load_snapshot", "validate_price_volume_strategy",
]
