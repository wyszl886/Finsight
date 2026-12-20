"""策略 Schema：用户语言与执行引擎之间的合同。

设计原则：
- 字段必须在白名单内，防止 LLM 编造字段；
- 运算符必须与字段类型匹配；
- 条件保留 text 原文，便于解释与审计。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# 字段白名单：与 data/scan_latest.parquet 的 53 列严格对应
# ---------------------------------------------------------------------------
CATEGORICAL_FIELDS: set[str] = {"name", "industry", "risk_flags"}

NUMERIC_FIELDS: set[str] = {
    # 行情
    "rank", "price", "pct_chg", "total_mv_yi", "amount_yi", "listed_days",
    # 估值/质量
    "pe", "pb", "roe", "gross_margin", "profit_yoy", "revenue_yoy",
    # 价量因子
    "ret_60_pct", "ret_5_pct", "vol_20_pct", "turnover_20",
    # 综合得分
    "score", "score_pct", "coverage",
    "sc_momentum", "sc_risk", "sc_technical", "sc_value", "sc_quality", "sc_growth",
    # 标准化因子
    "z_momentum_60", "z_momentum_20", "z_reversal_5", "z_volatility_20",
    "z_turnover_20", "z_trend_ma", "z_value_pe", "z_value_pb",
    "z_quality_roe", "z_quality_gross_margin", "z_growth_profit",
    # 风险
    "risk_high", "risk_medium", "pledge_ratio", "goodwill_ratio", "net_sell_wan",
    "rf_pledge_high", "rf_cash_below_profit", "rf_two_period_loss",
    "rf_profit_reversal", "rf_goodwill_high", "rf_insider_selling",
    "rf_valuation_quality_gap", "rf_margin_anomaly", "rf_price_breakdown",
}

BOOLEAN_FIELDS: set[str] = {f for f in NUMERIC_FIELDS if f.startswith("rf_")}
ALL_FIELDS: set[str] = NUMERIC_FIELDS | CATEGORICAL_FIELDS

NUMERIC_OPS: set[str] = {"eq", "neq", "gt", "gte", "lt", "lte", "between", "in", "not_in"}
CATEGORICAL_OPS: set[str] = {"eq", "neq", "in", "not_in", "contains"}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_number_list(v: Any) -> bool:
    return isinstance(v, list) and all(_is_number(x) for x in v)


class Condition(BaseModel):
    """一个筛选条件，如 {"field":"pe","op":"lte","value":30}。"""

    field: str
    op: str
    value: Any
    text: str = ""

    @model_validator(mode="after")
    def _validate_condition(self) -> "Condition":
        field, op, value = self.field, self.op, self.value

        if field not in ALL_FIELDS:
            raise ValueError(f"未知字段 {field!r}，必须来自字段白名单")

        if field in CATEGORICAL_FIELDS:
            if op not in CATEGORICAL_OPS:
                raise ValueError(f"字段 {field!r} 不支持运算符 {op!r}")
            if op in {"in", "not_in"}:
                if not isinstance(value, list) or not value:
                    raise ValueError(f"{op} 需要非空列表")
                if not all(isinstance(x, str) for x in value):
                    raise ValueError(f"{op} 的列表元素必须是字符串")
            elif not isinstance(value, str):
                raise ValueError(f"字段 {field!r} 的 {op} 需要字符串值")
            return self

        # 数值字段
        if op not in NUMERIC_OPS:
            raise ValueError(f"字段 {field!r} 不支持运算符 {op!r}")
        if op == "between":
            if not _is_number_list(value) or len(value) != 2:
                raise ValueError("between 需要 [下限, 上限] 两个数字")
            if float(value[0]) > float(value[1]):
                raise ValueError("between 的下限不能大于上限")
        elif op in {"in", "not_in"}:
            if not _is_number_list(value) or not value:
                raise ValueError(f"{op} 需要非空数字列表")
        elif not _is_number(value):
            raise ValueError(f"数值字段 {field!r} 的 {op} 需要数字值，收到 {value!r}")

        if field in BOOLEAN_FIELDS and op in {"eq", "neq", "in", "not_in"}:
            vals = value if isinstance(value, list) else [value]
            if not all(float(v) in (0.0, 1.0) for v in vals):
                raise ValueError(f"布尔字段 {field!r} 只能取 0/1")
        return self


class Ranking(BaseModel):
    by: str = "score"
    order: Literal["asc", "desc"] = "desc"

    @model_validator(mode="after")
    def _validate_ranking(self) -> "Ranking":
        if self.by not in NUMERIC_FIELDS:
            raise ValueError(f"排序字段 {self.by!r} 必须是数值字段")
        return self


class Universe(BaseModel):
    """股票池范围。数据已剔除 ST/北交所，这里的过滤是二次保险。"""

    boards: list[Literal["main", "gem", "star"]] = Field(
        default_factory=lambda: ["main", "gem", "star"]
    )
    industries: list[str] = Field(default_factory=list)
    exclude_industries: list[str] = Field(default_factory=list)
    exclude_st: bool = True
    exclude_bj: bool = True

    @model_validator(mode="after")
    def _validate_universe(self) -> "Universe":
        if not self.boards:
            raise ValueError("boards 不能为空")
        if len(set(self.boards)) != len(self.boards):
            raise ValueError("boards 不能重复")
        self.industries = [x.strip() for x in self.industries if x and x.strip()]
        self.exclude_industries = [
            x.strip() for x in self.exclude_industries if x and x.strip()
        ]
        return self


class RiskConstraint(BaseModel):
    exclude_high: bool = False
    max_high: int = Field(0, ge=0, le=5)
    exclude_medium: bool = False


class PersonalConstraints(BaseModel):
    max_price: float | None = Field(None, gt=0)
    min_amount_yi: float | None = Field(None, ge=0)
    holdings_exclude: list[str] = Field(default_factory=list)
    budget: float | None = Field(None, gt=0)


class Strategy(BaseModel):
    """一次选股请求的完整结构化表示。"""

    query_type: Literal["screen", "explain", "backtest", "followup", "unsupported"] = "screen"
    universe: Universe = Field(default_factory=Universe)
    conditions: list[Condition] = Field(default_factory=list, max_length=10)
    ranking: Ranking | None = None
    limit: int = Field(10, ge=1, le=50)
    risk: RiskConstraint = Field(default_factory=RiskConstraint)
    constraints: PersonalConstraints = Field(default_factory=PersonalConstraints)
    text: str = ""


__all__ = [
    "ALL_FIELDS", "BOOLEAN_FIELDS", "CATEGORICAL_FIELDS", "NUMERIC_FIELDS",
    "Condition", "Ranking", "Universe", "RiskConstraint", "PersonalConstraints",
    "Strategy",
]
