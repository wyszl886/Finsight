"""风险排雷工具：把 astock-quant 的 9 条红旗规则包装成可展示的结构。

注意：risk_high 是“高危红旗条数”（0-5），不是布尔值。
缺失数据被规则引擎视为“不触发”，因此 risk_high=0 只能表述为
“未触发高危规则”，不能表述为“无风险”。
"""
from __future__ import annotations

import pandas as pd

HIGH_LABELS = ["高质押", "利润无现金流", "连续亏损", "由盈转亏", "高商誉"]
MEDIUM_LABELS = ["大额减持", "高估值低质量", "毛利率异常", "深度破位"]

LABEL_SEVERITY = {label: "high" for label in HIGH_LABELS}
LABEL_SEVERITY.update({label: "medium" for label in MEDIUM_LABELS})

COVERAGE_FIELDS = {
    "pledge_ratio": "质押数据",
    "goodwill_ratio": "商誉数据",
    "net_sell_wan": "减持数据",
}


def _get(row, key, default=None):
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


def _is_missing(value) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return value is None


def risk_detail(row) -> dict:
    """返回单只股票的风险明细。row 可以是 pandas Series 或 dict。"""
    risk_high = int(_get(row, "risk_high", 0) or 0)
    risk_medium = int(_get(row, "risk_medium", 0) or 0)

    raw_flags = _get(row, "risk_flags", "") or ""
    flags = [x for x in str(raw_flags).split("、") if x]
    high_flags = [x for x in flags if LABEL_SEVERITY.get(x) == "high"]
    medium_flags = [x for x in flags if LABEL_SEVERITY.get(x) == "medium"]

    coverage = {
        label: not _is_missing(_get(row, col))
        for col, label in COVERAGE_FIELDS.items()
    }
    missing = [label for label, ok in coverage.items() if not ok]

    if high_flags:
        statement = f"高危 {len(high_flags)} 项：" + "、".join(high_flags)
    else:
        statement = "未触发高危规则"
    if missing:
        statement += f"（{'、'.join(missing)}缺失，不能视为无风险）"

    return {
        "risk_high": risk_high,
        "risk_medium": risk_medium,
        "high_flags": high_flags,
        "medium_flags": medium_flags,
        "flags": flags,
        "coverage": coverage,
        "missing_data": missing,
        "statement": statement,
    }


def risk_label(row) -> str:
    """结果表用的短标签，如“高危2 中危1”。"""
    d = risk_detail(row)
    return f"高危{d['risk_high']} 中危{d['risk_medium']}"


def rule_table() -> pd.DataFrame:
    """9 条规则的说明表，供 UI 展示。"""
    rows = [
        ("高质押", "高", "质押比例 ≥ 30%"),
        ("利润无现金流", "高", "EPS>0.1 且每股经营现金流<0"),
        ("连续亏损", "高", "本期与上期净利润均为负"),
        ("由盈转亏", "高", "上期盈利、本期亏损"),
        ("高商誉", "高", "商誉/净资产 ≥ 30%"),
        ("大额减持", "中", "近90天净减持 ≥ 1000万"),
        ("高估值低质量", "中", "PB>5 且 ROE<5"),
        ("毛利率异常", "中", "毛利率高于行业中位数30个百分点且≥60%"),
        ("深度破位", "中", "现价 < 52周最高价×0.5"),
    ]
    return pd.DataFrame(rows, columns=["规则", "严重度", "逻辑"])


__all__ = [
    "HIGH_LABELS", "MEDIUM_LABELS", "LABEL_SEVERITY",
    "risk_detail", "risk_label", "rule_table",
]
