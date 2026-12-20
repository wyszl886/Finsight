"""规则/词典解析器：把中文口语映射为 Strategy JSON。

阶段 2 先保证离线、可解释、可测试；LLM 解析在阶段 3 叠加，
规则层同时作为 LLM 失败时的兜底。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..schema import Strategy
from ..tools.screen import load_scan
from .industry import EXCLUDE_WORDS, INDUSTRY_ALIASES, resolve_industries, suggest_industries
from .normalize import normalize_text

HOLD_WORDS = ["已经持有", "已经有", "已经买", "持有", "有了", "不想再买", "不要再买", "手上有"]

CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
          "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


@dataclass
class ParseResult:
    strategy: Strategy
    notes: list[str] = field(default_factory=list)
    ambiguities: list[dict] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    recognized: list[str] = field(default_factory=list)
    source: str = "rules"
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy.model_dump(),
            "notes": self.notes,
            "ambiguities": self.ambiguities,
            "unsupported": self.unsupported,
            "recognized": self.recognized,
            "source": self.source,
            "meta": self.meta,
        }


def _normalize(text: str) -> str:
    trans = str.maketrans("０１２３４５６７８９％＜＞＝", "0123456789%<>=")
    return text.translate(trans).strip()


def _cn_to_int(value: str) -> int | None:
    value = value.strip()
    if value.isdigit():
        return int(value)
    if value in CN_NUM:
        return CN_NUM[value]
    if "十" in value:
        left, _, right = value.partition("十")
        tens = CN_NUM.get(left, 1) if left else 1
        ones = CN_NUM.get(right, 0) if right else 0
        return tens * 10 + ones
    return None


def _op_from_word(word: str | None, default: str = "lte") -> str:
    if not word:
        return default
    # 先判断带“不”的复合词，避免“不低于”被“低于”误判
    if any(x in word for x in ["不低于", "不小于", ">=", "≥"]):
        return "gte"
    if any(x in word for x in ["不高于", "不超过", "不大于", "<=", "≤"]):
        return "lte"
    if any(x in word for x in ["高于", "大于", "超过", ">"]):
        return "gte"
    if any(x in word for x in ["低于", "小于", "<"]):
        return "lte"
    return default


_CMP_WORDS = r"高于|大于|超过|不低于|>=|≥|>|小于|低于|不超过|<=|≤|<"

RISK_FLAG_PHRASES: list[tuple[str, str, str]] = [
    ("高质押", "rf_pledge_high", "高质押"),
    ("利润无现金流", "rf_cash_below_profit", "利润无现金流"),
    ("连续亏损", "rf_two_period_loss", "连续亏损"),
    ("由盈转亏", "rf_profit_reversal", "由盈转亏"),
    ("高商誉", "rf_goodwill_high", "高商誉"),
    ("大额减持", "rf_insider_selling", "大额减持"),
    ("大股东减持", "rf_insider_selling", "大额减持"),
    ("高管减持", "rf_insider_selling", "大额减持"),
    ("高估值低质量", "rf_valuation_quality_gap", "高估值低质量"),
    ("毛利率异常", "rf_margin_anomaly", "毛利率异常"),
    ("深度破位", "rf_price_breakdown", "深度破位"),
]


def _extract_metric(
    text: str,
    words: str,
    default_op: str = "gte",
    unit: str = r"%?",
) -> tuple[str, float] | None:
    """从“毛利率大于30%”“换手率3以下”这类句式里抽 (op, value)。"""
    # 先匹配“数值 + 以上/以下/以内”，避免被不带比较词的正则抢先匹配
    m = re.search(
        rf"(?:{words})\s*(?P<val>-?\d+(?:\.\d+)?)\s*{unit}\s*(?P<side>以上|以下|以内)",
        text, re.I,
    )
    if m:
        side = m.group("side")
        return ("gte" if side == "以上" else "lte"), float(m.group("val"))
    m = re.search(
        rf"(?:{words})\s*(?P<cmp>{_CMP_WORDS})?\s*(?P<val>-?\d+(?:\.\d+)?)\s*{unit}",
        text, re.I,
    )
    if m:
        return _op_from_word(m.group("cmp"), default=default_op), float(m.group("val"))
    return None


def _data_refs() -> tuple[list[str], dict[str, str]]:
    df = load_scan()
    industries = sorted(set(df["industry"].dropna().astype(str)))
    code_by_name = {
        str(name): str(code)
        for code, name in zip(df.index.astype(str), df["name"].astype(str))
    }
    return industries, code_by_name


def parse(text: str) -> ParseResult:
    raw = text
    text = _normalize(normalize_text(text))

    known_industries, code_by_name = _data_refs()
    known_set = set(known_industries)

    conditions: list[dict] = []
    seen_conditions: set[tuple] = set()
    notes: list[str] = []
    ambiguities: list[dict] = []
    unsupported: list[str] = []
    recognized: list[str] = []

    def add_cond(field_name: str, op: str, value: Any, label: str) -> None:
        key = (field_name, op, str(value))
        if key in seen_conditions:
            return
        seen_conditions.add(key)
        conditions.append({"field": field_name, "op": op, "value": value, "text": label})
        recognized.append(label)

    def has_field(field_name: str) -> bool:
        return any(c["field"] == field_name for c in conditions)

    def add_metric(
        words: str,
        field_name: str,
        label: str,
        default_op: str = "gte",
        unit: str = r"%?",
        unit_label: str = "%",
    ) -> None:
        res = _extract_metric(text, words, default_op=default_op, unit=unit)
        if not res:
            return
        op, value = res
        sym = {"lte": "≤", "lt": "<", "gte": "≥", "gt": ">", "eq": "="}.get(op, op)
        add_cond(field_name, op, value, f"{label} {sym} {value:g}{unit_label}")

    # ------------------------------------------------------------------
    # 1) 行业识别（统一走行业词典：去后缀 / 别名 / 大类 / 排除上下文）
    # ------------------------------------------------------------------
    industry_res = resolve_industries(text, known_set)
    include_industries: set[str] = set(industry_res.included)
    exclude_industries: set[str] = set(industry_res.excluded)
    excluded_terms = set(industry_res.excluded_terms)
    recognized.extend(industry_res.recognized)

    if exclude_industries:
        recognized.append("排除行业：" + "、".join(sorted(exclude_industries)))
        notes.append("排除行业：" + "、".join(sorted(exclude_industries)))

    # ------------------------------------------------------------------
    # 2) 板块
    # ------------------------------------------------------------------
    boards: list[str] = []
    if "创业板" in text:
        boards.append("gem")
        recognized.append("板块：创业板")
    if "科创板" in text:
        boards.append("star")
        recognized.append("板块：科创板")
    if "主板" in text:
        boards.append("main")
        recognized.append("板块：主板")
    if "北交所" in text:
        notes.append("数据快照已剔除北交所，无法筛选北交所股票")

    # ------------------------------------------------------------------
    # 3) 预算 / 股价
    # ------------------------------------------------------------------
    budget: float | None = None
    max_price: float | None = None

    m = re.search(r"(?:只有|预算|资金|本金|手头有|我有)\s*(\d+(?:\.\d+)?)\s*(?:块|元|块钱|元钱)", text)
    if not m:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:块|元)\s*(?:预算|资金)", text)
    if m:
        budget = float(m.group(1))
        recognized.append(f"预算：{budget:g} 元（仅记录，不参与筛选）")
        notes.append("预算约束目前只记录，手数/费用换算在后续版本实现")

    price_range_parsed = False
    m = re.search(
        r"(?:股价|价格|单价|收盘价)\s*(?:在)?\s*(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:到|至|-|~|—)\s*(\d+(?:\.\d+)?)\s*(?:元|块)?",
        text,
    )
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo > hi:
            lo, hi = hi, lo
        add_cond("price", "between", [lo, hi], f"股价 {lo:g}–{hi:g} 元")
        price_range_parsed = True

    price_lower_parsed = False
    if not price_range_parsed:
        m = re.search(
            r"(?:股价|价格|单价|收盘价)\s*(?:高于|大于|超过|不低于|>=|≥|>)\s*(\d+(?:\.\d+)?)", text
        )
        if not m:
            m = re.search(
                r"(?:股价|价格|单价|收盘价)\s*(\d+(?:\.\d+)?)\s*(?:元|块)?\s*(?:以上)", text
            )
        if m:
            low = float(m.group(1))
            add_cond("price", "gte", low, f"股价 ≥ {low:g} 元")
            price_lower_parsed = True

    if not price_range_parsed and not price_lower_parsed:
        m = re.search(r"(?:股价|价格|单价|收盘价)\s*(?:低于|小于|不超过|不高于|<=|≤|<)?\s*(\d+(?:\.\d+)?)", text)
        if not m:
            m = re.search(r"(\d+(?:\.\d+)?)\s*(?:元|块)\s*(?:以下|以内)", text)
        if not m:
            m = re.search(r"(?:低于|小于|不超过)\s*(\d+(?:\.\d+)?)\s*(?:元|块)", text)
        if m:
            max_price = float(m.group(1))
            recognized.append(f"股价 ≤ {max_price:g} 元")

    # ------------------------------------------------------------------
    # 4) 估值 / 质量条件
    # ------------------------------------------------------------------
    m = re.search(r"(?:市盈率|PE)\s*(\d+(?:\.\d+)?)\s*倍?\s*(以下|以内|以上)", text, re.I)
    if m:
        op = "lte" if m.group(2) in {"以下", "以内"} else "gte"
        value = float(m.group(1))
        add_cond("pe", op, value, f"市盈率 {op} {value:g}")
    else:
        m = re.search(
            r"(?:市盈率|PE)\s*(低于|小于|不超过|不高于|<=|≤|<|大于|高于|超过|不低于|>=|≥|>)?\s*(\d+(?:\.\d+)?)",
            text, re.I,
        )
        if m:
            op = _op_from_word(m.group(1), default="lte")
            value = float(m.group(2))
            add_cond("pe", op, value, f"市盈率 {op} {value:g}")

    m = re.search(r"(?:市净率|PB)\s*(\d+(?:\.\d+)?)\s*倍?\s*(以下|以内|以上)", text, re.I)
    if m:
        op = "lte" if m.group(2) in {"以下", "以内"} else "gte"
        value = float(m.group(1))
        add_cond("pb", op, value, f"市净率 {op} {value:g}")
    else:
        m = re.search(
            r"(?:市净率|PB)\s*(低于|小于|不超过|不高于|<=|≤|<|大于|高于|超过|不低于|>=|≥|>)?\s*(\d+(?:\.\d+)?)",
            text, re.I,
        )
        if m:
            op = _op_from_word(m.group(1), default="lte")
            value = float(m.group(2))
            add_cond("pb", op, value, f"市净率 {op} {value:g}")

    m = re.search(r"(?:ROE|净资产收益率)\s*(\d+(?:\.\d+)?)\s*%?\s*(以上|以下|以内)", text, re.I)
    if m:
        op = "gte" if m.group(2) == "以上" else "lte"
        value = float(m.group(1))
        add_cond("roe", op, value, f"ROE {op} {value:g}%")
    else:
        m = re.search(
            r"(?:ROE|净资产收益率)\s*(大于|高于|超过|不低于|>=|≥|>|小于|低于|不超过|<=|≤|<)?\s*(\d+(?:\.\d+)?)\s*%?",
            text, re.I,
        )
        if m:
            op = _op_from_word(m.group(1), default="gte")
            value = float(m.group(2))
            add_cond("roe", op, value, f"ROE {op} {value:g}%")

    # 质量 / 成长 / 价量 / 因子 / 风险红旗等词表覆盖（对照《股市专业内容清单》）
    add_metric(r"毛利率", "gross_margin", "毛利率", default_op="gte")
    add_metric(r"营收同比|营业收入同比|营收增速|营收增长", "revenue_yoy", "营收同比", default_op="gte")
    add_metric(
        r"净利润同比|净利同比|净利润增速|净利增速|净利润增长",
        "profit_yoy", "净利润同比", default_op="gte",
    )
    add_metric(r"换手率", "turnover_20", "20日均换手率", default_op="lte")
    add_metric(r"成交额|日均成交额", "amount_yi", "成交额", default_op="gte", unit=r"亿?", unit_label="亿")
    add_metric(r"(?:当日)?涨跌幅", "pct_chg", "当日涨跌幅", default_op="gte")
    add_metric(r"上市天数", "listed_days", "上市天数", default_op="gte",
               unit=r"(?:个交易日|天|日)?", unit_label="天")
    add_metric(r"60日涨幅|60日动量|三个月涨幅|季度涨幅", "ret_60_pct", "60日涨幅", default_op="gte")
    add_metric(r"5日涨幅|5日动量|一周涨幅", "ret_5_pct", "5日涨幅", default_op="gte")
    add_metric(r"市盈率分位|估值分位|PE分位", "z_value_pe", "估值分位(z_value_pe，越高越便宜)", default_op="gte")
    add_metric(r"市净率分位|PB分位", "z_value_pb", "市净率分位(z_value_pb)", default_op="gte")
    add_metric(r"得分百分位|得分分位|排名分位", "score_pct", "得分百分位", default_op="gte")
    add_metric(r"综合得分|综合评分|总分", "score", "综合得分", default_op="gte")
    add_metric(r"均线趋势(?:因子)?", "z_trend_ma", "均线趋势因子(z_trend_ma)", default_op="gte")
    add_metric(r"5日反转(?:因子)?", "z_reversal_5", "5日反转因子(z_reversal_5)", default_op="gte")
    add_metric(r"20日动量(?:因子)?", "z_momentum_20", "20日动量因子(z_momentum_20)", default_op="gte")
    add_metric(r"20日波动率|波动率", "vol_20_pct", "20日波动率", default_op="lte")
    add_metric(r"质押比例|股权质押比例", "pledge_ratio", "质押比例", default_op="gte")
    add_metric(r"商誉(?:占净资产|/净资产|比例|占比)", "goodwill_ratio", "商誉/净资产", default_op="gte")
    add_metric(r"净减持(?:金额)?", "net_sell_wan", "近90日净减持", default_op="gte",
               unit=r"万?元?", unit_label="万元")
    add_metric(r"数据覆盖率|覆盖率", "coverage", "数据覆盖率", default_op="gte")
    add_metric(r"动量(?:类)?得分|动量评分", "sc_momentum", "动量得分(sc_momentum)", default_op="gte")
    add_metric(r"估值(?:类)?得分|估值评分", "sc_value", "估值得分(sc_value)", default_op="gte")
    add_metric(r"质量(?:类)?得分|质量评分", "sc_quality", "质量得分(sc_quality)", default_op="gte")
    add_metric(r"成长(?:类)?得分|成长评分", "sc_growth", "成长得分(sc_growth)", default_op="gte")
    add_metric(r"风险(?:类)?得分|风险评分", "sc_risk", "风险得分(sc_risk)", default_op="gte")
    add_metric(r"技术(?:面)?得分|技术(?:面)?评分", "sc_technical", "技术面得分(sc_technical)", default_op="gte")
    add_metric(r"60日动量因子", "z_momentum_60", "60日动量因子(z_momentum_60)", default_op="gte")
    add_metric(r"20日波动率因子", "z_volatility_20", "20日波动率因子(z_volatility_20)", default_op="gte")
    add_metric(r"换手率因子", "z_turnover_20", "20日换手率因子(z_turnover_20)", default_op="gte")
    add_metric(r"ROE因子", "z_quality_roe", "ROE因子(z_quality_roe)", default_op="gte")
    add_metric(r"毛利率因子", "z_quality_gross_margin", "毛利率因子(z_quality_gross_margin)", default_op="gte")
    add_metric(r"净利润增速因子|成长因子", "z_growth_profit", "净利润增速因子(z_growth_profit)", default_op="gte")

    # ------------------------------------------------------------------
    # 5) 市值
    # ------------------------------------------------------------------
    m = re.search(
        r"(?<!流通)市值\s*(?:在)?\s*(\d+(?:\.\d+)?)\s*(?:亿)?\s*(?:到|至|-|~|—)\s*(\d+(?:\.\d+)?)\s*亿",
        text,
    )
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        add_cond("total_mv_yi", "between", [lo, hi], f"市值 {lo:g}–{hi:g} 亿")
    else:
        m = re.search(r"(?<!流通)市值\s*(?:大于|高于|超过|不低于|>=|≥|>)\s*(\d+(?:\.\d+)?)\s*亿", text)
        if not m:
            m = re.search(r"(?<!流通)市值\s*(\d+(?:\.\d+)?)\s*亿\s*(?:以上)", text)
        if m:
            value = float(m.group(1))
            add_cond("total_mv_yi", "gte", value, f"市值 ≥ {value:g} 亿")
        else:
            m = re.search(r"(?<!流通)市值\s*(?:小于|低于|不超过|<=|≤|<)\s*(\d+(?:\.\d+)?)\s*亿", text)
            if not m:
                m = re.search(r"(?<!流通)市值\s*(\d+(?:\.\d+)?)\s*亿\s*(?:以下|以内)", text)
            if m:
                value = float(m.group(1))
                add_cond("total_mv_yi", "lte", value, f"市值 ≤ {value:g} 亿")
    if "小市值" in text or "小盘" in text:
        add_cond("total_mv_yi", "between", [20, 100], "小市值：20–100 亿")
    if "大盘股" in text or "大市值" in text or "盘子大" in text or "大盘蓝筹" in text:
        add_cond("total_mv_yi", "gte", 500, "大市值：≥ 500 亿")

    # ------------------------------------------------------------------
    # 6) 波动 / “稳”
    # ------------------------------------------------------------------
    m = re.search(r"波动率?\s*(?:低于|小于|不超过|<=|≤|<)\s*(\d+(?:\.\d+)?)\s*%?", text)
    if m:
        value = float(m.group(1))
        add_cond("vol_20_pct", "lte", value, f"20日波动率 ≤ {value:g}%")

    if any(w in text for w in ["稳", "低波动", "波动小"]):
        add_cond("vol_20_pct", "lte", 30, "稳：20日波动率 ≤ 30%")
        ambiguities.append({
            "slot": "稳", "type": "term_ambiguity",
            "options": ["低波动（20日波动率≤30%）", "低风险（排除高危红旗）"],
            "default": "两者都启用",
        })

    # ------------------------------------------------------------------
    # 7) “便宜 / 龙头 / 成长”
    # ------------------------------------------------------------------
    if any(w in text for w in ["便宜", "低估值", "别太贵", "不要太贵"]):
        if not has_field("pe"):
            add_cond("pe", "lte", 30, "便宜：市盈率 ≤ 30")
        ambiguities.append({
            "slot": "便宜", "type": "term_ambiguity",
            "options": ["低市盈率（PE≤30）", "低股价"],
            "default": "低市盈率",
        })

    if "龙头" in text:
        if not has_field("total_mv_yi"):
            add_cond("total_mv_yi", "gte", 500, "龙头：市值 ≥ 500 亿")
        if not has_field("roe"):
            add_cond("roe", "gte", 10, "龙头：ROE ≥ 10%")
        ambiguities.append({
            "slot": "龙头", "type": "definition_ambiguity",
            "options": ["市值≥500亿 且 ROE≥10%", "综合得分前20%（score_pct≥80）"],
            "default": "市值≥500亿 且 ROE≥10%",
        })

    if "高成长" in text or "成长性好" in text:
        add_cond("profit_yoy", "gte", 30, "高成长：净利润同比 ≥ 30%")

    # ------------------------------------------------------------------
    # 8) 风险 / 退市
    # ------------------------------------------------------------------
    risk_exclude_high = False
    risk_exclude_medium = False
    if any(w in text for w in ["别踩雷", "排除风险", "不要风险", "不要有风险", "稳健", "稳",
                               "不要退市", "别给我要退市的", "退市"]):
        risk_exclude_high = True
        recognized.append("风险：排除高危红旗（risk_high≥1）")
        notes.append("风险规则将缺失数据视为未触发；risk_high=0 只表示未触发高危规则")
    if "中危" in text and any(w in text for w in ["不要", "排除", "去掉", "避开", "不碰", "剔除"]):
        risk_exclude_medium = True
        recognized.append("风险：排除中危红旗（risk_medium≥1）")
    if any(w in text for w in ["退市", "ST", "st"]):
        notes.append("候选池已剔除 ST/退市股票，无需额外条件")

    # 9 条风险红旗口语：正面要求 / 排除
    for phrase, flag_field, flag_label in RISK_FLAG_PHRASES:
        if phrase not in text:
            continue
        excluded = re.search(
            rf"(?:不要|排除|避开|不碰|剔除|不想买|没有|无)\s*{re.escape(phrase)}", text
        )
        if excluded:
            add_cond(flag_field, "eq", 0, f"排除风险红旗：{flag_label}")
        else:
            add_cond(flag_field, "eq", 1, f"风险红旗：{flag_label}")

    if not has_field("pe") and any(w in text for w in [
        "不要亏损", "一直亏钱", "一直亏损", "持续亏损", "不要亏钱", "不亏钱", "亏损股",
    ]):
        add_cond("pe", "gt", 0, "不要亏损：PE > 0")

    # ------------------------------------------------------------------
    # 9) 持仓排除
    # ------------------------------------------------------------------
    holdings: list[str] = []
    if any(w in text for w in HOLD_WORDS):
        matched: list[tuple[int, str, str]] = []
        for name, code in code_by_name.items():
            if len(name) >= 2 and name in text:
                matched.append((len(name), name, code))
        matched.sort(reverse=True)
        chosen: list[tuple[int, str, str]] = []
        for length, name, code in matched:
            if any(name in cname for _, cname, _ in chosen):
                continue
            chosen.append((length, name, code))
        for _, name, code in chosen:
            holdings.append(code)
            recognized.append(f"排除持仓：{name}({code})")

    # ------------------------------------------------------------------
    # 10) 排序
    # ------------------------------------------------------------------
    ranking: dict | None = None
    wants_momentum = (
        ("排序" in text and ("涨幅" in text or "动量" in text))
        or "涨幅最大" in text or "涨幅最高" in text or "涨得好的" in text
    )
    if wants_momentum:
        # 周期只在紧邻“涨幅/动量”的位置识别，避免把“20日波动率…按60日涨幅排序”误判
        pm = re.search(r"(一周|5日|60日|三个月|季度|一个月|20日)\s*(?:的)?\s*(?:涨幅|动量|涨得)", text)
        period = pm.group(1) if pm else ""
        if period in {"一周", "5日"}:
            field_name = "ret_5_pct"
            recognized.append("排序：按近5日涨幅降序")
        elif period in {"三个月", "季度", "60日"}:
            field_name = "ret_60_pct"
            recognized.append("排序：按近60日涨幅降序")
        elif period in {"一个月", "20日"}:
            field_name = None
            msg = "20日涨幅：数据中没有 ret_20_pct，可用近5日或近60日替代"
            unsupported.append(msg)
            notes.append(msg)
        else:
            field_name = "ret_60_pct"
            recognized.append("排序：按近60日涨幅降序（默认周期）")
            ambiguities.append({
                "slot": "涨幅周期", "type": "comparison_basis",
                "options": ["近5日", "近60日"], "default": "近60日",
            })
        if field_name:
            ranking = {"by": field_name, "order": "desc"}

    low_to_high = any(w in text for w in ["从低到高", "由低到高", "从小到大", "升序", "低到高"])
    if re.search(r"(?:按|以|用)?\s*(?:市盈率|PE)\s*(?:排序|从低到高|从高到低|由低到高|由高到低|从小到大|升序|降序)", text, re.I) \
            or re.search(r"(?:按|以|用)\s*(?:市盈率|PE)", text, re.I):
        order = "asc" if low_to_high else "desc"
        ranking = {"by": "pe", "order": order}
        recognized.append(f"排序：按市盈率{'升序' if order == 'asc' else '降序'}")
    if re.search(r"(?:按|以|用)?\s*(?:ROE|净资产收益率)\s*(?:排序|从高到低|从低到高|升序|降序)", text, re.I) \
            or re.search(r"(?:按|以|用)\s*(?:ROE|净资产收益率)", text, re.I):
        ranking = {"by": "roe", "order": "desc"}
        recognized.append("排序：按ROE降序")
    if re.search(r"(?:按|以|用)?\s*(?<!流通)市值\s*(?:排序|从高到低|从低到高|升序|降序)", text) \
            or re.search(r"(?:按|以|用)\s*(?<!流通)市值", text):
        ranking = {"by": "total_mv_yi", "order": "desc"}
        recognized.append("排序：按市值降序")

    if ranking is None and any(w in text for w in ["排序", "从低到高", "从高到低", "由低到高", "由高到低"]):
        rank_words: list[tuple[str, str]] = [
            ("净利润同比", "profit_yoy"), ("净利同比", "profit_yoy"), ("净利润增速", "profit_yoy"),
            ("营收同比", "revenue_yoy"), ("营业收入同比", "revenue_yoy"),
            ("毛利率", "gross_margin"), ("换手率", "turnover_20"), ("成交额", "amount_yi"),
            ("涨跌幅", "pct_chg"), ("波动率", "vol_20_pct"),
            ("市净率", "pb"), ("PB", "pb"), ("股价", "price"), ("价格", "price"),
            ("得分百分位", "score_pct"), ("综合得分", "score"),
            ("上市天数", "listed_days"),
            ("市盈率", "pe"), ("PE", "pe"), ("净资产收益率", "roe"), ("ROE", "roe"),
        ]
        lower_text = text.lower()
        for word, field_name in rank_words:
            if word.lower() in lower_text:
                order = "asc" if any(w in text for w in ["从低到高", "由低到高", "从小到大", "升序"]) else "desc"
                if field_name in {"pe", "pb", "price"} and any(w in text for w in ["从低到高", "由低到高", "从小到大", "升序"]):
                    order = "asc"
                ranking = {"by": field_name, "order": order}
                recognized.append(f"排序：按{word}{'升序' if order == 'asc' else '降序'}")
                break

    # ------------------------------------------------------------------
    # 11) 数量
    # ------------------------------------------------------------------
    limit = 10
    limit_explicit = False
    m = re.search(r"(?:找|来|要|选|给我|推荐|挑)\s*([0-9一二三四五六七八九十两]+)\s*(?:只|个|支)", text)
    if not m:
        m = re.search(r"([0-9一二三四五六七八九十两]+)\s*(?:只|个|支)", text)
    if m:
        n = _cn_to_int(m.group(1))
        if n:
            limit = max(1, min(50, n))
            limit_explicit = True
            recognized.append(f"数量：{limit} 只")
    elif "几只" in text:
        ambiguities.append({
            "slot": "数量", "type": "quantity_ambiguity",
            "options": ["5只", "10只"], "default": "10只",
        })
        notes.append("“几只”默认取 10 只，可明确说数量")

    # ------------------------------------------------------------------
    # 12) 能力边界：明确不支持的表达
    # ------------------------------------------------------------------
    if any(w in text for w in ["分红", "股息", "股息率", "高股息"]):
        msg = "股息率/分红：当前数据快照没有该字段，无法按分红筛选"
        if msg not in unsupported:
            unsupported.append(msg)
    if "北向" in text:
        unsupported.append("北向资金：当前数据源不支持")
    if any(w in text for w in ["概念板块", "题材", "概念"]):
        unsupported.append("概念板块：当前仅支持东财行业分类")
    if any(w in text for w in ["新闻", "公告", "研报", "舆情"]):
        unsupported.append("文本信号：当前不包含新闻/公告/研报")
    if any(w in text for w in ["实时", "盘中", "分时"]):
        unsupported.append("实时行情：仅支持日频收盘数据")
    if re.search(r"(?:一个月|20日)\s*(?:的)?\s*(?:涨幅|涨得)", text):
        msg = "20日涨幅：数据中没有 ret_20_pct，可用近5日或近60日替代"
        if msg not in unsupported:
            unsupported.append(msg)

    def add_unsupported(msg: str) -> None:
        if msg not in unsupported:
            unsupported.append(msg)

    upper = text.upper()
    if any(k in upper for k in ["EPS", "BPS", "CFPS"]) or any(
        w in text for w in ["每股收益", "每股净资产", "每股经营现金流"]
    ):
        add_unsupported("每股指标（EPS/BPS/CFPS）：当前选股快照未包含绝对值字段，可用 ROE、毛利率、净利润同比/营收同比替代")
    if "流通市值" in text:
        add_unsupported("流通市值：当前快照未包含该字段，可用总市值（total_mv_yi）替代")
    if "成交量" in text:
        add_unsupported("成交量：当前快照未包含成交量，可用成交额（amount_yi，亿元）替代")
    if any(w in text for w in ["52周最高价", "52周最高", "52周高点"]):
        add_unsupported("52周最高价：当前快照未提供原始字段，可用“深度破位”风险红旗（rf_price_breakdown）")
    if any(w in text for w in ["沪深300", "上证指数", "深证成指", "创业板指", "指数行情"]):
        add_unsupported("指数行情：当前选股快照不包含指数数据（回测以全候选池等权为基准）")
    if "次新股" in text:
        add_unsupported("次新股：候选池已剔除上市不足 250 个交易日的股票，无法筛选次新股")
    if "均线" in text and not has_field("z_trend_ma") and not has_field("score"):
        add_unsupported("均线：当前快照未提供原始均线，可用“均线趋势因子(z_trend_ma)”并给出 0–100 数值阈值")
    if any(w in text for w in ["超跌", "反转"]) and not has_field("z_reversal_5") and not has_field("ret_5_pct"):
        add_unsupported("超跌/反转：没有统一阈值，请给出具体条件（如“5日涨幅低于-10%”或“5日反转因子大于80”）")
    if any(w in text for w in ["预测", "会涨", "会跌", "能买吗", "该买吗", "目标价", "收益预测", "推荐买"]):
        add_unsupported("收益预测/投资建议：本工具只做条件筛选，不预测涨跌，不构成投资建议")
    if any(w in text for w in ["自动下单", "券商接口", "交易接口", "自动交易"]):
        add_unsupported("自动下单/券商接口：本工具不接券商，不支持交易执行")

    if not recognized and not unsupported and not ambiguities and not notes:
        suggestions = suggest_industries(text, known_set)
        if suggestions:
            notes.append(
                "未匹配到行业，您是不是想找：" + "、".join(suggestions)
                + "（可直接输入行业名重新查询）"
            )
        else:
            notes.append("没有识别到明确的筛选条件，可以换个说法，例如“市盈率低于30，找5只”")

    # ------------------------------------------------------------------
    # 13) 组装 Strategy
    # ------------------------------------------------------------------
    universe = {
        "boards": boards or ["main", "gem", "star"],
        "industries": sorted(include_industries),
        "exclude_industries": sorted(exclude_industries),
        "exclude_st": True,
        "exclude_bj": True,
    }
    constraints: dict[str, Any] = {}
    if max_price is not None:
        constraints["max_price"] = max_price
    if budget is not None:
        constraints["budget"] = budget
    if holdings:
        constraints["holdings_exclude"] = holdings

    strategy_dict: dict[str, Any] = {
        "query_type": "screen",
        "universe": universe,
        "conditions": conditions,
        "limit": limit,
        "risk": {
            "exclude_high": risk_exclude_high,
            "exclude_medium": risk_exclude_medium,
        },
        "constraints": constraints,
        "text": raw,
    }
    if ranking is not None:
        strategy_dict["ranking"] = ranking

    strategy = Strategy.model_validate(strategy_dict)
    return ParseResult(
        strategy=strategy,
        notes=list(dict.fromkeys(notes)),
        ambiguities=ambiguities,
        unsupported=unsupported,
        recognized=list(dict.fromkeys(recognized)),
        source="rules",
        meta={
            "limit_explicit": limit_explicit,
            "industry_terms": list(industry_res.matched_terms),
        },
    )


__all__ = ["INDUSTRY_ALIASES", "ParseResult", "parse"]
