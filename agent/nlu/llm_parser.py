"""LLM 解析器：DeepSeek → Strategy JSON → pydantic 校验。

LLM 只负责把中文翻译成策略结构；字段白名单、运算符、类型全部由 schema 校验。
校验失败重试 1 次，仍失败抛出 LLMParseError，由混合解析器回落到规则层。
"""
from __future__ import annotations

import json
from functools import lru_cache

from pydantic import BaseModel, Field, ValidationError

from ..llm.client import DeepSeekClient
from ..schema import (
    ALL_FIELDS, CATEGORICAL_FIELDS, CATEGORICAL_OPS, NUMERIC_FIELDS,
    NUMERIC_OPS, Strategy,
)
from ..tools.screen import load_scan
from .industry import alias_prompt_text, lookup_industry_alias
from .normalize import CANONICAL_SLOT_LABELS, canonical_slot
from .rules import ParseResult


class LLMParseError(RuntimeError):
    pass


class LLMOutput(BaseModel):
    strategy: Strategy
    unsupported: list[str] = Field(default_factory=list)
    ambiguities: list[dict] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class RevisionOutput(BaseModel):
    """LLM 修订判定结果：is_revision + 完整的新策略 + 中文变更说明。"""
    is_revision: bool = False
    revised_strategy: Strategy | None = None
    changes: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _strategy_dict(
    text: str,
    conditions: list | None = None,
    industries: list | None = None,
    exclude_industries: list | None = None,
    boards: list | None = None,
    ranking: dict | None = None,
    limit: int = 10,
    exclude_high: bool = False,
    max_price: float | None = None,
    budget: float | None = None,
    holdings: list | None = None,
) -> dict:
    return {
        "query_type": "screen",
        "universe": {
            "boards": boards or ["main", "gem", "star"],
            "industries": industries or [],
            "exclude_industries": exclude_industries or [],
            "exclude_st": True,
            "exclude_bj": True,
        },
        "conditions": conditions or [],
        "ranking": ranking,
        "limit": limit,
        "risk": {"exclude_high": exclude_high, "max_high": 0, "exclude_medium": False},
        "constraints": {
            "max_price": max_price, "min_amount_yi": None,
            "holdings_exclude": holdings or [], "budget": budget,
        },
        "text": text,
    }


def _examples() -> list[tuple[str, dict]]:
    return [
        (
            "市盈率低于30，找5只",
            {
                "strategy": _strategy_dict(
                    "市盈率低于30，找5只",
                    conditions=[{"field": "pe", "op": "lte", "value": 30, "text": "市盈率低于30"}],
                    limit=5,
                ),
                "unsupported": [], "ambiguities": [], "notes": [],
            },
        ),
        (
            "我只有5000块，想找几只便宜又稳的股票",
            {
                "strategy": _strategy_dict(
                    "我只有5000块，想找几只便宜又稳的股票",
                    conditions=[
                        {"field": "pe", "op": "lte", "value": 30, "text": "便宜：市盈率 ≤ 30"},
                        {"field": "vol_20_pct", "op": "lte", "value": 30, "text": "稳：20日波动率 ≤ 30%"},
                    ],
                    limit=10, exclude_high=True, budget=5000,
                ),
                "unsupported": [],
                "ambiguities": [
                    {"slot": "便宜", "type": "term_ambiguity",
                     "options": ["低市盈率（PE≤30）", "低股价"], "default": "低市盈率"},
                    {"slot": "稳", "type": "term_ambiguity",
                     "options": ["低波动", "低风险"], "default": "两者都启用"},
                ],
                "notes": ["“几只”默认取 10 只"],
            },
        ),
        (
            "市值50到500亿，ROE大于10，找5只",
            {
                "strategy": _strategy_dict(
                    "市值50到500亿，ROE大于10，找5只",
                    conditions=[
                        {"field": "total_mv_yi", "op": "between", "value": [50, 500],
                         "text": "市值50到500亿"},
                        {"field": "roe", "op": "gte", "value": 10, "text": "ROE大于10%"},
                    ],
                    limit=5,
                ),
                "unsupported": [], "ambiguities": [], "notes": [],
            },
        ),
        (
            "半导体，按60日涨幅排序，找5只",
            {
                "strategy": _strategy_dict(
                    "半导体，按60日涨幅排序，找5只",
                    conditions=[],
                    industries=["半导体"],
                    ranking={"by": "ret_60_pct", "order": "desc"},
                    limit=5,
                ),
                "unsupported": [], "ambiguities": [], "notes": [],
            },
        ),
        (
            "高股息，找5只",
            {
                "strategy": _strategy_dict("高股息，找5只", conditions=[], limit=5),
                "unsupported": ["股息率/分红：当前数据快照没有该字段，无法按分红筛选"],
                "ambiguities": [], "notes": [],
            },
        ),
    ]


def build_system_prompt() -> str:
    df = load_scan()
    known = set(df["industry"].dropna().astype(str))
    industries = "、".join(sorted(known))
    alias_text = alias_prompt_text(known)
    numeric = ", ".join(sorted(NUMERIC_FIELDS))
    categorical = ", ".join(sorted(CATEGORICAL_FIELDS))
    examples_text = "\n".join(
        f"用户：{text}\n输出：{json.dumps(obj, ensure_ascii=False)}"
        for text, obj in _examples()
    )
    return f"""你是「语策」自然语言选股 Agent 的语义解析器。你唯一的任务是把用户的中文选股请求解析成严格 JSON，供程序执行。
只输出一个 JSON 对象，不要 markdown 代码块，不要任何解释文字。

输出结构：
{{
  "strategy": {{
    "query_type": "screen",
    "universe": {{"boards": ["main","gem","star"], "industries": [], "exclude_industries": [], "exclude_st": true, "exclude_bj": true}},
    "conditions": [{{"field": "...", "op": "...", "value": ..., "text": "中文说明"}}],
    "ranking": {{"by": "...", "order": "desc"}} 或 null,
    "limit": 10,
    "risk": {{"exclude_high": false, "max_high": 0, "exclude_medium": false}},
    "constraints": {{"max_price": null, "min_amount_yi": null, "holdings_exclude": [], "budget": null}},
    "text": "用户原话"
  }},
  "unsupported": ["..."],
  "ambiguities": [{{"slot": "...", "type": "...", "options": ["..."], "default": "..."}}],
  "notes": ["..."]
}}

字段白名单（conditions.field 只能取以下之一）：
- 数值字段：{numeric}
- 类别字段：{categorical}

运算符：
- 数值字段：{", ".join(sorted(NUMERIC_OPS))}
- 类别字段：{", ".join(sorted(CATEGORICAL_OPS))}
- between 的 value 必须是 [下限, 上限] 两个数字；in/not_in 的 value 必须是列表。
- value 必须是 JSON 数字/字符串/列表，不要写成字符串化的数字（不要写 "30"，要写 30）。

语义默认规则：
1. “便宜/低估值/别太贵” → pe <= 30；“稳/低波动” → vol_20_pct <= 30 且 risk.exclude_high=true；“龙头” → total_mv_yi >= 500 且 roe >= 10；“盘子大/盘子大一点” → total_mv_yi >= 500；“小市值” → total_mv_yi between [20,100]；“高成长” → profit_yoy >= 30；“一直亏钱/亏损” → pe > 0。
2. 涨幅排序：默认 ret_60_pct；“一周/5日” → ret_5_pct；“三个月/60日/季度” → ret_60_pct；“一个月/20日” 没有对应字段，必须写入 unsupported，禁止编造 ret_20_pct。
3. 分红/股息/股息率/高股息：数据没有该字段，必须写入 unsupported，不要映射到其他字段。
4. 北向资金、概念板块、新闻/公告/研报/舆情、实时/盘中行情：数据不支持，写入 unsupported。
5. 行业只能从以下列表精确选择，不得自造行业名：{industries}
   快照行业名末尾的“Ⅱ”可以省略（如 银行Ⅱ→银行、游戏Ⅱ→游戏）；常见别名/大类映射：{alias_text}。
   已在上述别名/大类表中的词必须映射为对应行业（可能是多个行业），不要写入 unsupported。
6. 板块：创业板 → gem，科创板 → star，主板 → main；北交所数据不支持。
7. 数量默认 10，范围 1-50；用户说“几只”时默认 10，并记录一条数量歧义。
7b. ambiguities 的 slot 只能使用以下标准槽位名之一：便宜、稳、龙头、涨幅周期、数量；type 使用 term_ambiguity / definition_ambiguity / comparison_basis / quantity_ambiguity。不要写成“涨幅”“周期”“几只”等变体。
8. 用户说“已经有/持有 XX”时，把 XX 的 6 位代码放进 constraints.holdings_exclude；不确定代码就放股票名，后处理会尝试解析。
9. 用户说“不要 XX 行业”时放进 universe.exclude_industries，不要放进 industries。
10. 不要输出白名单之外的字段；不要额外添加 pe > 0 条件（程序会自动排除负 PE）。
11. 每个 condition 都要带 text 字段写中文说明。
12. 如果用户的话里没有任何可识别条件，conditions 为空数组，并在 notes 里说明。
13. 比较运算符口径：口语中的“低于/小于/以下/不超过”统一用 lte；“大于/高于/以上/超过/不低于”统一用 gte；“亏损/不要亏损”用 pe gt 0 除外。除 pe gt 0 外不要使用 lt/gt。
14. 股价上限（如“股价10块以下”）只放在 constraints.max_price，不要同时在 conditions 里再加 price 条件；股价区间（如“股价5到10块”）可用 price between [5,10]。
15. 指标口语到字段（必须映射到白名单字段，不要编造字段）：
   - 毛利率→gross_margin；净利润同比/净利润增速/净利同比→profit_yoy；营收同比/营业收入同比/营收增速→revenue_yoy
   - 成交额→amount_yi（单位亿元）；换手率/20日均换手率→turnover_20；涨跌幅→pct_chg；上市天数→listed_days
   - 5日涨幅/一周涨幅/5日动量→ret_5_pct；60日涨幅/三个月涨幅/60日动量→ret_60_pct；20日波动率→vol_20_pct
   - 市盈率分位/估值分位→z_value_pe（越高越便宜）；市净率分位→z_value_pb；综合得分→score；得分百分位→score_pct
   - 均线趋势→z_trend_ma；5日反转→z_reversal_5
   - “盘子大/盘子大一点/大盘股”→ total_mv_yi >= 500；“次新股/上市不足一年”不在候选池中，写入 unsupported
16. 风险红旗口语对应布尔字段（0/1）：高质押→rf_pledge_high；利润无现金流→rf_cash_below_profit；连续亏损→rf_two_period_loss；由盈转亏→rf_profit_reversal；高商誉→rf_goodwill_high；大额减持→rf_insider_selling；高估值低质量→rf_valuation_quality_gap；毛利率异常→rf_margin_anomaly；深度破位→rf_price_breakdown。
    用户说“有/存在/找出 XX 风险”用对应 rf_* = 1；“不要/排除 XX 风险”用对应 rf_* = 0；说“排除全部高危/中危风险”分别用 risk.exclude_high / risk.exclude_medium。
17. 数据没有的指标必须写入 unsupported，不要硬映射：股息率/分红、EPS/BPS/CFPS 等每股绝对值、营业收入/净利润绝对值、流通市值、成交量、52周最高价、报告期、指数行情（沪深300/上证指数等）、北向资金、概念板块、新闻公告研报、实时行情、20日涨幅（ret_20_pct）、涨跌预测/投资建议、自动下单/券商接口。

示例：
{examples_text}
"""


def build_revision_prompt() -> str:
    """LLM 修订判定 Prompt：给定上一版策略和新话语，输出是否修订 + 新策略。"""
    pe_prev = _strategy_dict(
        "市盈率低于30，找5只",
        conditions=[{"field": "pe", "op": "lte", "value": 30, "text": "市盈率 ≤ 30"}],
        limit=5,
    )
    pe_rev = _strategy_dict(
        "还是有点贵",
        conditions=[{"field": "pe", "op": "lte", "value": 24, "text": "市盈率 ≤ 24"}],
        limit=5,
    )
    semi_prev = _strategy_dict("半导体，找5只", industries=["半导体"], limit=5)
    semi_rev = _strategy_dict(
        "不要银行", industries=["半导体"], exclude_industries=["银行Ⅱ"], limit=5
    )
    rank_rev = _strategy_dict(
        "按5日涨幅排序",
        conditions=[{"field": "pe", "op": "lte", "value": 30, "text": "市盈率 ≤ 30"}],
        ranking={"by": "ret_5_pct", "order": "desc"},
        limit=5,
    )
    examples = [
        (pe_prev, "还是有点贵", {
            "is_revision": True, "revised_strategy": pe_rev,
            "changes": ["收紧估值：市盈率上限 30 → 24"], "notes": [],
        }),
        (semi_prev, "不要银行", {
            "is_revision": True, "revised_strategy": semi_rev,
            "changes": ["排除行业：银行Ⅱ"], "notes": [],
        }),
        (pe_prev, "按5日涨幅排序", {
            "is_revision": True, "revised_strategy": rank_rev,
            "changes": ["排序：按 5日涨幅 降序"], "notes": [],
        }),
        (pe_prev, "半导体，按60日涨幅排序，找5只", {
            "is_revision": False, "revised_strategy": None,
            "changes": [], "notes": ["完整新查询，按新查询处理"],
        }),
    ]
    examples_text = "\n".join(
        "上一版策略：" + json.dumps(prev, ensure_ascii=False) +
        "\n用户新话语：" + text +
        "\n输出：" + json.dumps(out, ensure_ascii=False)
        for prev, text, out in examples
    )
    numeric = ", ".join(sorted(NUMERIC_FIELDS))
    categorical = ", ".join(sorted(CATEGORICAL_FIELDS))
    return f"""你是「语策」自然语言选股 Agent 的对话修订解析器。
给你上一版结构化选股策略和用户的新一句话，判断这句话是不是“在上一版策略上的增量修订”。
只输出一个 JSON 对象，不要 markdown 代码块，不要任何解释文字。

输出结构：
{{
  "is_revision": true 或 false,
  "revised_strategy": <完整的 Strategy JSON 对象> 或 null,
  "changes": ["中文变更说明", "..."],
  "notes": ["..."]
}}

字段白名单（revised_strategy 只能使用这些字段）：
- 数值字段：{numeric}
- 类别字段：{categorical}
- Strategy 根字段：query_type（修订时用 "followup"）、universe、conditions、ranking、limit、risk、constraints、text

判断与修改规则：
1. 省略主语的短句调整视为修订：
   - “还是有点贵/有点贵/贵了/太贵了/便宜点/再便宜点/降低一点”：上一版有 pe/pb 上限则乘 0.8 取整（如 30 → 24）；若说“股价/价格/低一点”则只调 constraints.max_price（没有则默认 10 元，已有则 ×0.8）；若完全没有估值/价格条件则新增 pe <= 20。
   - “放宽一点/有点高/贵一点也行”：对应估值或股价上限 ×1.25。
2. 改数量：“只要 N 只/改成 N 只/只留 N 只” → 只改 limit（1–50，保留其他字段）；“多找几只” → limit 变为 min(50, 原 limit*2)；太少了同理。
3. 改排序：“按5日涨幅排序/按ROE排序/按市值排序” → 只改 ranking（涨幅周期默认 ret_60_pct、改 5日/一周 ret_5_pct、三个月/60日 ret_60_pct）。
4. 行业：不要/排除 XX 行业 → 只在 universe.exclude_industries 中追加，不放进 industries。
5. 追加/删除条件：再加上/再去掉 某条件 → 增删对应 condition，保留其他字段。
6. 风险：不要高风险/排除风险 → risk.exclude_high=true；排除中危 → exclude_medium=true。
7. 如果新话语是完整的新查询（例如带新的行业、另一组条件、另一个独立请求“半导体，按60日涨幅排序，找5只”“银行，市盈率低于10”），或与选股无关、无法判断 → is_revision=false，revised_strategy=null。
8. revised_strategy 必须是完整 Strategy（包含所有未修改字段）；conditions 最多 10 条；不要输出白名单之外的字段；不要新增 pe > 0 条件（程序会自动排除负 PE）。
9. changes 用中文简述本次改动，例如“收紧估值：市盈率上限 30 → 24”“数量：5 只 → 3 只”。

示例：
{examples_text}
"""


def _describe_strategy(strategy: Strategy) -> list[str]:
    parts: list[str] = []
    for cond in strategy.conditions:
        parts.append(cond.text or f"{cond.field} {cond.op} {cond.value}")
    if strategy.universe.industries:
        parts.append("行业：" + "、".join(strategy.universe.industries))
    if strategy.universe.exclude_industries:
        parts.append("排除行业：" + "、".join(strategy.universe.exclude_industries))
    if set(strategy.universe.boards) != {"main", "gem", "star"}:
        parts.append("板块：" + "、".join(strategy.universe.boards))
    if strategy.ranking:
        parts.append(f"排序：{strategy.ranking.by} {strategy.ranking.order}")
    parts.append(f"数量：{strategy.limit} 只")
    if strategy.risk.exclude_high:
        parts.append("排除高危风险")
    if strategy.constraints.max_price is not None:
        parts.append(f"股价 ≤ {strategy.constraints.max_price:g} 元")
    if strategy.constraints.budget is not None:
        parts.append(f"预算：{strategy.constraints.budget:g} 元")
    if strategy.constraints.holdings_exclude:
        parts.append("排除持仓：" + "、".join(strategy.constraints.holdings_exclude))
    return parts


def _normalize_list(items: list[str], known: set[str]) -> tuple[list[str], list[str]]:
    out: list[str] = []
    bad: list[str] = []
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        if s in known:
            out.append(s)
            continue
        mapped = lookup_industry_alias(s, known)
        if mapped:
            out.extend(mapped)
            continue
        matches = sorted(k for k in known if s in k or k in s)
        if len(matches) == 1:
            out.append(matches[0])
        else:
            bad.append(s)
    return sorted(set(out)), bad


def _resolve_holdings(strategy: Strategy, name_to_code: dict[str, str]) -> tuple[list[str], list[str]]:
    resolved: list[str] = []
    notes: list[str] = []
    for item in strategy.constraints.holdings_exclude:
        s = str(item).strip()
        if s.isdigit() and len(s) == 6:
            resolved.append(s)
            continue
        if s in name_to_code:
            code = name_to_code[s]
            resolved.append(code)
            notes.append(f"持仓名称解析：{s} → {code}")
            continue
        matches = [(name, code) for name, code in name_to_code.items() if s and (s in name or name in s)]
        if len(matches) == 1:
            name, code = matches[0]
            resolved.append(code)
            notes.append(f"持仓名称解析：{s} → {name}({code})")
        elif matches:
            name, code = max(matches, key=lambda x: len(x[0]))
            resolved.append(code)
            notes.append(f"持仓名称解析：{s} → {name}({code})")
        else:
            notes.append(f"无法识别持仓：{s}")
    return list(dict.fromkeys(resolved)), notes


class LLMParser:
    def __init__(
        self,
        client: DeepSeekClient | None = None,
        system_prompt: str | None = None,
        revision_prompt: str | None = None,
    ):
        self.client = client or DeepSeekClient()
        self.system_prompt = system_prompt or build_system_prompt()
        self.revision_prompt = revision_prompt
        self.last_usage: dict = {}

    def parse(self, text: str) -> ParseResult:
        last_error = ""
        for attempt in range(2):
            user = text
            if attempt == 1:
                user = (
                    f"{text}\n\n[上一次输出未通过校验：{last_error}]\n"
                    "请严格按上述 schema 重新输出 JSON，只输出 JSON 对象。"
                )
            try:
                data, usage = self.client.chat_json(self.system_prompt, user)
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                continue
            try:
                output = LLMOutput.model_validate(data)
            except ValidationError as exc:
                last_error = "; ".join(
                    f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
                    for e in exc.errors()[:5]
                )
                continue
            self.last_usage = usage
            return self._to_result(output, text, usage)

        raise LLMParseError(f"LLM 解析失败: {last_error}")

    def _to_result(self, output: LLMOutput, text: str, usage: dict) -> ParseResult:
        strategy = output.strategy
        strategy.text = text

        df = load_scan()
        known = set(df["industry"].dropna().astype(str))
        notes = list(output.notes)

        industries, bad_inc = _normalize_list(strategy.universe.industries, known)
        excludes, bad_exc = _normalize_list(strategy.universe.exclude_industries, known)
        strategy.universe.industries = industries
        strategy.universe.exclude_industries = excludes
        if bad_inc:
            notes.append("未匹配行业：" + "、".join(bad_inc))
        if bad_exc:
            notes.append("未匹配排除行业：" + "、".join(bad_exc))

        name_to_code = {
            str(name): str(code)
            for code, name in zip(df.index.astype(str), df["name"].astype(str))
        }
        holdings, hold_notes = _resolve_holdings(strategy, name_to_code)
        strategy.constraints.holdings_exclude = holdings
        notes.extend(hold_notes)

        normalized_ambiguities: list[dict] = []
        seen_kinds: set[str] = set()
        for amb in output.ambiguities:
            if not isinstance(amb, dict):
                continue
            kind = canonical_slot(str(amb.get("slot", "")), str(amb.get("type", "")))
            if kind is None or kind in seen_kinds:
                continue
            seen_kinds.add(kind)
            item = dict(amb)
            item["slot"] = CANONICAL_SLOT_LABELS[kind]
            normalized_ambiguities.append(item)

        return ParseResult(
            strategy=strategy,
            notes=list(dict.fromkeys(notes)),
            ambiguities=normalized_ambiguities,
            unsupported=list(dict.fromkeys(output.unsupported)),
            recognized=list(dict.fromkeys(_describe_strategy(strategy))),
            source="llm",
            meta={"usage": usage, "model": usage.get("model")},
        )

    # ------------------------------------------------------------------
    # 阶段 6.5：LLM 修订判定（hybrid 模式兜底）
    # ------------------------------------------------------------------
    def parse_revision(self, previous: Strategy, text: str) -> RevisionOutput:
        system = self.revision_prompt or build_revision_prompt()
        user = (
            "上一版策略：" + json.dumps(previous.model_dump(), ensure_ascii=False) +
            "\n用户新话语：" + str(text)
        )
        last_error = ""
        for attempt in range(2):
            payload = user
            if attempt == 1:
                payload = (
                    user + f"\n\n[上一次输出未通过校验：{last_error}]\n"
                    "请严格按上述 schema 重新输出 JSON，只输出 JSON 对象。"
                )
            try:
                data, usage = self.client.chat_json(system, payload, max_tokens=1500)
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                continue
            try:
                output = RevisionOutput.model_validate(data)
            except ValidationError as exc:
                last_error = "; ".join(
                    f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}"
                    for e in exc.errors()[:5]
                )
                continue
            if output.is_revision and output.revised_strategy is None:
                last_error = "is_revision=true 但 revised_strategy 为空"
                continue
            if output.is_revision and output.revised_strategy is not None:
                output.revised_strategy.text = str(text)
                output.revised_strategy.query_type = "followup"
            self.last_usage = usage
            return output
        raise LLMParseError(f"LLM 修订解析失败: {last_error}")


@lru_cache(maxsize=1)
def get_llm_parser() -> LLMParser:
    return LLMParser()


def reset_llm_parser() -> None:
    """清除缓存的解析器实例（API key / 配置变更后调用）。"""
    get_llm_parser.cache_clear()


__all__ = [
    "LLMParseError", "LLMParser", "LLMOutput", "RevisionOutput",
    "build_system_prompt", "build_revision_prompt",
    "get_llm_parser", "reset_llm_parser",
]
