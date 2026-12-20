"""混合解析器：规则 + LLM。

- rules：只用规则（离线、可复现）
- llm：只用 LLM（评测对照）
- hybrid：LLM 为主，规则补全显式条件；LLM 失败时回落到规则
"""
from __future__ import annotations

from ..schema import Strategy
from .industry import INDUSTRY_ALIASES
from .llm_parser import get_llm_parser
from .normalize import CANONICAL_SLOT_LABELS, canonical_slot
from .rules import ParseResult, parse


def _norm_value(value) -> str:
    if isinstance(value, list):
        return "[" + ",".join(
            f"{float(x):g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)
            for x in value
        ) + "]"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):g}"
    return str(value)


def _op_family(op: str) -> str:
    """把严格/非严格比较归到同一族，便于混合解析去重。"""
    return {"lt": "lt_lte", "lte": "lt_lte", "gt": "gt_gte", "gte": "gt_gte"}.get(op, op)


def merge_results(rule_res: ParseResult, llm_res: ParseResult) -> ParseResult:
    rule = rule_res.strategy
    llm = llm_res.strategy
    data = llm.model_dump()

    # 条件：LLM 结果为主，规则层抽到的显式条件补全并覆盖同义比较
    conditions = list(data["conditions"])
    index_by_key = {
        (c["field"], _op_family(c["op"]), _norm_value(c["value"])): idx
        for idx, c in enumerate(conditions)
    }
    for cond in rule.conditions:
        key = (cond.field, _op_family(cond.op), _norm_value(cond.value))
        if key in index_by_key:
            # 同字段同阈值：用规则层的显式写法（如 lte 覆盖 lt）
            conditions[index_by_key[key]] = cond.model_dump()
        else:
            index_by_key[key] = len(conditions)
            conditions.append(cond.model_dump())
    data["conditions"] = conditions[:10]

    # 股票池
    universe = data["universe"]
    merged_excludes = set(universe.get("exclude_industries", [])) | set(rule.universe.exclude_industries)
    universe["industries"] = sorted(
        (set(universe.get("industries", [])) | set(rule.universe.industries)) - merged_excludes
    )
    universe["exclude_industries"] = sorted(merged_excludes)
    if set(rule.universe.boards) != {"main", "gem", "star"}:
        universe["boards"] = list(rule.universe.boards)
    universe["exclude_st"] = bool(universe.get("exclude_st", True) or rule.universe.exclude_st)
    universe["exclude_bj"] = bool(universe.get("exclude_bj", True) or rule.universe.exclude_bj)

    # 风险
    risk = data["risk"]
    risk["exclude_high"] = bool(risk.get("exclude_high") or rule.risk.exclude_high)
    risk["exclude_medium"] = bool(risk.get("exclude_medium") or rule.risk.exclude_medium)
    if risk["exclude_high"]:
        risk["max_high"] = min(int(risk.get("max_high", 0)), int(rule.risk.max_high or 0))

    # 个人约束：规则的显式数字优先
    constraints = data["constraints"]
    if rule.constraints.max_price is not None:
        constraints["max_price"] = rule.constraints.max_price
    if rule.constraints.budget is not None:
        constraints["budget"] = rule.constraints.budget
    if rule.constraints.min_amount_yi is not None and constraints.get("min_amount_yi") is None:
        constraints["min_amount_yi"] = rule.constraints.min_amount_yi
    constraints["holdings_exclude"] = list(dict.fromkeys(
        list(constraints.get("holdings_exclude", [])) + list(rule.constraints.holdings_exclude)
    ))
    # 股价上限已由 constraints.max_price 表达时，去掉同义的价格条件
    if constraints.get("max_price") is not None:
        max_price = float(constraints["max_price"])
        data["conditions"] = [
            c for c in data["conditions"]
            if not (
                c.get("field") == "price"
                and c.get("op") in {"lt", "lte", "eq"}
                and isinstance(c.get("value"), (int, float))
                and abs(float(c["value"]) - max_price) < 1e-9
            )
        ]

    # 排序与数量
    if data.get("ranking") is None and rule.ranking is not None:
        data["ranking"] = rule.ranking.model_dump()
    if rule_res.meta.get("limit_explicit"):
        data["limit"] = rule.limit

    data["text"] = rule.text or llm.text or data.get("text", "")
    merged = Strategy.model_validate(data)

    # 规则层已经成功解析出的行业别名/行业：丢弃 LLM 针对同一对象给出的误报 unsupported
    resolved_industries = set(rule.universe.industries) | set(rule.universe.exclude_industries)
    resolved_terms = set(resolved_industries)
    resolved_terms.update(rule_res.meta.get("industry_terms", []) or [])
    for alias, canon in INDUSTRY_ALIASES.items():
        if alias in (rule.text or "") and any(x in resolved_industries for x in canon):
            resolved_terms.add(alias)
    llm_unsupported = [
        msg for msg in llm_res.unsupported
        if not any(term and term in msg for term in resolved_terms)
    ]
    unsupported = list(dict.fromkeys(list(rule_res.unsupported) + list(llm_unsupported)))

    ambiguities = []
    seen_kinds = set()
    for amb in list(rule_res.ambiguities) + list(llm_res.ambiguities):
        kind = canonical_slot(str(amb.get("slot", "")), str(amb.get("type", "")))
        if kind is None or kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        normalized = dict(amb)
        normalized["slot"] = CANONICAL_SLOT_LABELS[kind]
        ambiguities.append(normalized)
    notes = list(dict.fromkeys(
        list(llm_res.notes) + list(rule_res.notes) + ["混合解析：LLM + 规则校验/补全"]
    ))
    recognized = list(dict.fromkeys(list(llm_res.recognized) + list(rule_res.recognized)))

    return ParseResult(
        strategy=merged,
        notes=notes,
        ambiguities=ambiguities,
        unsupported=unsupported,
        recognized=recognized,
        source="hybrid",
        meta={"rule": rule_res.meta, "llm": llm_res.meta},
    )


def parse_hybrid(
    text: str,
    llm_parser=None,
    mode: str = "hybrid",
) -> ParseResult:
    """mode: rules / llm / hybrid。hybrid 失败时自动回落到规则。"""
    if mode not in {"rules", "llm", "hybrid"}:
        raise ValueError(f"未知解析模式: {mode}")
    rule_res = parse(text)
    if mode == "rules":
        return rule_res

    parser = llm_parser or get_llm_parser()
    if mode == "llm":
        return parser.parse(text)

    try:
        llm_res = parser.parse(text)
    except Exception as exc:  # noqa: BLE001
        rule_res.notes.append(f"LLM 解析失败，已回退规则：{str(exc)[:160]}")
        return rule_res

    return merge_results(rule_res, llm_res)


__all__ = ["merge_results", "parse_hybrid"]
