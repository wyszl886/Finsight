"""阶段 4：歧义影响度分析与澄清问题生成。

思路：
1. 对 ParseResult.ambiguities 中的每条歧义（术语 / 定义口径 / 比较基准 / 数量），
   生成两种（或多种）可执行候选策略；
2. 分别用 screen() 执行，计算两个候选结果集的 Jaccard 相似度；
3. 只有 Jaccard < 阈值（默认 0.8）才追问，按影响度（1-Jaccard）从大到小排序，
   一次最多追问 max_questions（默认 2）个问题；
4. 支持把用户回答（选项 key 或自然语言关键词）合并回策略。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..nlu.normalize import CANONICAL_SLOT_LABELS, canonical_slot
from ..nlu.rules import ParseResult
from ..schema import Condition, Ranking, Strategy
from ..tools.screen import screen

DEFAULT_JACCARD_THRESHOLD = 0.8
DEFAULT_MAX_QUESTIONS = 2
MIN_RESULTS_FOR_COMPARE = 1


@dataclass
class ClarificationOption:
    key: str
    label: str
    strategy: Strategy
    n_results: int = 0
    codes: frozenset[str] = field(default_factory=frozenset)

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "label": self.label, "n_results": self.n_results}


@dataclass
class ClarificationQuestion:
    slot: str
    type: str
    question: str
    options: list[ClarificationOption]
    default_key: str
    jaccard: float
    impact: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "type": self.type,
            "question": self.question,
            "options": [o.to_dict() for o in self.options],
            "default_key": self.default_key,
            "jaccard": round(self.jaccard, 4),
            "impact": round(self.impact, 4),
        }


@dataclass
class ClarifyDecision:
    questions: list[ClarificationQuestion] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    threshold: float = DEFAULT_JACCARD_THRESHOLD
    max_questions: int = DEFAULT_MAX_QUESTIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "questions": [q.to_dict() for q in self.questions],
            "skipped": self.skipped,
            "threshold": self.threshold,
            "max_questions": self.max_questions,
        }


# ---------------------------------------------------------------------------
# 候选策略构造
# ---------------------------------------------------------------------------

def _clone(strategy: Strategy) -> Strategy:
    return strategy.model_copy(deep=True)


def _has_condition(strategy: Strategy, field_name: str, op: str | None = None,
                   value: Any = None, text_contains: str | None = None) -> bool:
    for c in strategy.conditions:
        if c.field != field_name:
            continue
        if op is not None and c.op != op:
            continue
        if value is not None and str(c.value) != str(value):
            continue
        if text_contains is not None and text_contains not in (c.text or ""):
            continue
        return True
    return False


def _ensure_condition(strategy: Strategy, field_name: str, op: str, value: Any, text: str) -> None:
    if not _has_condition(strategy, field_name, op, value):
        strategy.conditions.append(
            Condition(field=field_name, op=op, value=value, text=text)
        )


def _remove_conditions(strategy: Strategy, predicate) -> None:
    strategy.conditions = [c for c in strategy.conditions if not predicate(c)]


def _slot_key(slot: str, typ: str) -> str:
    """把中文/英文槽位名统一映射为内部规则键（未知返回 unknown）。"""
    return canonical_slot(slot, typ) or "unknown"


def _option_variants(base: Strategy, ambiguity: dict[str, Any]) -> tuple[list[ClarificationOption], str] | None:
    """根据歧义槽位构造候选策略。返回 (options, default_key)；未知歧义返回 None。"""
    kind = _slot_key(ambiguity.get("slot", ""), ambiguity.get("type", ""))
    text = base.text or ""

    if kind == "cheap":
        a = _clone(base)
        _ensure_condition(a, "pe", "lte", 30, "便宜：市盈率 ≤ 30")

        b = _clone(base)
        _remove_conditions(b, lambda c: c.field == "pe" and c.op in {"lte", "lt"}
                           and ("便宜" in (c.text or "") or (float(c.value) == 30 and "便宜" in text)))
        if b.constraints.max_price is None:
            b.constraints.max_price = 10.0
        return (
            [
                ClarificationOption("low_pe", "低市盈率（PE ≤ 30）", a),
                ClarificationOption("low_price", "低股价（股价 ≤ 10 元）", b),
            ],
            "low_pe",
        )

    if kind == "steady":
        a = _clone(base)
        _ensure_condition(a, "vol_20_pct", "lte", 30, "稳：20日波动率 ≤ 30%")
        a.risk.exclude_high = False

        b = _clone(base)
        _remove_conditions(b, lambda c: c.field == "vol_20_pct" and c.op in {"lte", "lt"}
                           and float(c.value) == 30)
        b.risk.exclude_high = True

        both = _clone(base)
        _ensure_condition(both, "vol_20_pct", "lte", 30, "稳：20日波动率 ≤ 30%")
        both.risk.exclude_high = True
        return (
            [
                ClarificationOption("low_vol", "低波动（20日波动率 ≤ 30%）", a),
                ClarificationOption("low_risk", "低风险（排除高危红旗）", b),
                ClarificationOption("both", "两者都启用（默认）", both),
            ],
            "both",
        )

    if kind == "leader":
        a = _clone(base)
        _ensure_condition(a, "total_mv_yi", "gte", 500, "龙头：市值 ≥ 500 亿")
        _ensure_condition(a, "roe", "gte", 10, "龙头：ROE ≥ 10%")

        b = _clone(base)
        _remove_conditions(b, lambda c: "龙头" in (c.text or ""))
        _ensure_condition(b, "score_pct", "gte", 80, "龙头：综合得分前 20%（score_pct ≥ 80）")
        return (
            [
                ClarificationOption("large_quality", "市值 ≥ 500 亿 且 ROE ≥ 10%", a),
                ClarificationOption("score_top20", "综合得分前 20%（score_pct ≥ 80）", b),
            ],
            "large_quality",
        )

    if kind == "period":
        a = _clone(base)
        a.ranking = Ranking(by="ret_5_pct", order="desc")

        b = _clone(base)
        if b.ranking is None:
            b.ranking = Ranking(by="ret_60_pct", order="desc")
        else:
            b.ranking = b.ranking.model_copy(update={"by": "ret_60_pct", "order": "desc"})
        return (
            [
                ClarificationOption("5d", "近 5 日涨幅", a),
                ClarificationOption("60d", "近 60 日涨幅（默认）", b),
            ],
            "60d",
        )

    if kind == "quantity":
        a = _clone(base)
        a.limit = 5
        b = _clone(base)
        b.limit = 10
        return (
            [
                ClarificationOption("5", "5 只", a),
                ClarificationOption("10", "10 只（默认）", b),
            ],
            "10",
        )

    return None


_QUESTION_TEXT = {
    "cheap": "“便宜”是指低市盈率，还是低股价？",
    "steady": "“稳”更偏向低波动，还是低风险？",
    "leader": "“龙头”按哪种口径定义？",
    "period": "涨幅排序按哪个周期？",
    "quantity": "想找几只？",
}


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def analyze_ambiguities(
    result: ParseResult,
    threshold: float = DEFAULT_JACCARD_THRESHOLD,
    max_questions: int = DEFAULT_MAX_QUESTIONS,
) -> ClarifyDecision:
    """对解析结果里的歧义做影响度评估，返回需要追问的问题列表。"""
    decision = ClarifyDecision(threshold=threshold, max_questions=max_questions)
    base = result.strategy
    seen_kinds: set[str] = set()
    questions: list[ClarificationQuestion] = []

    for amb in result.ambiguities or []:
        raw_slot = str(amb.get("slot", ""))
        typ = str(amb.get("type", ""))
        kind = _slot_key(raw_slot, typ)
        if kind == "unknown":
            decision.skipped.append({"slot": raw_slot, "type": typ, "reason": "未知歧义类型"})
            continue
        # 按标准化 kind 去重：LLM 的“涨幅”与规则的“涨幅周期”只算同一个歧义
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)

        slot = CANONICAL_SLOT_LABELS[kind]
        canonical_amb = dict(amb)
        canonical_amb["slot"] = slot
        variants = _option_variants(base, canonical_amb)
        if variants is None:
            decision.skipped.append({"slot": slot, "type": typ, "reason": "未知歧义类型"})
            continue

        options, default_key = variants
        for opt in options:
            try:
                res = screen(opt.strategy)
                opt.codes = frozenset(res.table.index.astype(str))
                opt.n_results = res.n_returned
            except Exception as exc:  # noqa: BLE001
                opt.codes = frozenset()
                opt.n_results = 0
                decision.skipped.append({
                    "slot": slot, "type": typ, "reason": f"候选执行失败: {exc}"[:120],
                })

        # 比较前两个“解释型”候选（steady 的第三个 both 是默认合并值）
        a, b = options[0].codes, options[1].codes
        jac = _jaccard(a, b)
        if jac >= threshold:
            decision.skipped.append({
                "slot": slot, "type": typ,
                "jaccard": round(jac, 4),
                "reason": "两种解释结果差异不足，不追问",
            })
            continue

        questions.append(ClarificationQuestion(
            slot=slot,
            type=typ,
            question=_QUESTION_TEXT.get(kind, f"“{slot}”有歧义，请选择一种解释："),
            options=options,
            default_key=default_key,
            jaccard=jac,
            impact=1.0 - jac,
        ))

    questions.sort(key=lambda q: (q.jaccard, q.slot))
    decision.questions = questions[:max_questions]
    for q in questions[max_questions:]:
        decision.skipped.append({
            "slot": q.slot, "type": q.type, "jaccard": round(q.jaccard, 4),
            "reason": f"超过最大追问数 {max_questions}",
        })
    return decision


# ---------------------------------------------------------------------------
# 回答匹配与合并
# ---------------------------------------------------------------------------

_ANSWER_KEYWORDS: dict[str, dict[str, list[str]]] = {
    "cheap": {
        "low_pe": ["低市盈率", "市盈率", "pe", "估值低", "看估值"],
        "low_price": ["低股价", "股价", "价格", "便宜价"],
    },
    "steady": {
        "low_vol": ["低波动", "波动率", "波动小", "波动"],
        "low_risk": ["低风险", "风险", "排雷", "红旗", "安全"],
        "both": ["都要", "两个都", "两者都", "全部", "都启用", "都"],
    },
    "leader": {
        "large_quality": ["500", "大市值", "绝对", "市值和roe", "都满足"],
        "score_top20": ["前20", "得分", "排名", "评分", "综合", "20%"],
    },
    "period": {
        "5d": ["5日", "五日", "一周", "一周涨幅", "短期"],
        "60d": ["60日", "六十日", "三个月", "季度", "中期", "长期"],
    },
    "quantity": {
        "5": ["五只", "5只", "五个", "5个"],
        "10": ["十只", "10只", "十个", "10个"],
    },
}


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).lower()


def match_answer(question: ClarificationQuestion, text: str) -> str | None:
    """把用户回答匹配到某个选项 key；匹配不到返回 None。"""
    raw = _compact(text)
    if not raw:
        return None
    kind = _slot_key(question.slot, question.type)

    if kind == "quantity":
        m = re.search(r"([0-9]+|[一二两三四五六七八九十]+)\s*(?:只|个|支)", raw)
        if m:
            token = m.group(1)
            from ..nlu.rules import _cn_to_int
            num = _cn_to_int(token)
            if num is not None:
                for opt in question.options:
                    if str(opt.key) == str(num):
                        return opt.key
                return None

    # 先匹配选项 key / 完整标签
    for opt in question.options:
        if len(opt.key) >= 3 and opt.key.lower() in raw:
            return opt.key
        label = _compact(opt.label)
        label_core = label.split("（")[0]
        if label_core and label_core in raw:
            return opt.key

    # 再匹配关键词
    for opt in question.options:
        for kw in _ANSWER_KEYWORDS.get(kind, {}).get(opt.key, []):
            if _compact(kw) in raw:
                return opt.key
    return None


def apply_clarification(
    base: Strategy,
    slot: str,
    option_key: str,
    typ: str = "",
) -> Strategy | None:
    """把某个澄清问题的选项合并进策略；找不到对应选项返回 None。"""
    variants = _option_variants(base, {"slot": slot, "type": typ})
    if variants is None:
        return None
    options, _ = variants
    for opt in options:
        if opt.key == option_key:
            return opt.strategy
    return None


def option_label(slot: str, option_key: str, typ: str = "") -> str:
    variants = _option_variants(Strategy(), {"slot": slot, "type": typ})
    # 标签与具体策略无关，优先从已有选项里找；找不到就返回 key
    if variants:
        for opt in variants[0]:
            if opt.key == option_key:
                return opt.label
    return option_key


__all__ = [
    "ClarificationOption", "ClarificationQuestion", "ClarifyDecision",
    "DEFAULT_JACCARD_THRESHOLD", "DEFAULT_MAX_QUESTIONS",
    "analyze_ambiguities", "apply_clarification", "match_answer",
]
