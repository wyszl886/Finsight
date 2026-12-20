"""阶段 4：多轮增量修订。

在上一版 Strategy 上做最小 diff，而不是把追问当成新查询：
- 数量：只要 5 只 / 多找几只 / 太多了
- 排序：按涨幅排序 / 按 5 日涨幅排序 / 按 ROE 排序
- 行业：不要银行 / 只看半导体
- 风险：排除风险 / 不要高风险
- 估值松紧：太贵了 / 再便宜点 / 放宽一点
- 条件增删：再加上 ROE 大于 10 / 去掉市盈率条件
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..nlu.rules import _cn_to_int, _normalize, parse
from ..schema import Condition, Strategy

FIELD_WORDS: list[tuple[str, str]] = [
    ("市盈率", "pe"), ("pe", "pe"),
    ("市净率", "pb"), ("pb", "pb"),
    ("净资产收益率", "roe"), ("roe", "roe"),
    ("毛利率", "gross_margin"),
    ("净利润", "profit_yoy"), ("净利", "profit_yoy"), ("营收", "revenue_yoy"),
    ("营业收入", "revenue_yoy"),
    ("市值", "total_mv_yi"),
    ("波动率", "vol_20_pct"), ("波动", "vol_20_pct"),
    ("换手", "turnover_20"),
    ("股权质押", "pledge_ratio"), ("质押", "pledge_ratio"),
    ("商誉", "goodwill_ratio"),
]

FIELD_LABELS = {
    "pe": "市盈率", "pb": "市净率", "roe": "ROE", "total_mv_yi": "市值",
    "vol_20_pct": "20日波动率", "turnover_20": "换手率", "gross_margin": "毛利率",
    "profit_yoy": "净利润同比", "revenue_yoy": "营收同比",
}

ADD_CUES = ["再加上", "再加", "加上", "还要", "并且", "同时", "另外", "再要求", "加个条件"]
REMOVE_WORDS = ["去掉", "删掉", "取消", "移除"]
INCLUDE_CUES = ["只看", "只要", "换成", "改成", "限定在", "转向"]


@dataclass
class RevisionResult:
    changed: bool
    strategy: Strategy
    changes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    ambiguities: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed": self.changed,
            "strategy": self.strategy.model_dump(),
            "changes": self.changes,
            "notes": self.notes,
            "unsupported": self.unsupported,
            "ambiguities": self.ambiguities,
            "meta": self.meta,
        }


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _cond_label(field_name: str, op: str, value: Any) -> str:
    label = FIELD_LABELS.get(field_name, field_name)
    if op == "between" and isinstance(value, list):
        return f"{label} {value[0]:g}–{value[1]:g}"
    symbol = {"lte": "≤", "lt": "<", "gte": "≥", "gt": ">", "eq": "="}.get(op, op)
    return f"{label} {symbol} {_fmt_num(value)}"


def _set_condition_text(cond: Condition) -> None:
    cond.text = _cond_label(cond.field, cond.op, cond.value)


def _tighten_conditions(strategy: Strategy, factor: float, label: str) -> list[str]:
    """收紧估值条件：PE/PB 上限或股价上限乘以 factor（<1 收紧，>1 放宽）。"""
    changes: list[str] = []
    for cond in strategy.conditions:
        if cond.field not in {"pe", "pb"}:
            continue
        if cond.op not in {"lte", "lt"}:
            continue
        old = float(cond.value)
        new = round(old * factor, 2)
        if new <= 0:
            continue
        if new != old:
            cond.value = new
            _set_condition_text(cond)
            changes.append(f"{label}：{FIELD_LABELS.get(cond.field, cond.field)} 上限 {old:g} → {new:g}")
    if strategy.constraints.max_price is not None:
        old = float(strategy.constraints.max_price)
        new = round(old * factor, 2)
        if new > 0 and new != old:
            strategy.constraints.max_price = new
            changes.append(f"{label}：股价上限 {old:g} → {new:g}")
    return changes


def _parse_quantity(text: str) -> tuple[int | None, str]:
    """提取数量修订。返回 (新数量, 说明后缀)。"""
    m = re.match(
        r"^(?:那|就|再|还是)?(?:给我|帮我)?(?:找|来|要|选|推荐|挑)?\s*"
        r"(\d+|[一二两三四五六七八九十]+)\s*(?:只|个|支)(?:吧|就行|好了?)?$",
        text,
    )
    if m:
        n = _cn_to_int(m.group(1))
        if n:
            return n, ""

    m = re.search(
        r"(?:改成|改为|换成|调整为|增加到|减少到|只要|只留|只看|只找|就找|再找|再要|再来|"
        r"多找|少找|多来|少来|只要)\s*(\d+|[一二两三四五六七八九十]+)\s*(?:只|个|支)",
        text,
    )
    if m:
        n = _cn_to_int(m.group(1))
        if n:
            return n, ""

    if re.search(r"(?:多找|多来|再多|再找|增加)\s*(?:几|一)?(?:只|个|支|点)", text):
        return "more", ""
    if re.search(r"(?:少找|少来|减少|少一?点)\s*(?:几|一)?(?:只|个|支|点)", text):
        return "fewer", ""
    if any(w in text for w in ["太多了", "太多"]):
        return "fewer", ""
    if any(w in text for w in ["太少了", "不够"]):
        return "more", ""
    return None, ""


def _has_ranking_cue(text: str) -> bool:
    return any(w in text for w in [
        "排序", "涨幅最大", "涨幅最高", "涨得最好", "从低到高", "从高到低",
        "由低到高", "由高到低", "升序", "降序",
    ])


def _has_tighten_cue(text: str) -> bool:
    return any(w in text for w in [
        "太贵", "贵了", "还是贵", "贵了点", "再便宜", "便宜点", "便宜一点",
        "更便宜", "降低一点", "低一点", "有点贵", "有些贵", "偏贵", "有点高",
    ])


def _has_loosen_cue(text: str) -> bool:
    return any(w in text for w in [
        "放宽", "松一点", "别太严", "太严", "可以贵", "贵一点也行", "贵点也行",
        "提高一点", "高一点也行",
    ])


def revise(previous: Strategy | None, text: str) -> RevisionResult:
    """尝试把 text 当作上一版策略的修订；没有修订意图时 changed=False。"""
    if previous is None:
        return RevisionResult(changed=False, strategy=Strategy())

    raw = _normalize(text).strip()
    if not raw:
        return RevisionResult(changed=False, strategy=previous.model_copy(deep=True))

    strategy = previous.model_copy(deep=True)
    changes: list[str] = []
    notes: list[str] = []
    unsupported: list[str] = []
    lower = raw.lower()

    # 先解析一次，用于提取排名/行业/条件等结构化片段（失败则跳过）
    parsed = parse(text)
    unsupported = list(dict.fromkeys(parsed.unsupported))

    # ------------------------------------------------------------------
    # 1) 数量
    # ------------------------------------------------------------------
    qty, _ = _parse_quantity(raw)
    if qty == "more":
        new_limit = min(50, max(strategy.limit + 5, strategy.limit * 2))
        if new_limit != strategy.limit:
            changes.append(f"数量：{strategy.limit} 只 → {new_limit} 只")
            strategy.limit = new_limit
    elif qty == "fewer":
        new_limit = max(1, strategy.limit // 2)
        if new_limit != strategy.limit:
            changes.append(f"数量：{strategy.limit} 只 → {new_limit} 只")
            strategy.limit = new_limit
    elif isinstance(qty, int):
        new_limit = max(1, min(50, qty))
        if new_limit != strategy.limit:
            changes.append(f"数量：{strategy.limit} 只 → {new_limit} 只")
            strategy.limit = new_limit

    # ------------------------------------------------------------------
    # 2) 排序
    # ------------------------------------------------------------------
    # 只有“纯排序修订”才更新旧策略的排序；带行业/条件的完整句按新查询处理
    ranking_is_pure_revision = (
        not parsed.strategy.universe.industries
        and not parsed.strategy.universe.exclude_industries
        and not parsed.strategy.conditions
    )
    if _has_ranking_cue(raw) and parsed.strategy.ranking is not None and ranking_is_pure_revision:
        new_rank = parsed.strategy.ranking
        old = strategy.ranking
        if old is None or old.by != new_rank.by or old.order != new_rank.order:
            strategy.ranking = new_rank
            field_label = FIELD_LABELS.get(new_rank.by, new_rank.by)
            order_label = "升序" if new_rank.order == "asc" else "降序"
            changes.append(f"排序：按 {field_label} {order_label}")

    # ------------------------------------------------------------------
    # 3) 行业排除 / 限定
    # ------------------------------------------------------------------
    exclude_inds = list(parsed.strategy.universe.exclude_industries)
    if exclude_inds:
        added = [x for x in exclude_inds if x not in strategy.universe.exclude_industries]
        if added:
            strategy.universe.exclude_industries = sorted(
                set(strategy.universe.exclude_industries) | set(added)
            )
            changes.append("排除行业：" + "、".join(added))
        removed = [x for x in exclude_inds if x in strategy.universe.industries]
        if removed:
            strategy.universe.industries = [
                x for x in strategy.universe.industries if x not in removed
            ]

    if any(cue in raw for cue in INCLUDE_CUES) and parsed.strategy.universe.industries \
            and not exclude_inds and qty is None:
        include_inds = list(parsed.strategy.universe.industries)
        if include_inds != strategy.universe.industries:
            strategy.universe.industries = sorted(set(include_inds))
            strategy.universe.exclude_industries = [
                x for x in strategy.universe.exclude_industries if x not in include_inds
            ]
            changes.append("限定行业：" + "、".join(include_inds))

    # ------------------------------------------------------------------
    # 4) 风险开关
    # ------------------------------------------------------------------
    if any(w in raw for w in ["风险", "踩雷", "排雷"]):
        if any(w in raw for w in ["不要", "排除", "去掉", "太高", "太大", "别要"]):
            if not strategy.risk.exclude_high:
                strategy.risk.exclude_high = True
                changes.append("风险：开启排除高危红旗")

    # ------------------------------------------------------------------
    # 5) 估值松紧 / 股价松紧
    # ------------------------------------------------------------------
    price_mentioned = any(w in raw for w in ["股价", "价格", "价位", "单价"])
    price_tighten = price_mentioned and any(w in raw for w in ["低", "便宜", "降", "少"])
    price_loosen = price_mentioned and any(w in raw for w in ["高", "贵", "放宽", "多", "升"])

    if price_tighten or price_loosen:
        old = strategy.constraints.max_price
        if old is None:
            new = 10.0 if price_tighten else 30.0
            strategy.constraints.max_price = new
            changes.append(f"新增条件：股价 ≤ {new:g} 元")
        else:
            new = round(float(old) * (0.8 if price_tighten else 1.25), 2)
            if new > 0 and new != old:
                strategy.constraints.max_price = new
                label = "收紧股价" if price_tighten else "放宽股价"
                changes.append(f"{label}：股价上限 {old:g} → {new:g}")
    elif _has_tighten_cue(raw):
        got = _tighten_conditions(strategy, 0.8, "收紧估值")
        if got:
            changes.extend(got)
        else:
            if not any(c.field == "pe" for c in strategy.conditions):
                strategy.conditions.append(Condition(
                    field="pe", op="lte", value=20, text="市盈率 ≤ 20",
                ))
                changes.append("新增条件：市盈率 ≤ 20")
    elif _has_loosen_cue(raw):
        changes.extend(_tighten_conditions(strategy, 1.25, "放宽估值"))

    # ------------------------------------------------------------------
    # 6) 追加条件
    # ------------------------------------------------------------------
    if any(cue in raw for cue in ADD_CUES):
        existing = {(c.field, c.op, str(c.value)) for c in strategy.conditions}
        for cond in parsed.strategy.conditions:
            key = (cond.field, cond.op, str(cond.value))
            if key not in existing:
                strategy.conditions.append(cond.model_copy(deep=True))
                existing.add(key)
                changes.append("新增条件：" + (cond.text or _cond_label(cond.field, cond.op, cond.value)))
        parsed_u = parsed.strategy.universe
        if set(parsed_u.boards) != {"main", "gem", "star"}:
            merged = [b for b in parsed_u.boards if b not in strategy.universe.boards]
            if merged:
                strategy.universe.boards = merged + [
                    b for b in strategy.universe.boards if b not in merged
                ]
                changes.append("板块：" + "、".join(merged))
        if parsed_u.industries:
            merged = [x for x in parsed_u.industries if x not in strategy.universe.industries]
            if merged:
                strategy.universe.industries = sorted(set(strategy.universe.industries) | set(merged))
                changes.append("追加行业：" + "、".join(merged))
        if parsed.strategy.risk.exclude_high and not strategy.risk.exclude_high:
            strategy.risk.exclude_high = True
            changes.append("风险：开启排除高危红旗")
        pc = parsed.strategy.constraints
        if pc.max_price is not None and pc.max_price != strategy.constraints.max_price:
            strategy.constraints.max_price = pc.max_price
            changes.append(f"股价上限：≤ {pc.max_price:g} 元")
        if pc.budget is not None and pc.budget != strategy.constraints.budget:
            strategy.constraints.budget = pc.budget
            changes.append(f"预算：{pc.budget:g} 元")

    # ------------------------------------------------------------------
    # 7) 移除条件 / 排序
    # ------------------------------------------------------------------
    remove_cue = any(w in raw for w in REMOVE_WORDS) or (
        "不要" in raw and not exclude_inds
    )
    if remove_cue:
        if "排序" in raw and strategy.ranking is not None:
            strategy.ranking = None
            changes.append("移除排序")
        matched_fields: list[str] = []
        for word, field_name in FIELD_WORDS:
            if word in lower or word in raw:
                matched_fields.append(field_name)
        matched_fields = list(dict.fromkeys(matched_fields))
        for field_name in matched_fields:
            removed = [c for c in strategy.conditions if c.field == field_name]
            if removed:
                strategy.conditions = [c for c in strategy.conditions if c.field != field_name]
                for c in removed:
                    changes.append("移除条件：" + (c.text or _cond_label(c.field, c.op, c.value)))
            if field_name == "pe" and strategy.constraints.max_price is not None:
                old = strategy.constraints.max_price
                strategy.constraints.max_price = None
                changes.append(f"移除条件：股价上限 {old:g}")
            if field_name == "total_mv_yi" and strategy.constraints.budget is not None:
                strategy.constraints.budget = None
                changes.append("移除预算约束")

    if not changes:
        return RevisionResult(
            changed=False,
            strategy=previous.model_copy(deep=True),
            notes=notes,
            unsupported=unsupported,
        )

    strategy.query_type = "followup"
    strategy.text = text
    notes.append("增量修订：" + "；".join(changes))
    return RevisionResult(
        changed=True,
        strategy=strategy,
        changes=changes,
        notes=notes,
        unsupported=unsupported,
        ambiguities=list(parsed.ambiguities),
        meta={"changes": changes},
    )


def describe_changes(previous: Strategy, updated: Strategy) -> list[str]:
    """比较两版策略，生成中文变更说明（供 LLM 修订结果使用）。"""
    changes: list[str] = []

    def cond_text(c: Condition) -> str:
        return c.text or _cond_label(c.field, c.op, c.value)

    def cond_sig(c: Condition) -> tuple:
        try:
            val = json.dumps(c.value, sort_keys=True, ensure_ascii=False)
        except TypeError:
            val = str(c.value)
        return (c.field, c.op, val)

    old_remaining = list(previous.conditions)
    for nc in updated.conditions:
        match = next((oc for oc in old_remaining if cond_sig(oc) == cond_sig(nc)), None)
        if match is not None:
            old_remaining.remove(match)
            continue
        same_field = [oc for oc in old_remaining if oc.field == nc.field]
        if len(same_field) == 1:
            oc = same_field[0]
            old_remaining.remove(oc)
            changes.append(f"调整条件：{cond_text(oc)} → {cond_text(nc)}")
        else:
            changes.append(f"新增条件：{cond_text(nc)}")
    for oc in old_remaining:
        changes.append(f"移除条件：{cond_text(oc)}")

    old_u, new_u = previous.universe, updated.universe
    added_inc = sorted(set(new_u.industries) - set(old_u.industries))
    removed_inc = sorted(set(old_u.industries) - set(new_u.industries))
    if added_inc:
        changes.append("限定行业：" + "、".join(added_inc))
    if removed_inc:
        changes.append("移除行业：" + "、".join(removed_inc))
    added_exc = sorted(set(new_u.exclude_industries) - set(old_u.exclude_industries))
    removed_exc = sorted(set(old_u.exclude_industries) - set(new_u.exclude_industries))
    if added_exc:
        changes.append("排除行业：" + "、".join(added_exc))
    if removed_exc:
        changes.append("取消排除行业：" + "、".join(removed_exc))
    if set(old_u.boards) != set(new_u.boards) or old_u.boards != new_u.boards:
        if sorted(old_u.boards) != sorted(new_u.boards):
            changes.append(
                f"板块：{'/'.join(old_u.boards)} → {'/'.join(new_u.boards)}"
            )

    if previous.ranking != updated.ranking:
        if updated.ranking is None:
            changes.append("移除排序")
        else:
            order = "升序" if updated.ranking.order == "asc" else "降序"
            changes.append(f"排序：按 {updated.ranking.by} {order}")

    if previous.limit != updated.limit:
        changes.append(f"数量：{previous.limit} 只 → {updated.limit} 只")

    old_r, new_r = previous.risk, updated.risk
    if old_r.exclude_high != new_r.exclude_high:
        changes.append("风险：排除高危红旗" + ("开启" if new_r.exclude_high else "关闭"))
    if old_r.exclude_medium != new_r.exclude_medium:
        changes.append("风险：排除中危红旗" + ("开启" if new_r.exclude_medium else "关闭"))

    old_c, new_c = previous.constraints, updated.constraints
    if old_c.max_price != new_c.max_price:
        if new_c.max_price is None:
            changes.append("移除股价上限")
        elif old_c.max_price is None:
            changes.append(f"新增条件：股价 ≤ {new_c.max_price:g} 元")
        else:
            changes.append(f"股价上限：{old_c.max_price:g} → {new_c.max_price:g}")
    if old_c.budget != new_c.budget:
        if new_c.budget is None:
            changes.append("移除预算约束")
        else:
            changes.append(f"预算：{new_c.budget:g} 元")
    if old_c.min_amount_yi != new_c.min_amount_yi:
        changes.append(
            "最低成交额：" + (f"{new_c.min_amount_yi:g} 亿" if new_c.min_amount_yi is not None else "移除")
        )
    added_hold = [x for x in new_c.holdings_exclude if x not in old_c.holdings_exclude]
    if added_hold:
        changes.append("排除持仓：" + "、".join(added_hold))
    return changes


def llm_revise(previous: Strategy, text: str, llm_parser=None) -> RevisionResult | None:
    """hybrid 模式兜底：让 LLM 判断是否修订并返回新版策略；失败/非修订返回 None。"""
    from ..nlu.llm_parser import get_llm_parser

    parser = llm_parser or get_llm_parser()
    try:
        output = parser.parse_revision(previous, text)
    except Exception:  # noqa: BLE001 - 修订失败按新查询继续处理
        return None
    if not output.is_revision or output.revised_strategy is None:
        return None
    updated = output.revised_strategy
    if updated.model_dump() == previous.model_dump():
        return None
    changes = describe_changes(previous, updated)
    if not changes:
        changes = list(output.changes) or ["策略已修订"]
    return RevisionResult(
        changed=True,
        strategy=updated,
        changes=changes,
        notes=list(output.notes),
        unsupported=[],
        ambiguities=[],
        meta={"source": "llm_revision"},
    )


__all__ = ["RevisionResult", "describe_changes", "llm_revise", "revise"]
