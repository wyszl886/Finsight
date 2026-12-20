"""阶段 4 验收：歧义影响度（Jaccard）与澄清问题生成/回答匹配。"""
import pytest

from agent.dialogue.clarify import (
    analyze_ambiguities,
    apply_clarification,
    match_answer,
)
from agent.nlu.rules import parse


def fields(strategy):
    return [c.field for c in strategy.conditions]


def test_cheap_ambiguity_asks_when_impact_large():
    result = parse("想找便宜的股票，找5只")
    decision = analyze_ambiguities(result)
    assert len(decision.questions) == 1
    q = decision.questions[0]
    assert q.slot == "便宜" and q.type == "term_ambiguity"
    assert q.default_key == "low_pe"
    assert q.jaccard < 0.8
    assert [o.key for o in q.options] == ["low_pe", "low_price"]
    assert all(o.n_results > 0 for o in q.options)


def test_ambiguity_skipped_when_results_similar():
    result = parse("想找便宜的股票，找5只")
    decision = analyze_ambiguities(result, threshold=0.01)
    assert decision.questions == []
    assert any(s.get("reason") == "两种解释结果差异不足，不追问" for s in decision.skipped)


def test_max_two_questions():
    result = parse("我只有 5000 块，想找几只便宜又稳的股票")
    assert len(result.ambiguities) >= 3
    decision = analyze_ambiguities(result, max_questions=2)
    assert len(decision.questions) <= 2
    assert decision.questions == sorted(decision.questions, key=lambda q: (q.jaccard, q.slot))


def test_steady_ambiguity_options():
    result = parse("找几只稳的股票")
    decision = analyze_ambiguities(result)
    q = next(q for q in decision.questions if q.slot == "稳")
    assert [o.key for o in q.options] == ["low_vol", "low_risk", "both"]
    assert q.default_key == "both"


def test_leader_ambiguity_options():
    result = parse("龙头股，找5只")
    decision = analyze_ambiguities(result)
    q = decision.questions[0]
    assert q.slot == "龙头" and q.type == "definition_ambiguity"
    assert [o.key for o in q.options] == ["large_quality", "score_top20"]


def test_period_and_quantity_ambiguities():
    period = analyze_ambiguities(parse("按涨幅排序，找5只")).questions[0]
    assert period.slot == "涨幅周期" and period.type == "comparison_basis"
    qty = analyze_ambiguities(parse("市盈率低于30，找几只")).questions[0]
    assert qty.slot == "数量" and qty.type == "quantity_ambiguity"


def test_apply_cheap_options():
    base = parse("想找便宜的股票，找5只").strategy
    low_price = apply_clarification(base, "便宜", "low_price")
    assert low_price.constraints.max_price == 10.0
    assert "pe" not in fields(low_price)
    low_pe = apply_clarification(base, "便宜", "low_pe")
    assert any(c.field == "pe" and c.op == "lte" and float(c.value) == 30
               for c in low_pe.conditions)


def test_apply_steady_options():
    base = parse("找几只稳的股票").strategy
    low_vol = apply_clarification(base, "稳", "low_vol")
    assert low_vol.risk.exclude_high is False
    assert "vol_20_pct" in fields(low_vol)

    low_risk = apply_clarification(base, "稳", "low_risk")
    assert low_risk.risk.exclude_high is True
    assert "vol_20_pct" not in fields(low_risk)

    both = apply_clarification(base, "稳", "both")
    assert both.risk.exclude_high is True
    assert "vol_20_pct" in fields(both)


def test_apply_leader_period_quantity_options():
    leader = parse("龙头股，找5只").strategy
    top20 = apply_clarification(leader, "龙头", "score_top20", "definition_ambiguity")
    assert "score_pct" in fields(top20)
    assert "total_mv_yi" not in fields(top20) and "roe" not in fields(top20)
    default = apply_clarification(leader, "龙头", "large_quality", "definition_ambiguity")
    assert "total_mv_yi" in fields(default) and "roe" in fields(default)

    period_base = parse("按涨幅排序，找5只").strategy
    d5 = apply_clarification(period_base, "涨幅周期", "5d", "comparison_basis")
    assert d5.ranking.by == "ret_5_pct"
    d60 = apply_clarification(period_base, "涨幅周期", "60d", "comparison_basis")
    assert d60.ranking.by == "ret_60_pct"

    qty_base = parse("市盈率低于30，找几只").strategy
    assert apply_clarification(qty_base, "数量", "5", "quantity_ambiguity").limit == 5
    assert apply_clarification(qty_base, "数量", "10", "quantity_ambiguity").limit == 10


def test_apply_clarification_unknown_returns_none():
    base = parse("市盈率低于30，找5只").strategy
    assert apply_clarification(base, "未知", "x") is None
    assert apply_clarification(base, "便宜", "nope") is None


def test_match_answer_text():
    cheap = analyze_ambiguities(parse("想找便宜的股票，找5只")).questions[0]
    assert match_answer(cheap, "选低股价") == "low_price"
    assert match_answer(cheap, "市盈率低一点") == "low_pe"
    assert match_answer(cheap, "不知道") is None

    steady = next(
        q for q in analyze_ambiguities(parse("找几只稳的股票")).questions if q.slot == "稳"
    )
    assert match_answer(steady, "低风险") == "low_risk"
    assert match_answer(steady, "波动小一点") == "low_vol"
    assert match_answer(steady, "都要") == "both"

    period = analyze_ambiguities(parse("按涨幅排序，找5只")).questions[0]
    assert match_answer(period, "按5日") == "5d"
    assert match_answer(period, "三个月吧") == "60d"

    qty = analyze_ambiguities(parse("市盈率低于30，找几只")).questions[0]
    assert match_answer(qty, "只要5只") == "5"
    assert match_answer(qty, "十只就行") == "10"


@pytest.mark.parametrize("text,expected_field", [
    ("股价10块以下，找几只", "max_price"),
])
def test_quantity_does_not_trigger_on_price_clause(text, expected_field):
    result = parse(text)
    assert result.strategy.constraints.max_price == 10
