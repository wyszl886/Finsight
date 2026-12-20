"""阶段 1 验收：5 条手写策略 + Schema 校验 + 解释/风险输出。"""
import pytest
from pydantic import ValidationError

from agent.schema import Strategy
from agent.tools.explain import explain_candidates
from agent.tools.risk import risk_detail
from agent.tools.screen import load_scan, screen


def run(**kwargs):
    return screen(Strategy.model_validate(kwargs))


def test_pe_low_excludes_loss_makers_and_high_risk():
    r = run(
        conditions=[{"field": "pe", "op": "lte", "value": 30}],
        limit=10,
        risk={"exclude_high": True},
    )
    assert r.n_returned <= 10
    assert (r.table["pe"] > 0).all()
    assert (r.table["risk_high"] == 0).all()
    assert any("PE>0" in s["text"] for s in r.condition_stats)


def test_market_cap_and_roe_range():
    r = run(
        conditions=[
            {"field": "total_mv_yi", "op": "between", "value": [50, 500]},
            {"field": "roe", "op": "gte", "value": 10},
        ],
        limit=10,
    )
    assert r.n_returned > 0
    assert r.table["total_mv_yi"].between(50, 500).all()
    assert (r.table["roe"] >= 10).all()


def test_industry_filter_and_ranking():
    r = run(
        universe={"industries": ["半导体"]},
        conditions=[{"field": "pe", "op": "gt", "value": 0}],
        ranking={"by": "ret_60_pct", "order": "desc"},
        limit=10,
    )
    assert r.n_returned > 0
    assert (r.table["industry"] == "半导体").all()
    vals = r.table["ret_60_pct"].dropna().tolist()
    assert vals == sorted(vals, reverse=True)


def test_max_price_constraint():
    r = run(
        conditions=[{"field": "total_mv_yi", "op": "between", "value": [50, 500]}],
        constraints={"max_price": 10},
        limit=10,
    )
    assert r.n_returned > 0
    assert (r.table["price"] <= 10).all()


def test_risk_filter_alone():
    r = run(risk={"exclude_high": True}, limit=20)
    assert r.n_returned == 20
    assert (r.table["risk_high"] == 0).all()


def test_invalid_field_is_rejected():
    with pytest.raises(ValidationError):
        Strategy.model_validate({
            "conditions": [{"field": "dividend_yield", "op": "gte", "value": 3}]
        })


def test_categorical_operator_is_rejected():
    with pytest.raises(ValidationError):
        Strategy.model_validate({
            "conditions": [{"field": "industry", "op": "gt", "value": "半导体"}]
        })


def test_explain_returns_grounded_facts():
    r = run(
        conditions=[{"field": "total_mv_yi", "op": "between", "value": [50, 500]}],
        limit=3,
    )
    out = explain_candidates(r)
    assert len(out) == 3
    first = out[0]
    assert first["conditions"]
    assert all(c["passed"] for c in first["conditions"])
    assert "statement" in first["risk"]
    assert first["metrics"]["total_mv_yi"] is not None


def test_risk_detail_semantics():
    df = load_scan()
    risky = df[df["risk_high"] >= 1].iloc[0]
    clean = df[df["risk_high"] == 0].iloc[0]

    d = risk_detail(risky)
    assert d["risk_high"] >= 1
    assert d["high_flags"]
    assert "高危" in d["statement"]

    c = risk_detail(clean)
    assert c["risk_high"] == 0
    assert "未触发高危规则" in c["statement"]
