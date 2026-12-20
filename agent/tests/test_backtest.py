"""阶段 5 验收：价量回测（前视偏差拦截 + 双快照收益计算）。"""
import pandas as pd
import pytest

from agent.nlu.rules import parse
from agent.schema import Ranking, RiskConstraint, Strategy
from agent.tools.backtest import (
    backtest,
    validate_price_volume_strategy,
)


def test_validate_accepts_price_volume_strategy():
    ok, reasons = validate_price_volume_strategy(parse("按60日涨幅排序，找10只").strategy)
    assert ok and reasons == []


def test_validate_rejects_fundamental_conditions():
    ok, reasons = validate_price_volume_strategy(parse("市盈率低于30，找5只").strategy)
    assert not ok
    assert any("pe" in r for r in reasons)
    assert any("排序" in r for r in reasons)


def test_validate_rejects_fundamental_ranking_and_risk_filter():
    s = Strategy(ranking=Ranking(by="score", order="desc"), limit=5)
    ok, reasons = validate_price_volume_strategy(s)
    assert not ok
    assert any("score" in r for r in reasons)

    s2 = Strategy(
        ranking=Ranking(by="ret_60_pct", order="desc"),
        risk=RiskConstraint(exclude_high=True),
        limit=5,
    )
    ok2, reasons2 = validate_price_volume_strategy(s2)
    assert not ok2
    assert any("风险过滤" in r for r in reasons2)


def _frames():
    base = pd.DataFrame({
        "name": ["甲", "乙", "丙"],
        "industry": ["银行Ⅱ", "银行Ⅱ", "电力"],
        "price": [10.0, 20.0, 30.0],
        "ret_60_pct": [10.0, 20.0, 30.0],
    }, index=["600001", "600002", "000001"])
    end = pd.DataFrame({
        "name": ["甲", "乙", "丙"],
        "industry": ["银行Ⅱ", "银行Ⅱ", "电力"],
        "price": [11.0, 18.0, 33.0],
        "ret_60_pct": [0.0, 0.0, 0.0],
    }, index=["600001", "600002", "000001"])
    return base, end


def test_backtest_metrics_on_synthetic_frames():
    base, end = _frames()
    strategy = parse("按60日涨幅排序，找2只").strategy
    bt = backtest(strategy, base_df=base, end_df=end)
    assert bt.eligible
    assert bt.n_selected == 2 and bt.n_evaluated == 2 and bt.n_missing_price == 0
    # 入选：丙 30→33 (+10%)、乙 20→18 (-10%)
    assert bt.avg_return_pct == 0.0
    assert bt.median_return_pct == 0.0
    assert bt.win_rate == 0.5
    assert bt.worst_return_pct == -10.0
    assert bt.best_return_pct == 10.0
    assert bt.downside_ratio == 0.5
    # 基准：三只等权 (+10%, -10%, +10%) = +3.33%
    assert bt.benchmark_return_pct == pytest.approx(3.33, abs=0.01)
    assert bt.excess_return_pct == pytest.approx(-3.33, abs=0.01)
    assert bt.max_drawdown_pct is None
    assert "最大回撤" in bt.drawdown_note
    assert bt.caveats

    rows = {r["code"]: r for r in bt.rows}
    assert rows["000001"]["return_pct"] == 10.0
    assert rows["600002"]["return_pct"] == -10.0


def test_backtest_counts_missing_end_price():
    base, end = _frames()
    end = end.drop(index=["600002"])
    strategy = parse("按60日涨幅排序，找2只").strategy
    bt = backtest(strategy, base_df=base, end_df=end)
    assert bt.eligible
    assert bt.n_selected == 2
    assert bt.n_evaluated == 1
    assert bt.n_missing_price == 1
    assert bt.avg_return_pct == 10.0


def test_backtest_ineligible_returns_reasons():
    bt = backtest(parse("市盈率低于30，找5只").strategy)
    assert not bt.eligible
    assert bt.reasons
    assert bt.rows == []


def test_backtest_real_snapshots_smoke():
    strategy = parse("按60日涨幅排序，找5只").strategy
    bt = backtest(strategy)
    assert bt.eligible
    assert bt.base_date == "2026-10-09" and bt.end_date == "2026-12-14"
    assert bt.n_selected == 5
    assert bt.n_evaluated >= 4
    assert bt.avg_return_pct is not None
    assert bt.benchmark_return_pct is not None
    assert bt.excess_return_pct is not None
    assert 0.0 <= bt.win_rate <= 1.0
    assert bt.max_drawdown_pct is None
