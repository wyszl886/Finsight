"""阶段 2 验收：规则解析 + 对话状态 + 解析到执行的闭环。"""
import pytest

from agent.dialogue.manager import DialogueManager
from agent.nlu.rules import parse
from agent.tools.screen import screen


def fields(result):
    return {c.field for c in result.strategy.conditions}


def cond(result, field):
    return next(c for c in result.strategy.conditions if c.field == field)


def test_pe_and_limit():
    r = parse("市盈率低于30，找5只")
    assert "pe" in fields(r)
    c = cond(r, "pe")
    assert c.op == "lte" and float(c.value) == 30
    assert r.strategy.limit == 5
    assert not r.unsupported


def test_scenario_a_budget_and_unsupported_dividend():
    r = parse("我只有 5000 块，想找几只便宜又稳、分红还行的股票，别给我要退市的")
    assert r.strategy.constraints.budget == 5000
    assert r.strategy.constraints.max_price is None
    assert "pe" in fields(r) and "vol_20_pct" in fields(r)
    assert r.strategy.risk.exclude_high is True
    assert r.strategy.limit == 10
    assert any("股息率" in x for x in r.unsupported)
    assert r.ambiguities  # 便宜/稳/几只


def test_exclude_bank_industry():
    r = parse("不要银行，找3只")
    assert "银行Ⅱ" in r.strategy.universe.exclude_industries
    assert "银行Ⅱ" not in r.strategy.universe.industries
    assert r.strategy.limit == 3


def test_industry_alias_chip():
    r = parse("找芯片股，市盈率低于50")
    assert "半导体" in r.strategy.universe.industries


def test_board_and_roe():
    r = parse("创业板，ROE大于10")
    assert r.strategy.universe.boards == ["gem"]
    c = cond(r, "roe")
    assert c.op == "gte" and float(c.value) == 10


def test_price_vs_budget():
    r = parse("股价10块以下，找5只")
    assert r.strategy.constraints.max_price == 10
    assert r.strategy.constraints.budget is None

    r2 = parse("我只有5000块")
    assert r2.strategy.constraints.budget == 5000
    assert r2.strategy.constraints.max_price is None


def test_holdings_exclude():
    r = parse("我已经有宁德时代了，找5只")
    assert "300750" in r.strategy.constraints.holdings_exclude
    assert r.strategy.limit == 5


def test_ranking_60d():
    r = parse("按60日涨幅排序，找5只")
    assert r.strategy.ranking is not None
    assert r.strategy.ranking.by == "ret_60_pct"
    assert r.strategy.ranking.order == "desc"


def test_ranking_20d_is_unsupported():
    r = parse("按一个月涨幅排序，找5只")
    assert r.strategy.ranking is None
    assert any("20日涨幅" in x for x in r.unsupported)


def test_market_cap_and_roe():
    r = parse("市值50到500亿，ROE大于10，找5只")
    c = cond(r, "total_mv_yi")
    assert c.op == "between" and [float(x) for x in c.value] == [50, 500]
    assert cond(r, "roe").op == "gte"


def test_dividend_unsupported():
    r = parse("高股息，找5只")
    assert any("股息率" in x for x in r.unsupported)
    assert r.strategy.limit == 5


def test_manager_history_and_undo():
    m = DialogueManager()
    r1 = m.handle("市盈率低于30，找5只")
    r2 = m.handle("股价10块以下")
    assert m.turn == 2
    assert len(m.history) == 2
    assert m.current_strategy.limit == 10
    prev = m.undo()
    assert prev is not None
    assert prev.turn == 1
    assert m.current_strategy.limit == 5
    assert r1.strategy.limit == 5


@pytest.mark.parametrize("text", [
    "市盈率低于30，找5只",
    "市值50到500亿，ROE大于10，找5只",
    "半导体，按60日涨幅排序，找5只",
    "不要银行，股价20块以下，找5只",
])
def test_parse_then_screen(text):
    r = parse(text)
    res = screen(r.strategy)
    assert res.n_returned > 0
