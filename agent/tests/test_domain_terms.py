"""对照《股市专业内容清单》检查规则解析器覆盖情况。"""
import pytest

from agent.nlu.rules import parse


def fields(result):
    return {c.field for c in result.strategy.conditions}


def cond(result, field):
    return next(c for c in result.strategy.conditions if c.field == field)


@pytest.mark.parametrize("text,field,op,value", [
    ("毛利率大于30", "gross_margin", "gte", 30),
    ("毛利率高于40%，ROE大于10", "gross_margin", "gte", 40),
    ("净利润同比大于20", "profit_yoy", "gte", 20),
    ("营收同比大于15", "revenue_yoy", "gte", 15),
    ("成交额大于5亿", "amount_yi", "gte", 5),
    ("成交额不低于1亿", "amount_yi", "gte", 1),
    ("换手率低于3", "turnover_20", "lte", 3),
    ("涨跌幅大于2", "pct_chg", "gte", 2),
    ("上市天数大于500", "listed_days", "gte", 500),
    ("市盈率分位大于80", "z_value_pe", "gte", 80),
    ("市净率分位大于70", "z_value_pb", "gte", 70),
    ("综合得分大于0.5", "score", "gte", 0.5),
    ("得分百分位大于80", "score_pct", "gte", 80),
    ("60日涨幅大于20", "ret_60_pct", "gte", 20),
    ("5日涨幅低于-10", "ret_5_pct", "lte", -10),
    ("60日涨幅大于20，按5日涨幅排序，找5只", "ret_60_pct", "gte", 20),
    ("均线趋势大于80", "z_trend_ma", "gte", 80),
    ("5日反转因子大于80", "z_reversal_5", "gte", 80),
    ("20日动量大于80", "z_momentum_20", "gte", 80),
    ("质押比例大于30", "pledge_ratio", "gte", 30),
    ("商誉占净资产大于20", "goodwill_ratio", "gte", 20),
    ("数据覆盖率大于0.8", "coverage", "gte", 0.8),
    ("动量得分大于0.5", "sc_momentum", "gte", 0.5),
    ("估值得分大于80", "sc_value", "gte", 80),
    ("技术面得分大于60", "sc_technical", "gte", 60),
    ("60日动量因子大于80", "z_momentum_60", "gte", 80),
    ("ROE因子大于70", "z_quality_roe", "gte", 70),
])
def test_metric_terms(text, field, op, value):
    result = parse(text)
    assert field in fields(result), f"{text} 未识别 {field}: {result.recognized}"
    c = cond(result, field)
    assert c.op == op
    assert float(c.value) == pytest.approx(float(value))


def test_risk_flag_phrases():
    for phrase, flag in [
        ("高质押", "rf_pledge_high"),
        ("连续亏损", "rf_two_period_loss"),
        ("由盈转亏", "rf_profit_reversal"),
        ("高商誉", "rf_goodwill_high"),
        ("大额减持", "rf_insider_selling"),
        ("高估值低质量", "rf_valuation_quality_gap"),
        ("毛利率异常", "rf_margin_anomaly"),
        ("深度破位", "rf_price_breakdown"),
    ]:
        r = parse(f"有{phrase}的股票，找5只")
        assert flag in fields(r), phrase
        c = cond(r, flag)
        assert c.op == "eq" and int(c.value) == 1


def test_risk_flag_exclusion_phrases():
    for phrase, flag in [("高质押", "rf_pledge_high"), ("高商誉", "rf_goodwill_high"),
                         ("连续亏损", "rf_two_period_loss")]:
        r = parse(f"不要{phrase}，找5只")
        assert flag in fields(r), phrase
        c = cond(r, flag)
        assert c.op == "eq" and int(c.value) == 0


def test_medium_risk_exclusion():
    r = parse("排除中危风险，找5只")
    assert r.strategy.risk.exclude_medium is True
    assert r.strategy.risk.exclude_high is False


def test_price_range_and_max_price():
    r = parse("股价5到10块，找5只")
    c = cond(r, "price")
    assert c.op == "between" and [float(x) for x in c.value] == [5, 10]
    assert r.strategy.constraints.max_price is None

    r2 = parse("收盘价低于10元，找5只")
    assert r2.strategy.constraints.max_price == 10

    r3 = parse("股价高于10元，找5只")
    c3 = cond(r3, "price")
    assert c3.op == "gte" and float(c3.value) == 10
    assert r3.strategy.constraints.max_price is None


def test_documented_aliases_now_supported():
    # 清单自称支持的别名/口语，规则层现在都能离线识别
    r16 = parse("帮我挑几只盘子大一点、别太贵的")
    assert "total_mv_yi" in fields(r16) and "pe" in fields(r16)
    r17 = parse("不要那种一直亏钱的，找5只")
    assert cond(r17, "pe").op == "gt"
    r18 = parse("我想找一些水电股")
    assert r18.strategy.universe.industries == ["电力"]
    r = parse("不要地产，找5只")
    assert "房地产开发" in r.strategy.universe.exclude_industries


def test_ranking_generic_fields():
    assert parse("按换手率排序").strategy.ranking.by == "turnover_20"
    assert parse("按毛利率排序").strategy.ranking.by == "gross_margin"
    assert parse("按净利润同比排序").strategy.ranking.by == "profit_yoy"
    assert parse("按成交额排序").strategy.ranking.by == "amount_yi"
    assert parse("按PE排序").strategy.ranking.by == "pe"
    assert parse("按涨跌幅排序").strategy.ranking.by == "pct_chg"


def test_unsupported_metrics_are_explicit():
    for text, keyword in [
        ("每股收益大于0.5", "每股指标"),
        ("流通市值大于100亿", "流通市值"),
        ("成交量大于100万", "成交量"),
        ("52周最高价", "52周最高价"),
        ("沪深300", "指数行情"),
        ("次新股", "次新股"),
        ("均线", "均线"),
        ("超跌股", "超跌/反转"),
        ("帮我预测明天哪只股票会涨，找5只", "收益预测"),
        ("自动下单买入，找5只", "自动下单"),
    ]:
        r = parse(text)
        assert any(keyword in msg for msg in r.unsupported), f"{text} -> {r.unsupported}"


def test_circulating_mv_not_misparsed_as_total_mv():
    r = parse("流通市值大于100亿")
    assert "total_mv_yi" not in fields(r)
    assert any("流通市值" in msg for msg in r.unsupported)


def test_coordinated_industry_exclusion():
    r = parse("不要白酒和券商，找10只")
    assert set(r.strategy.universe.exclude_industries) == {"白酒Ⅱ", "证券Ⅱ"}
    assert r.strategy.universe.industries == []


def test_explicit_ranking_not_overridden_by_condition_terms():
    r = parse("小盘股，ROE大于12，按60日涨幅排序，找10只")
    assert r.strategy.ranking.by == "ret_60_pct"
    r2 = parse("市盈率低于30，按5日涨幅排序，找5只")
    assert r2.strategy.ranking.by == "ret_5_pct"
    r3 = parse("按市盈率从低到高排序，找5只")
    assert r3.strategy.ranking.by == "pe" and r3.strategy.ranking.order == "asc"


def test_20d_volatility_does_not_trigger_20d_return_unsupported():
    r = parse("20日波动率低于25%，按60日涨幅排序，找10只")
    assert "vol_20_pct" in fields(r)
    assert r.strategy.ranking.by == "ret_60_pct"
    assert r.unsupported == []
    r2 = parse("按20日涨幅排序，找5只")
    assert any("20日涨幅" in msg for msg in r2.unsupported)
