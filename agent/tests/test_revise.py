"""阶段 4 验收：多轮增量修订（在旧策略上做 diff，不产生新查询）。"""
from agent.dialogue.revise import revise
from agent.nlu.rules import parse


def pe_cond(strategy):
    return next((c for c in strategy.conditions if c.field == "pe"), None)


def test_tighten_too_expensive():
    prev = parse("市盈率低于30，找10只").strategy
    rev = revise(prev, "太贵了")
    assert rev.changed
    assert rev.strategy.query_type == "followup"
    c = pe_cond(rev.strategy)
    assert c.op == "lte" and float(c.value) == 24
    assert rev.strategy.limit == 10  # 其他槽位保留
    assert rev.changes


def test_tighten_max_price():
    prev = parse("股价10块以下，找5只").strategy
    rev = revise(prev, "还是太贵了")
    assert rev.changed
    assert rev.strategy.constraints.max_price == 8.0


def test_loosen_valuation():
    prev = parse("市盈率低于30，找10只").strategy
    rev = revise(prev, "放宽一点")
    assert rev.changed
    assert float(pe_cond(rev.strategy).value) == 37.5


def test_exclude_industry_keeps_previous_strategy():
    prev = parse("市盈率低于30，找5只").strategy
    rev = revise(prev, "不要银行")
    assert rev.changed
    assert "银行Ⅱ" in rev.strategy.universe.exclude_industries
    assert pe_cond(rev.strategy) is not None
    assert rev.strategy.limit == 5


def test_only_industry_revision():
    prev = parse("市盈率低于30，找5只").strategy
    rev = revise(prev, "只看半导体")
    assert rev.changed
    assert rev.strategy.universe.industries == ["半导体"]


def test_ranking_revisions():
    prev = parse("半导体，找5只").strategy
    rev = revise(prev, "按5日涨幅排序")
    assert rev.changed
    assert rev.strategy.ranking.by == "ret_5_pct"
    assert rev.strategy.ranking.order == "desc"

    rev2 = revise(prev, "按涨幅排序")
    assert rev2.changed
    assert rev2.strategy.ranking.by == "ret_60_pct"
    assert any(a.get("slot") == "涨幅周期" for a in rev2.ambiguities)


def test_quantity_revisions():
    prev = parse("市盈率低于30，找10只").strategy
    assert revise(prev, "只要3只").strategy.limit == 3
    assert revise(prev, "改成5只").strategy.limit == 5
    assert revise(prev, "找5只").strategy.limit == 5
    assert revise(prev, "多找几只").strategy.limit == 20
    assert revise(prev, "太多了").strategy.limit == 5
    assert revise(prev, "只要3只").changes


def test_add_condition_revision():
    prev = parse("市盈率低于30，找5只").strategy
    rev = revise(prev, "再加上ROE大于10")
    assert rev.changed
    fields = [c.field for c in rev.strategy.conditions]
    assert "pe" in fields and "roe" in fields
    roe = next(c for c in rev.strategy.conditions if c.field == "roe")
    assert roe.op == "gte" and float(roe.value) == 10


def test_remove_condition_revision():
    prev = parse("市盈率低于30，ROE大于10，找5只").strategy
    rev = revise(prev, "去掉市盈率条件")
    assert rev.changed
    assert [c.field for c in rev.strategy.conditions] == ["roe"]


def test_risk_revision():
    prev = parse("市盈率低于30，找5只").strategy
    rev = revise(prev, "不要风险太高的")
    assert rev.changed
    assert rev.strategy.risk.exclude_high is True


def test_non_revision_is_untouched():
    prev = parse("市盈率低于30，找5只").strategy
    for text in ["股价10块以下", "半导体，按60日涨幅排序", "不要银行"]:
        rev = revise(prev, text)
        if text == "不要银行":
            assert rev.changed  # 行业排除属于修订
        else:
            assert not rev.changed
            assert rev.strategy.model_dump() == prev.model_dump()


def test_no_previous_strategy():
    rev = revise(None, "太贵了")
    assert not rev.changed


def test_price_revision_variants():
    prev = parse("半导体，找5只").strategy
    rev = revise(prev, "有没有股价低一点的")
    assert rev.changed
    assert rev.strategy.constraints.max_price == 10.0
    assert not any(c.field == "pe" for c in rev.strategy.conditions)
    assert rev.strategy.universe.industries == ["半导体"]
    assert any("股价" in c for c in rev.changes)

    prev2 = parse("股价10块以下，找5只").strategy
    rev2 = revise(prev2, "股价高一点")
    assert rev2.changed and rev2.strategy.constraints.max_price == 12.5

    prev3 = parse("市盈率低于30，找5只").strategy
    rev3 = revise(prev3, "有没有股价低一点的")
    assert rev3.changed
    assert rev3.strategy.constraints.max_price == 10.0
    pe = next(c for c in rev3.strategy.conditions if c.field == "pe")
    assert float(pe.value) == 30  # 不被误改为 PE≤20
    assert not any("市盈率 ≤ 20" in c for c in rev3.changes)
