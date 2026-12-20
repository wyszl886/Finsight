"""输入规范化与歧义槽位枚举测试。"""
import pytest

from agent.nlu.normalize import (
    CANONICAL_SLOT_LABELS,
    canonical_slot,
    cn_to_number,
    normalize_text,
)
from agent.nlu.rules import parse


@pytest.mark.parametrize("token,expected", [
    ("十", 10), ("三十", 30), ("二十五", 25), ("一百二十", 120),
    ("两千", 2000), ("五千", 5000), ("十万", 100000), ("一万二千", 12000),
    ("零", 0),
])
def test_cn_to_number(token, expected):
    assert cn_to_number(token) == expected


def test_normalize_text_robustness():
    assert normalize_text("市盈率低于三十") == "市盈率低于30"
    assert "10%" in normalize_text("roe大于百分之十")
    assert "5000块" in normalize_text("我只有五千块")
    assert "半导体" in normalize_text("半導體板塊")
    assert "市盈率" in normalize_text("市赢率低于30")
    assert "ROE" in normalize_text("ROEE大于10")


@pytest.mark.parametrize("text,field,op,value", [
    ("市盈率低于三十，找5只", "pe", "lte", 30),
    ("roe大于百分之十", "roe", "gte", 10),
    ("市赢率低于30，找5只", "pe", "lte", 30),
    ("ROEE大于10，找5只", "roe", "gte", 10),
    ("60日涨幅超过百分之二十，找5只", "ret_60_pct", "gte", 20),
    ("市盈率三十以下，找5只", "pe", "lte", 30),
])
def test_rules_parse_after_normalization(text, field, op, value):
    r = parse(text)
    cond = next(c for c in r.strategy.conditions if c.field == field)
    assert cond.op == op and float(cond.value) == value
    # 原始文本保留在 strategy.text 中
    assert r.strategy.text == text


def test_traditional_and_price_budget_number():
    r = parse("半導體板塊，找5隻")
    assert r.strategy.universe.industries == ["半导体"]
    assert r.strategy.limit == 5

    r2 = parse("我只有五千块，想找便宜的股票")
    assert r2.strategy.constraints.budget == 5000
    assert any(c.field == "pe" for c in r2.strategy.conditions)

    r3 = parse("股价十块以下，找5只")
    assert r3.strategy.constraints.max_price == 10


def test_except_phrase_is_negation():
    r = parse("除了银行别的都行，找5只")
    assert "银行Ⅱ" in r.strategy.universe.exclude_industries
    assert "银行Ⅱ" not in r.strategy.universe.industries


@pytest.mark.parametrize("slot,typ,expected", [
    ("涨幅", "comparison_basis", "period"),
    ("涨幅周期", "comparison_basis", "period"),
    ("period", "", "period"),
    ("便宜", "term_ambiguity", "cheap"),
    ("cheap", "", "cheap"),
    ("稳", "term_ambiguity", "steady"),
    ("稳", "", "steady"),
    ("龙头", "definition_ambiguity", "leader"),
    ("数量", "quantity_ambiguity", "quantity"),
    ("category_unknown", "term_ambiguity", None),
])
def test_canonical_slot(slot, typ, expected):
    assert canonical_slot(slot, typ) == expected


def test_canonical_slot_labels_cover_enum():
    assert set(CANONICAL_SLOT_LABELS) == {"cheap", "steady", "leader", "period", "quantity"}
