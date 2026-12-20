"""阶段 3 验收：LLM 解析校验、重试、回落与混合解析（使用假客户端，不触网）。"""
import pytest

from agent.nlu.hybrid import merge_results, parse_hybrid
from agent.nlu.llm_parser import LLMParseError, LLMParser
from agent.nlu.rules import parse


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(self, system, user, **kwargs):
        self.calls.append(user)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, {"model": "fake", "total_tokens": 10}


def strategy_obj(**overrides):
    base = {
        "query_type": "screen",
        "universe": {
            "boards": ["main", "gem", "star"],
            "industries": [], "exclude_industries": [],
            "exclude_st": True, "exclude_bj": True,
        },
        "conditions": [],
        "ranking": None,
        "limit": 10,
        "risk": {"exclude_high": False, "max_high": 0, "exclude_medium": False},
        "constraints": {
            "max_price": None, "min_amount_yi": None,
            "holdings_exclude": [], "budget": None,
        },
        "text": "",
    }
    base.update(overrides)
    return base


def response(strategy=None, unsupported=None, ambiguities=None, notes=None):
    return {
        "strategy": strategy or strategy_obj(),
        "unsupported": unsupported or [],
        "ambiguities": ambiguities or [],
        "notes": notes or [],
    }


def test_llm_parser_valid_response():
    fake = FakeClient([response(strategy=strategy_obj(
        conditions=[{"field": "pe", "op": "lte", "value": 30, "text": "市盈率低于30"}],
        limit=5,
    ))])
    parser = LLMParser(client=fake, system_prompt="sys")
    result = parser.parse("市盈率低于30，找5只")
    assert result.source == "llm"
    assert result.strategy.limit == 5
    assert result.strategy.conditions[0].field == "pe"
    assert len(fake.calls) == 1


def test_llm_parser_retries_after_schema_error():
    bad = response(strategy=strategy_obj(
        conditions=[{"field": "dividend_yield", "op": "gte", "value": 3}]
    ))
    good = response(strategy=strategy_obj(
        conditions=[{"field": "pe", "op": "lte", "value": 30}], limit=5
    ))
    fake = FakeClient([bad, good])
    parser = LLMParser(client=fake, system_prompt="sys")
    result = parser.parse("市盈率低于30，找5只")
    assert result.source == "llm"
    assert len(fake.calls) == 2
    assert "未通过校验" in fake.calls[1]


def test_llm_parser_raises_after_two_failures():
    bad = response(strategy=strategy_obj(
        conditions=[{"field": "dividend_yield", "op": "gte", "value": 3}]
    ))
    fake = FakeClient([bad, bad])
    parser = LLMParser(client=fake, system_prompt="sys")
    with pytest.raises(LLMParseError):
        parser.parse("高股息，找5只")


def test_llm_parser_resolves_holdings_name_and_industry_alias():
    fake = FakeClient([response(
        strategy=strategy_obj(
            universe={"boards": ["main", "gem", "star"], "industries": ["芯片"],
                      "exclude_industries": [], "exclude_st": True, "exclude_bj": True},
            constraints={"max_price": None, "min_amount_yi": None,
                         "holdings_exclude": ["宁德时代"], "budget": None},
        )
    )])
    parser = LLMParser(client=fake, system_prompt="sys")
    result = parser.parse("已经有宁德时代了，找芯片股")
    assert result.strategy.universe.industries == ["半导体"]
    assert result.strategy.constraints.holdings_exclude == ["300750"]


def test_hybrid_adds_rule_condition_and_limit():
    rule = parse("盘子大一点，市盈率低于30，找5只")
    llm_strategy = strategy_obj(
        conditions=[{"field": "total_mv_yi", "op": "gte", "value": 500, "text": "盘子大"}],
        limit=10,
    )
    llm_result = LLMParser(client=FakeClient([response(strategy=llm_strategy)]), system_prompt="sys").parse(
        "盘子大一点，市盈率低于30，找5只"
    )
    merged = merge_results(rule, llm_result)
    fields = {c.field for c in merged.strategy.conditions}
    assert {"total_mv_yi", "pe"} <= fields
    assert merged.strategy.limit == 5
    assert merged.source == "hybrid"


def test_hybrid_falls_back_to_rules_on_llm_error():
    class BrokenClient:
        def chat_json(self, *args, **kwargs):
            raise RuntimeError("network down")

    class BrokenParser(LLMParser):
        def __init__(self):
            self.client = BrokenClient()
            self.system_prompt = "sys"
            self.last_usage = {}

    result = parse_hybrid("市盈率低于30，找5只", llm_parser=BrokenParser(), mode="hybrid")
    assert result.source == "rules"
    assert result.strategy.limit == 5
    assert any("回退规则" in n for n in result.notes)


def test_hybrid_mode_rules_does_not_call_llm():
    class NeverCalled:
        def parse(self, text):
            raise AssertionError("should not call llm")

    result = parse_hybrid("市盈率低于30，找5只", llm_parser=NeverCalled(), mode="rules")
    assert result.source == "rules"
