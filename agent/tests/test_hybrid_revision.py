"""混合修订兜底、歧义槽位归一化与 hybrid 合并测试（FakeClient，不触网）。"""
from agent.dialogue.manager import DialogueManager
from agent.dialogue.revise import RevisionResult, describe_changes, llm_revise
from agent.nlu.hybrid import merge_results
from agent.nlu.llm_parser import LLMParser, RevisionOutput, build_revision_prompt
from agent.nlu.rules import ParseResult, parse
from agent.schema import Strategy


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_json(self, system, user, **kwargs):
        self.calls.append((system, user))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, {"model": "fake", "total_tokens": 20}


def strategy_dict(**overrides):
    base = {
        "query_type": "screen",
        "universe": {
            "boards": ["main", "gem", "star"],
            "industries": [], "exclude_industries": [],
            "exclude_st": True, "exclude_bj": True,
        },
        "conditions": [],
        "ranking": None,
        "limit": 5,
        "risk": {"exclude_high": False, "max_high": 0, "exclude_medium": False},
        "constraints": {
            "max_price": None, "min_amount_yi": None,
            "holdings_exclude": [], "budget": None,
        },
        "text": "",
    }
    base.update(overrides)
    return base


def revision_response(strategy=None, is_revision=True, changes=None):
    return {
        "is_revision": is_revision,
        "revised_strategy": strategy,
        "changes": changes or [],
        "notes": [],
    }


def test_build_revision_prompt_contains_schema_and_examples():
    prompt = build_revision_prompt()
    assert "is_revision" in prompt
    assert "revised_strategy" in prompt
    assert "还是有点贵" in prompt
    assert "半导体，按60日涨幅排序，找5只" in prompt


def test_parse_revision_success_and_failure():
    pe24 = strategy_dict(conditions=[{"field": "pe", "op": "lte", "value": 24, "text": "市盈率 ≤ 24"}])
    fake = FakeClient([
        {"is_revision": True, "revised_strategy": None},  # 无效：缺 revised_strategy
        revision_response(pe24, True, ["收紧估值"]),
    ])
    parser = LLMParser(client=fake, system_prompt="sys", revision_prompt="rev-sys")
    prev = parse("市盈率低于30，找5只").strategy
    out = parser.parse_revision(prev, "还是有点贵")
    assert out.is_revision is True
    assert out.revised_strategy.conditions[0].value == 24
    assert out.revised_strategy.query_type == "followup"
    assert len(fake.calls) == 2
    assert "未通过校验" in fake.calls[1][1]


def test_parse_revision_not_revision():
    fake = FakeClient([revision_response(None, False, [])])
    parser = LLMParser(client=fake, system_prompt="sys", revision_prompt="rev-sys")
    prev = parse("市盈率低于30，找5只").strategy
    out = parser.parse_revision(prev, "半导体，找5只")
    assert out.is_revision is False and out.revised_strategy is None


def test_describe_changes():
    old = parse("市盈率低于30，找5只").strategy
    new = parse("市盈率低于24，ROE大于10，找5只").strategy
    new.ranking = parse("按5日涨幅排序").strategy.ranking
    changes = describe_changes(old, new)
    assert any("调整条件" in c and "30" in c and "24" in c for c in changes)
    assert any("新增条件" in c and "ROE" in c for c in changes)
    assert any("排序" in c and "ret_5_pct" in c for c in changes)

    new2 = parse("不要银行，找3只").strategy
    changes2 = describe_changes(old, new2)
    assert any("排除行业" in c and "银行Ⅱ" in c for c in changes2)
    assert any("数量" in c and "5" in c and "3" in c for c in changes2)


def test_llm_revise_wrapper():
    pe24 = strategy_dict(conditions=[{"field": "pe", "op": "lte", "value": 24, "text": "市盈率 ≤ 24"}])
    fake = FakeClient([revision_response(pe24, True, [])])
    parser = LLMParser(client=fake, system_prompt="sys", revision_prompt="rev-sys")
    prev = parse("市盈率低于30，找5只").strategy
    result = llm_revise(prev, "还是有点贵", llm_parser=parser)
    assert isinstance(result, RevisionResult)
    assert result.changed
    assert result.strategy.conditions[0].value == 24
    assert any("30" in c and "24" in c for c in result.changes)

    # 非修订返回 None
    fake2 = FakeClient([revision_response(None, False, [])])
    parser2 = LLMParser(client=fake2, system_prompt="sys", revision_prompt="rev-sys")
    assert llm_revise(prev, "半导体，找5只", llm_parser=parser2) is None

    # 客户端报错返回 None（不抛出）
    fake3 = FakeClient([RuntimeError("boom"), RuntimeError("boom")])
    parser3 = LLMParser(client=fake3, system_prompt="sys", revision_prompt="rev-sys")
    assert llm_revise(prev, "还是有点贵", llm_parser=parser3) is None


def test_manager_uses_revision_fn_when_rules_fail():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")
    called = []

    def fake_rev(prev, text):
        called.append((prev.conditions[0].value, text))
        new = prev.model_copy(deep=True)
        new.conditions[0].value = 24
        new.conditions[0].text = "市盈率 ≤ 24"
        return RevisionResult(changed=True, strategy=new, changes=["收紧估值：30 → 24"])

    out = m.handle_turn("再帮我筛一下", revision_fn=fake_rev)
    assert out.action == "revise"
    assert out.result.source == "revise_llm"
    assert out.strategy.conditions[0].value == 24
    assert out.changes == ["收紧估值：30 → 24"]
    assert called and called[0][0] == 30
    assert len(m.history) == 2


def test_manager_rules_revision_does_not_call_llm():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")

    def should_not_call(prev, text):
        raise AssertionError("rules revise should win")

    out = m.handle_turn("太贵了", revision_fn=should_not_call)
    assert out.action == "revise"
    assert out.strategy.conditions[0].value == 24


def test_manager_full_new_query_not_sent_to_llm_revision():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")

    def should_not_call(prev, text):
        raise AssertionError("new query should not call revision")

    out = m.handle_turn("半导体，找5只", revision_fn=should_not_call)
    assert out.action == "new"
    assert out.strategy.universe.industries == ["半导体"]


def test_manager_revision_fn_none_falls_back_to_guidance():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")

    def no_revision(prev, text):
        return None

    out = m.handle_turn("再帮我筛一下", revision_fn=no_revision)
    assert out.action == "guidance"
    assert len(m.history) == 1
    assert m.current_strategy.conditions[0].value == 30


def test_ambiguity_llm_slot_normalized_and_deduped():
    pe24 = strategy_dict(conditions=[{"field": "pe", "op": "lte", "value": 24, "text": "市盈率 ≤ 24"}])
    fake = FakeClient([
        {
            "strategy": pe24,
            "unsupported": [],
            "ambiguities": [
                {"slot": "涨幅", "type": "comparison_basis", "options": ["近5日", "近60日"], "default": "近60日"},
                {"slot": "龙头", "type": "definition_ambiguity", "options": ["A", "B"], "default": "A"},
                {"slot": "无法识别", "type": "term_ambiguity", "options": [], "default": ""},
            ],
            "notes": [],
        }
    ])
    parser = LLMParser(client=fake, system_prompt="sys")
    res = parser.parse("找龙头股，按涨幅排序，找5只")
    slots = [a["slot"] for a in res.ambiguities]
    assert slots == ["涨幅周期", "龙头"]


def test_hybrid_drops_unsupported_resolved_by_rules():
    text = "新能源，净利润同比大于20%，找5只"
    rule_res = parse(text)
    base = parse("净利润同比大于20%，找5只").strategy
    llm_res = ParseResult(
        strategy=base,
        notes=[],
        ambiguities=[],
        unsupported=[
            "“新能源”不是行业列表中的精确行业名，无法直接映射到单一行业",
            "股息率：当前数据不支持",
        ],
        recognized=[],
        source="llm",
    )
    merged = merge_results(rule_res, llm_res)
    assert set(merged.strategy.universe.industries) == {"电池", "光伏设备", "风电设备", "能源金属"}
    assert not any("新能源" in msg for msg in merged.unsupported)
    assert any("股息率" in msg for msg in merged.unsupported)


def test_hybrid_ambiguity_dedupe_by_kind():
    text = "找龙头股，按涨幅排序，找5只"
    rule_res = parse(text)
    llm_base = rule_res.strategy.model_copy(deep=True)
    llm_res = ParseResult(
        strategy=llm_base,
        notes=[],
        ambiguities=[
            {"slot": "涨幅", "type": "comparison_basis", "options": ["近5日", "近60日"], "default": "近60日"},
        ],
        unsupported=[],
        recognized=[],
        source="llm",
    )
    merged = merge_results(rule_res, llm_res)
    slots = [a["slot"] for a in merged.ambiguities]
    assert "涨幅周期" in slots and "龙头" in slots
    assert "涨幅" not in slots
    assert len(slots) == 2
