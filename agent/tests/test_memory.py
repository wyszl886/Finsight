"""阶段 5 验收：SQLite 记忆与偏好合并。"""
from agent.nlu.rules import parse
from agent.schema import Strategy
from agent.store.memory import MemoryStore, is_recall_request


def store(tmp_path):
    return MemoryStore(tmp_path / "memory.sqlite")


def test_save_and_load_turns(tmp_path):
    mem = store(tmp_path)
    s1 = parse("市盈率低于30，找5只").strategy
    s2 = parse("市值50到500亿，ROE大于10，找5只").strategy
    mem.save_turn("s1", 1, "市盈率低于30，找5只", s1, action="new", changes=[])
    mem.save_turn("s1", 2, "太贵了", s2, action="revise", changes=["x"])
    assert mem.count_turns() == 2
    assert mem.count_turns("s1") == 2
    assert mem.count_turns("other") == 0
    rows = mem.recent_turns(limit=5, session_id="s1")
    assert rows[0]["turn"] == 2 and rows[0]["action"] == "revise"
    assert rows[0]["changes"] == ["x"]
    assert rows[1]["user_text"] == "市盈率低于30，找5只"
    assert rows[1]["strategy"]["limit"] == 5


def test_learn_preferences_from_strategy(tmp_path):
    mem = store(tmp_path)
    strategy = parse("我只有5000块，想找几只便宜又稳的股票，不要银行，我已经有宁德时代了").strategy
    mem.learn_from_strategy(strategy, "我只有5000块，想找几只便宜又稳的股票，不要银行，我已经有宁德时代了")
    prefs = mem.load_preferences()
    assert prefs["budget"]["value"] == 5000.0
    assert prefs["risk_exclude_high"]["value"] is True
    assert prefs["excluded_industries"]["value"] == {"银行Ⅱ": 1}
    assert prefs["holdings_exclude"]["value"] == ["300750"]
    lines = mem.format_preferences()
    text = "\n".join(lines)
    assert "预算：5000 元" in text
    assert "银行Ⅱ" in text
    assert "300750" in text


def test_exclusion_counts_accumulate(tmp_path):
    mem = store(tmp_path)
    s = parse("不要银行，找5只").strategy
    mem.learn_from_strategy(s, "不要银行，找5只")
    mem.learn_from_strategy(s, "不要银行，按涨幅排序")
    assert mem.load_preferences()["excluded_industries"]["value"] == {"银行Ⅱ": 2}


def test_apply_preferences_merges_and_cites_source(tmp_path):
    mem = store(tmp_path)
    source_text = "我只有5000块，想找几只便宜又稳的股票，不要银行，我已经有宁德时代了"
    mem.learn_from_strategy(parse(source_text).strategy, source_text)

    base = parse("市盈率低于20，找5只").strategy
    merged, changes, used = mem.apply_preferences(base)
    assert merged.constraints.budget == 5000
    assert merged.risk.exclude_high is True
    assert "银行Ⅱ" in merged.universe.exclude_industries
    assert "300750" in merged.constraints.holdings_exclude
    assert any(c.field == "pe" for c in merged.conditions)
    assert merged.limit == 5
    assert set(used) == {"budget", "risk_exclude_high", "excluded_industries", "holdings_exclude"}
    assert all(c.startswith("记忆偏好：") for c in changes)
    assert any("来源：" in c and source_text[:10] in c for c in changes)


def test_apply_preferences_does_not_override_explicit_input(tmp_path):
    mem = store(tmp_path)
    mem.learn_from_strategy(
        parse("我只有5000块，想找几只银行股，不要银行").strategy, "历史"
    )
    base = parse("银行，市盈率低于20，找5只").strategy
    base.constraints.budget = 8000
    merged, changes, used = mem.apply_preferences(base)
    assert merged.constraints.budget == 8000
    assert "budget" not in used
    # 当前明确想看的行业不被历史排除覆盖
    assert "银行Ⅱ" in merged.universe.industries
    assert "银行Ⅱ" not in merged.universe.exclude_industries


def test_clear_all(tmp_path):
    mem = store(tmp_path)
    mem.learn_from_strategy(parse("我只有5000块").strategy, "我只有5000块")
    mem.save_turn("s", 1, "text", Strategy(), action="new")
    assert mem.load_preferences() and mem.count_turns() == 1
    mem.clear_all()
    assert mem.load_preferences() == {}
    assert mem.count_turns() == 0


def test_is_recall_request():
    assert is_recall_request("还是老样子")
    assert is_recall_request("按之前偏好，市盈率低于20")
    assert is_recall_request("照旧，找5只")
    assert not is_recall_request("市盈率低于30，找5只")
    assert not is_recall_request("太贵了")


def test_sessions_list_load_delete(tmp_path):
    mem = store(tmp_path)
    s1 = parse("市盈率低于30，找5只").strategy
    s2 = parse("不要银行，找3只").strategy
    mem.save_turn("sess1", 1, "市盈率低于30，找5只", s1)
    mem.save_turn("sess1", 2, "太贵了", s1, action="revise", changes=["收紧估值"])
    mem.save_turn("sess2", 1, "不要银行，找3只", s2)

    sessions = mem.list_sessions()
    assert len(sessions) == 2
    by_id = {s["session_id"]: s for s in sessions}
    assert by_id["sess1"]["n_turns"] == 2
    assert by_id["sess1"]["title"] == "市盈率低于30，找5只"
    assert by_id["sess1"]["last_text"] == "太贵了"
    assert by_id["sess2"]["n_turns"] == 1
    assert by_id["sess2"]["title"] == "不要银行，找3只"

    rows = mem.load_session("sess1")
    assert [r["turn"] for r in rows] == [1, 2]
    assert rows[1]["action"] == "revise" and rows[1]["changes"] == ["收紧估值"]
    assert rows[0]["strategy"]["limit"] == 5

    mem.delete_session("sess1")
    remaining = mem.list_sessions()
    assert [s["session_id"] for s in remaining] == ["sess2"]
    assert mem.load_session("sess1") == []
    assert mem.count_turns() == 1

