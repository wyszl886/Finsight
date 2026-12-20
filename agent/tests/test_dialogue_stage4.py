"""阶段 4 验收：对话管理器——澄清问答、增量修订、撤销。"""
from agent.dialogue.manager import DialogueManager


def test_new_query_generates_clarification():
    m = DialogueManager()
    outcome = m.handle_turn("想找便宜的股票，找5只")
    assert outcome.action == "new"
    assert [q.slot for q in outcome.questions] == ["便宜"]
    assert len(m.history) == 1
    assert m.current_strategy.limit == 5


def test_answer_by_free_text_merges_into_strategy():
    m = DialogueManager()
    m.handle_turn("想找便宜的股票，找5只")
    outcome = m.handle_turn("选低股价")
    assert outcome.action == "answer"
    assert outcome.result.source == "clarify"
    assert outcome.changes
    assert outcome.questions == []
    assert m.current_strategy.constraints.max_price == 10
    assert m.current_strategy.limit == 5
    assert not any(c.field == "pe" for c in m.current_strategy.conditions)
    # 回答记作一轮，可撤销回默认策略
    assert len(m.history) == 2
    prev = m.undo()
    assert prev is not None
    assert any(c.field == "pe" for c in m.current_strategy.conditions)
    assert m.current_strategy.constraints.max_price is None


def test_answer_multiple_questions_via_ui_dict():
    m = DialogueManager()
    outcome = m.handle_turn("我只有 5000 块，想找几只便宜又稳的股票")
    slots = {q.slot for q in outcome.questions}
    assert len(slots) == 2
    # 按 Jaccard 影响度从大到小，优先追问 便宜(0.11) 与 稳(0.43)，数量(0.50) 被截断
    assert slots == {"便宜", "稳"}
    assert any(s.get("slot") == "数量" and "超过最大追问数" in s.get("reason", "")
               for s in outcome.skipped)
    answers = {"便宜": "low_pe", "稳": "low_risk"}
    answered = m.answer_questions(answers)
    assert answered is not None
    assert answered.action == "answer"
    assert answered.questions == []
    assert m.current_strategy.risk.exclude_high is True
    assert m.current_strategy.limit == 10
    assert not any(c.field == "vol_20_pct" for c in m.current_strategy.conditions)
    assert any(c.field == "pe" and float(c.value) == 30 for c in m.current_strategy.conditions)


def test_revision_after_query_keeps_context():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找10只")
    outcome = m.handle_turn("太贵了")
    assert outcome.action == "revise"
    pe = next(c for c in outcome.strategy.conditions if c.field == "pe")
    assert float(pe.value) == 24
    assert outcome.strategy.limit == 10
    assert outcome.changes == ["收紧估值：市盈率 上限 30 → 24"]
    assert len(m.history) == 2

    outcome2 = m.handle_turn("不要银行")
    assert outcome2.action == "revise"
    assert "银行Ⅱ" in m.current_strategy.universe.exclude_industries
    assert any(c.field == "pe" for c in m.current_strategy.conditions)

    outcome3 = m.handle_turn("按5日涨幅排序")
    assert outcome3.action == "revise"
    assert m.current_strategy.ranking.by == "ret_5_pct"

    outcome4 = m.handle_turn("只要5只")
    assert outcome4.action == "revise"
    assert m.current_strategy.limit == 5


def test_undo_restores_previous_turn():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找10只")
    m.handle_turn("太贵了")
    m.handle_turn("只要3只")
    assert len(m.history) == 3
    prev = m.undo()
    assert prev is not None
    assert m.turn == 2
    assert m.current_strategy.limit == 10
    pe = next(c for c in m.current_strategy.conditions if c.field == "pe")
    assert float(pe.value) == 24
    assert m.can_undo
    prev2 = m.undo()
    assert prev2 is not None
    assert float(next(c for c in m.current_strategy.conditions if c.field == "pe").value) == 30
    assert not m.can_undo


def test_pending_clarification_dropped_when_user_switches_query():
    m = DialogueManager()
    m.handle_turn("想找便宜的股票，找5只")
    assert m.pending_questions
    outcome = m.handle_turn("半导体，按60日涨幅排序，找5只")
    assert outcome.action == "new"
    assert outcome.strategy.universe.industries == ["半导体"]
    assert outcome.questions == []
    assert m.pending_questions == []


def test_disable_clarify_flag():
    m = DialogueManager(enable_clarify=False)
    outcome = m.handle_turn("想找便宜的股票，找5只")
    assert outcome.questions == []
    assert m.pending_questions == []


def test_reset_clears_state():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")
    m.handle_turn("太贵了")
    m.reset()
    assert m.history == [] and m.turn == 0 and m.pending_questions == []
    assert m.current_strategy is None
