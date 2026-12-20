"""阶段 5 验收：对话管理器 + 持久化记忆 + 偏好召回。"""
from agent.dialogue.manager import DialogueManager
from agent.nlu.rules import parse
from agent.store.memory import MemoryStore


def test_new_session_recalls_preferences_with_cue(tmp_path):
    db = tmp_path / "memory.sqlite"
    store = MemoryStore(db)
    m1 = DialogueManager(memory=store, session_id="s1")
    m1.handle_turn("我只有5000块，想找几只便宜又稳的股票，不要银行")
    assert store.count_turns(session_id="s1") >= 1

    # 新会话、新实例，复用同一个 SQLite 文件
    m2 = DialogueManager(memory=MemoryStore(db), session_id="s2")
    outcome = m2.handle_turn("还是老样子，市盈率低于20，找5只")
    assert outcome.action == "recall"
    s = outcome.strategy
    assert s.constraints.budget == 5000
    assert s.risk.exclude_high is True
    assert "银行Ⅱ" in s.universe.exclude_industries
    assert any(c.field == "pe" and float(c.value) == 20 for c in s.conditions)
    assert s.limit == 5
    assert any("记忆偏好：预算 5000 元" in c and "来源：" in c for c in outcome.changes)
    assert outcome.result.source.endswith("+memory")


def test_no_recall_cue_does_not_silently_apply_preferences(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    DialogueManager(memory=store, session_id="s1").handle_turn("我只有5000块，不要银行，找5只")
    m2 = DialogueManager(memory=store, session_id="s2")
    outcome = m2.handle_turn("市盈率低于20，找5只")
    assert outcome.action == "new"
    assert outcome.strategy.constraints.budget is None
    assert outcome.strategy.risk.exclude_high is False
    assert "银行Ⅱ" not in outcome.strategy.universe.exclude_industries


def test_recall_without_any_preferences(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    m = DialogueManager(memory=store)
    outcome = m.handle_turn("还是老样子")
    assert outcome.action == "guidance"
    assert any("尚未保存历史偏好" in n for n in outcome.result.notes)
    assert m.history == []


def test_manager_without_memory_still_works():
    m = DialogueManager()
    outcome = m.handle_turn("还是老样子，市盈率低于20，找5只")
    assert outcome.action == "new"
    assert outcome.strategy.constraints.budget is None


def test_revision_turns_are_persisted(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    m = DialogueManager(memory=store, session_id="s1")
    m.handle_turn("不要银行，找5只")
    m.handle_turn("按5日涨幅排序")
    rows = store.recent_turns(limit=10, session_id="s1")
    assert any(r["action"] == "revise" for r in rows)
    assert rows[0]["strategy"]["ranking"]["by"] == "ret_5_pct"
    # 修订中新增的排除行业也会沉淀到偏好
    assert store.load_preferences()["excluded_industries"]["value"]["银行Ⅱ"] >= 1


def test_new_session_keeps_history_and_restore(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    m = DialogueManager(memory=store)
    sid1 = m.session_id
    assert sid1 != "default"
    m.handle_turn("市盈率低于30，找5只")
    m.handle_turn("太贵了")
    assert store.count_turns(session_id=sid1) == 2
    assert len(store.list_sessions()) == 1

    sid2 = m.start_new_session()
    assert sid2 != sid1
    assert m.history == [] and m.turn == 0 and m.current_strategy is None
    m.handle_turn("不要银行，找3只")
    sessions = {s["session_id"]: s for s in store.list_sessions()}
    assert set(sessions) == {sid1, sid2}
    assert sessions[sid1]["n_turns"] == 2
    assert sessions[sid2]["n_turns"] == 1
    assert sessions[sid2]["title"] == "不要银行，找3只"
    # 旧会话完整保留
    assert len(store.load_session(sid1)) == 2

    # 恢复旧会话继续使用
    assert m.load_session(sid1) is True
    assert m.session_id == sid1
    assert len(m.history) == 2 and m.turn == 2
    pe = next(c for c in m.current_strategy.conditions if c.field == "pe")
    assert float(pe.value) == 24
    assert m.current_strategy.limit == 5
    outcome = m.handle_turn("只要3只")
    assert outcome.action == "revise"
    assert m.current_strategy.limit == 3
    assert len(store.load_session(sid1)) == 3
    # 另一个会话不受影响
    assert len(store.load_session(sid2)) == 1


def test_load_unknown_session_returns_false(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    m = DialogueManager(memory=store)
    assert m.load_session("does-not-exist") is False
    assert m.history == []

