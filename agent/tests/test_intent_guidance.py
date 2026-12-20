"""意图守卫与空查询处理测试。"""
from agent.dialogue.manager import DialogueManager, is_empty_strategy
from agent.nlu.intent import detect_intent
from agent.nlu.rules import parse


def test_detect_intent():
    assert detect_intent("你好") == "greeting"
    assert detect_intent("谢谢！") == "greeting"
    assert detect_intent("你能做什么") == "capability"
    assert detect_intent("可以给出原因吗") == "out_of_scope"
    assert detect_intent("为什么这只股票会涨") == "out_of_scope"
    assert detect_intent("能买吗") == "out_of_scope"
    assert detect_intent("市盈率低于30，找5只") == "screen"
    # 带条件的问候不当作纯问候
    assert detect_intent("你好，市盈率低于30，找5只") == "screen"


def test_greeting_does_not_change_strategy_or_history():
    m = DialogueManager()
    out = m.handle_turn("市盈率低于30，找5只")
    assert out.action == "new"
    assert len(m.history) == 1

    guide = m.handle_turn("你好")
    assert guide.action == "guidance"
    assert len(m.history) == 1
    assert m.current_strategy.conditions[0].field == "pe"
    assert "股票条件筛选助手" in guide.result.notes[0]


def test_out_of_scope_reason_request_is_guidance():
    m = DialogueManager()
    m.handle_turn("市盈率低于30，找5只")
    guide = m.handle_turn("可以给出原因吗")
    assert guide.action == "guidance"
    assert len(m.history) == 1
    assert "不提供原因解释" in guide.result.notes[0]
    assert m.current_strategy.limit == 5


def test_empty_query_and_unsupported_only_are_guidance():
    m = DialogueManager()
    assert m.handle_turn("帮我找一下").action == "guidance"
    assert m.handle_turn("找5只").action == "guidance"
    assert m.handle_turn("").action == "guidance"
    assert m.history == []

    g = m.handle_turn("我只有5000块")
    assert g.action == "guidance"
    assert m.history == []

    g2 = m.handle_turn("高股息，找5只")
    assert g2.action == "guidance"
    assert any("股息率" in n for n in g2.result.notes)
    assert m.history == []


def test_is_empty_strategy():
    assert is_empty_strategy(parse("你好").strategy)
    assert is_empty_strategy(parse("我只有5000块").strategy)
    assert not is_empty_strategy(parse("市盈率低于30，找5只").strategy)
    assert not is_empty_strategy(parse("不要银行，找5只").strategy)
    assert not is_empty_strategy(parse("创业板，找5只").strategy)


def test_guidance_preserves_pending_clarification():
    m = DialogueManager()
    out = m.handle_turn("想找便宜的股票，找5只")
    assert out.questions and m.pending_questions
    guide = m.handle_turn("你好")
    assert guide.action == "guidance"
    assert m.pending_questions  # 引导不会清掉待澄清问题
    answered = m.handle_turn("选低股价")
    assert answered.action == "answer"
    assert m.current_strategy.constraints.max_price == 10
