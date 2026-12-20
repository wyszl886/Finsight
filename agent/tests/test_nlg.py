"""模板式 NLG 测试：摘要/候选区文案与筛选数字一致。"""
from types import SimpleNamespace

from agent.dialogue.manager import DialogueManager
from agent.nlu.nlg import (
    build_summary,
    describe_sort,
    format_condition,
    render_candidate_caption,
    render_conditions,
    render_industry_summary,
    render_result_line,
)
from agent.nlu.rules import parse
from agent.schema import Condition
from agent.tools.screen import screen


def test_format_condition_fallbacks():
    assert format_condition(Condition(field="pe", op="lte", value=30, text="市盈率 ≤ 30")) == "市盈率 ≤ 30"
    assert format_condition({"field": "pe", "op": "lte", "value": 30}) == "市盈率 ≤ 30"
    assert format_condition({"field": "total_mv_yi", "op": "between", "value": [50, 500]}) == "总市值 50–500"
    conds = render_conditions(parse("市盈率低于30，ROE大于10，找5只").strategy)
    assert len(conds) == 2 and any("市盈率" in c for c in conds) and any("ROE" in c for c in conds)


def test_describe_sort():
    assert describe_sort(parse("银行").strategy) == "综合得分降序"
    assert describe_sort(parse("银行，按60日涨幅排序").strategy) == "60日涨幅降序"
    assert describe_sort(parse("按市盈率从低到高排序").strategy) == "市盈率升序"


def test_industry_summary_uses_screen_numbers():
    m = DialogueManager()
    outcome = m.handle_turn("银行")
    res = screen(outcome.strategy)
    line = render_industry_summary(outcome.strategy, res)
    assert "银行" in line
    assert "银行Ⅱ" not in line  # 展示层去掉 Ⅱ
    assert f"共命中 {res.n_matched} 只" in line
    assert f"展示前 {res.n_returned} 只" in line
    assert res.n_matched == 41 and res.n_returned == 10


def test_build_summary_contains_counts_and_sorting():
    m = DialogueManager()
    outcome = m.handle_turn("汽车，找5只")
    res = screen(outcome.strategy)
    summary = build_summary(outcome, res)
    assert "**行业筛选：**" in summary
    assert "汽车" in summary
    assert f"共命中 {res.n_matched} 只" in summary
    assert f"命中 {res.n_matched} 只，展示 {res.n_returned} 只" in summary
    assert "排序：综合得分降序" in summary
    assert f"数据截至 {res.data_date}" in summary
    assert "乘用车" in summary  # recognized 保留映射说明


def test_candidate_caption_and_result_line_consistency():
    res = SimpleNamespace(
        n_universe=100, n_after_conditions=40, n_matched=37, n_returned=10,
        data_date="2026-12-14",
    )
    strategy = parse("半导体，按60日涨幅排序，找10只").strategy
    caption = render_candidate_caption(res, strategy)
    assert caption == "共命中 37 只，当前展示前 10 只，排序：60日涨幅降序"
    line = render_result_line(strategy, res)
    assert "候选池 100" in line and "条件后 40" in line
    assert "命中 37 只，展示 10 只" in line
    assert "排序：60日涨幅降序" in line and "2026-12-14" in line
