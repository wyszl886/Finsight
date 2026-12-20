"""行业词典与口径映射测试（去 Ⅱ 后缀、大类映射、长词优先、排除）。"""
import pytest

from agent.dialogue.manager import DialogueManager
from agent.nlu.industry import (
    display_industry,
    lookup_industry_alias,
    resolve_industries,
    snapshot_industries,
    strip_industry_suffix,
)
from agent.nlu.rules import parse
from agent.tools.screen import load_scan, screen


def test_snapshot_has_127_industries():
    assert len(snapshot_industries()) == 127


def test_strip_industry_suffix_and_display():
    assert strip_industry_suffix("银行Ⅱ") == "银行"
    assert strip_industry_suffix("游戏Ⅱ") == "游戏"
    assert strip_industry_suffix("半导体") == "半导体"
    assert display_industry("医药商业") == "医药商业"
    assert display_industry("中药Ⅱ") == "中药"


def test_every_snapshot_industry_base_name_is_resolvable():
    known = snapshot_industries()
    skipped = []
    for industry in known:
        base = strip_industry_suffix(industry)
        # “综合”会与“综合得分”冲突，不做自动去后缀别名，保留完整名“综合Ⅱ”
        if base == "综合":
            skipped.append(industry)
            res = resolve_industries("综合Ⅱ", known)
            assert industry in res.included
            continue
        res = resolve_industries(base, known)
        assert industry in res.included, f"{base!r} 未映射到 {industry!r}"
    assert skipped == ["综合Ⅱ"]


def test_ambiguity_guard_for_zonghe_score():
    r = parse("综合得分大于0.5")
    assert r.strategy.universe.industries == []
    assert any(c.field == "score" for c in r.strategy.conditions)
    r2 = parse("综合Ⅱ")
    assert r2.strategy.universe.industries == ["综合Ⅱ"]


@pytest.mark.parametrize("text,expected", [
    ("汽车", {"乘用车", "商用车", "汽车零部件", "汽车服务", "摩托车及其他"}),
    ("医药", {"化学制药", "中药Ⅱ", "生物制品", "医疗器械", "医疗服务", "医药商业"}),
    ("电力设备", {"电池", "光伏设备", "风电设备", "电网设备", "电机Ⅱ", "其他电源设备Ⅱ"}),
    ("食品饮料", {"白酒Ⅱ", "非白酒", "饮料乳品", "食品加工", "休闲食品", "调味发酵品Ⅱ"}),
    ("传媒", {"出版", "广告营销", "影视院线", "游戏Ⅱ", "数字媒体", "电视广播Ⅱ"}),
    ("计算机", {"IT服务Ⅱ", "软件开发", "计算机设备"}),
    ("机械设备", {"通用设备", "专用设备", "工程机械", "自动化设备", "轨交设备Ⅱ"}),
    ("国防军工", {"军工电子Ⅱ", "地面兵装Ⅱ", "航天装备Ⅱ", "航海装备Ⅱ", "航空装备Ⅱ"}),
    ("美容护理", {"化妆品", "个护用品", "医疗美容"}),
])
def test_broad_industry_mapping(text, expected):
    r = parse(text)
    assert set(r.strategy.universe.industries) == expected
    assert r.strategy.universe.exclude_industries == []
    res = screen(r.strategy)
    assert res.n_universe > 0
    assert res.n_returned > 0
    assert set(res.table["industry"]).issubset(expected)


def test_power_equipment_does_not_match_power():
    r = parse("电力设备，找5只")
    inds = set(r.strategy.universe.industries)
    assert "电力" not in inds
    assert "电网设备" in inds and "光伏设备" in inds
    r2 = parse("电力，找5只")
    assert r2.strategy.universe.industries == ["电力"]


def test_bare_industry_queries_work_end_to_end():
    for text, expected in [("银行", "银行Ⅱ"), ("游戏", "游戏Ⅱ"), ("汽车零部件", "汽车零部件"),
                           ("半导体", "半导体"), ("白酒", "白酒Ⅱ"), ("汽车", "汽车零部件")]:
        m = DialogueManager()
        outcome = m.handle_turn(text)
        assert outcome.action == "new", text
        assert expected in outcome.strategy.universe.industries, text
        res = screen(outcome.strategy)
        assert res.n_returned > 0, text
        if text == "银行":
            assert res.n_matched == 41


@pytest.mark.parametrize("text,expected", [
    ("不要银行，找3只", {"银行Ⅱ"}),
    ("不要医药，找5只", {"化学制药", "中药Ⅱ", "生物制品", "医疗器械", "医疗服务", "医药商业"}),
    ("不要白酒和券商，找10只", {"白酒Ⅱ", "证券Ⅱ"}),
    ("除了银行别的都行，找5只", {"银行Ⅱ"}),
    ("不要地产，找5只", {"房地产开发", "房地产服务"}),
    ("不要电力设备，找5只", {"电池", "光伏设备", "风电设备", "电网设备", "电机Ⅱ", "其他电源设备Ⅱ"}),
])
def test_industry_exclusion_broad_and_coordinated(text, expected):
    r = parse(text)
    assert set(r.strategy.universe.exclude_industries) == expected
    assert r.strategy.universe.industries == []


def test_unknown_industry_goes_to_guidance_with_hint():
    known = snapshot_industries()
    assert resolve_industries("机器人", known).included == set()
    m = DialogueManager()
    outcome = m.handle_turn("机器人")
    assert outcome.action == "guidance"
    assert "行业名" in outcome.result.notes[0]


def test_near_industry_typo_gets_candidate_suggestion():
    m = DialogueManager()
    outcome = m.handle_turn("很行")
    assert outcome.action == "guidance"
    assert "银行" in outcome.result.notes[0]
    assert "想找" in outcome.result.notes[0]


def test_lookup_alias_and_holdout_exact_industry():
    known = snapshot_industries()
    assert lookup_industry_alias("游戏", known) == ["游戏Ⅱ"]
    assert lookup_industry_alias("医药商业", known) == ["医药商业"]
    assert lookup_industry_alias("不存在的行业", known) == []
