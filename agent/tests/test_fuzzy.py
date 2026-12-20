"""模糊纠错测试：错别字纠正 + 正常查询不误改。"""
from agent.nlu.fuzzy import find_corrections, fuzzy_correct, levenshtein, similarity
from agent.nlu.normalize import normalize_text
from agent.nlu.rules import parse


def test_levenshtein_and_similarity():
    assert levenshtein("半导休", "半导体") == 1
    assert levenshtein("abc", "abc") == 0
    assert levenshtein("", "abc") == 3
    assert similarity("半导休", "半导体") == 2 / 3


def test_fuzzy_correct_industry_typos():
    assert fuzzy_correct("光伏设各") == "光伏设备"
    assert fuzzy_correct("半导休板块") == "半导体板块"
    assert fuzzy_correct("医疗器戒") == "医疗器械"
    corr = find_corrections("光伏设各，半导休")
    assert [(old, new) for _, _, old, new in corr] == [("光伏设各", "光伏设备"), ("半导休", "半导体")]


def test_parse_industry_typo_end_to_end():
    r = parse("光伏设各，找5只")
    assert r.strategy.universe.industries == ["光伏设备"]
    assert r.strategy.limit == 5

    r2 = parse("半导休板块，找5只")
    assert r2.strategy.universe.industries == ["半导体"]

    r3 = parse("电力设各，找5只")
    assert "电网设备" in r3.strategy.universe.industries
    assert "电力" not in r3.strategy.universe.industries

    r4 = parse("医疗器戒，找5只")
    assert r4.strategy.universe.industries == ["医疗器械"]


def test_fuzzy_does_not_break_exact_short_industry_words():
    # 不要白酒和券商 曾因 要白酒→非白酒 的误纠正被破坏
    assert normalize_text("不要白酒和券商，找10只") == "不要白酒和券商,找10只"
    r = parse("不要白酒和券商，找10只")
    assert set(r.strategy.universe.exclude_industries) == {"白酒Ⅱ", "证券Ⅱ"}
    assert r.strategy.universe.industries == []


def test_fuzzy_does_not_change_different_metrics_or_time_periods():
    cases = [
        "成交量大于100万",
        "按一个月涨幅排序，找5只",
        "按20日涨幅排序，找5只",
        "60日动量因子大于80",
        "大额减持",
        "ROE大于10",
        "PE低于30",
        "市赢率低于30",  # 精确 TYPO_MAP 仍应生效
    ]
    for text in cases:
        norm = normalize_text(text)
        if text == "市赢率低于30":
            assert norm == "市盈率低于30"
        else:
            assert norm == text.replace("，", ","), (text, norm)


def test_fuzzy_does_not_touch_ordinary_queries():
    queries = [
        "市盈率低于30，找5只",
        "毛利率大于30%，ROE大于10，找5只",
        "小盘股，按60日涨幅排序，找10只",
        "我只有5000块，想找几只便宜又稳的股票",
        "不要银行，股价20块以下，找5只",
        "帮我预测明天哪只股票会涨，找5只",
        "自动下单买入，找5只",
    ]
    for q in queries:
        assert normalize_text(q) == q.replace("，", ","), q
