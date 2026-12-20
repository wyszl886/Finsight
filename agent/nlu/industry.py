"""行业词典与口径映射。

数据快照中的行业是东财细分行业（127 个，部分名称带“Ⅱ”后缀）。
用户输入行业时可能：
1. 省略“Ⅱ”后缀（银行 → 银行Ⅱ、游戏 → 游戏Ⅱ）；
2. 使用常见别名（芯片 → 半导体、券商 → 证券Ⅱ）；
3. 使用上位大类（汽车 → 乘用车/商用车/汽车零部件/汽车服务/摩托车及其他）。

本模块统一负责：
- 从当前快照动态生成“去后缀”别名；
- 维护常见大类/口语行业映射；
- 长词优先、整词匹配（避免“电力设备”误命中“电力”）；
- 识别“不要/排除/除了 XX”等排除上下文。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from ..tools.screen import load_scan

# 排除词（与 rules.py 共用；顺序不影响匹配结果）
EXCLUDE_WORDS = [
    "不要", "排除", "不买", "去掉", "避开", "不碰", "剔除", "不想买",
    "除了", "除开", "不含", "不包括", "不要买", "别买", "不想要",
]

# 静态别名 / 大类映射 -> 快照中的东财行业名（运行时按实际数据过滤）
INDUSTRY_ALIASES: dict[str, list[str]] = {
    # 原有别名（保持兼容）
    "银行": ["银行Ⅱ"],
    "白酒": ["白酒Ⅱ"],
    "券商": ["证券Ⅱ"],
    "证券": ["证券Ⅱ"],
    "保险": ["保险Ⅱ"],
    "芯片": ["半导体"],
    "集成电路": ["半导体"],
    "半导体": ["半导体"],
    "软件": ["软件开发"],
    "电力": ["电力"],
    "水电": ["电力"],
    "水电股": ["电力"],
    "医药": ["化学制药", "中药Ⅱ", "生物制品", "医疗器械", "医疗服务", "医药商业"],
    "地产": ["房地产开发", "房地产服务"],
    "房地产": ["房地产开发", "房地产服务"],
    "新能源": ["电池", "光伏设备", "风电设备", "能源金属"],
    # 常见大类（申万一级/口语）
    "电力设备": ["电池", "光伏设备", "风电设备", "电网设备", "电机Ⅱ", "其他电源设备Ⅱ"],
    "汽车": ["乘用车", "商用车", "汽车零部件", "汽车服务", "摩托车及其他"],
    "机械设备": ["通用设备", "专用设备", "工程机械", "自动化设备", "轨交设备Ⅱ"],
    "机械": ["通用设备", "专用设备", "工程机械", "自动化设备", "轨交设备Ⅱ"],
    "食品饮料": ["白酒Ⅱ", "非白酒", "饮料乳品", "食品加工", "休闲食品", "调味发酵品Ⅱ"],
    "传媒": ["出版", "广告营销", "影视院线", "游戏Ⅱ", "数字媒体", "电视广播Ⅱ"],
    "计算机": ["IT服务Ⅱ", "软件开发", "计算机设备"],
    "国防军工": ["军工电子Ⅱ", "地面兵装Ⅱ", "航天装备Ⅱ", "航海装备Ⅱ", "航空装备Ⅱ"],
    "军工": ["军工电子Ⅱ", "地面兵装Ⅱ", "航天装备Ⅱ", "航海装备Ⅱ", "航空装备Ⅱ"],
    "电子": ["半导体", "元件", "光学光电子", "消费电子", "其他电子Ⅱ", "电子化学品Ⅱ"],
    "通信": ["通信服务", "通信设备"],
    "家用电器": ["白色家电", "黑色家电", "小家电", "厨卫电器", "照明设备Ⅱ", "家电零部件Ⅱ", "其他家电Ⅱ"],
    "家电": ["白色家电", "黑色家电", "小家电", "厨卫电器", "照明设备Ⅱ", "家电零部件Ⅱ", "其他家电Ⅱ"],
    "有色金属": ["工业金属", "贵金属", "小金属", "能源金属", "金属新材料"],
    "有色": ["工业金属", "贵金属", "小金属", "能源金属", "金属新材料"],
    "钢铁": ["普钢", "特钢Ⅱ", "冶钢原料"],
    "煤炭": ["煤炭开采", "焦炭Ⅱ"],
    "石油石化": ["油气开采Ⅱ", "油服工程", "炼化及贸易"],
    "石油": ["油气开采Ⅱ", "油服工程", "炼化及贸易"],
    "石化": ["油气开采Ⅱ", "油服工程", "炼化及贸易"],
    "基础化工": ["化学制品", "化学原料", "化学纤维", "塑料", "橡胶", "农化制品", "非金属材料Ⅱ"],
    "化工": ["化学制品", "化学原料", "化学纤维", "塑料", "橡胶", "农化制品", "非金属材料Ⅱ"],
    "建筑材料": ["水泥", "玻璃玻纤", "装修建材"],
    "建材": ["水泥", "玻璃玻纤", "装修建材"],
    "建筑装饰": ["专业工程", "基础建设", "房屋建设Ⅱ", "装修装饰Ⅱ", "工程咨询服务Ⅱ"],
    "建筑": ["专业工程", "基础建设", "房屋建设Ⅱ", "装修装饰Ⅱ", "工程咨询服务Ⅱ"],
    "轻工制造": ["造纸", "包装印刷", "家居用品", "文娱用品"],
    "纺织服饰": ["纺织制造", "服装家纺", "饰品"],
    "纺织服装": ["纺织制造", "服装家纺", "饰品"],
    "商贸零售": ["一般零售", "专业连锁Ⅱ", "互联网电商", "贸易Ⅱ", "旅游零售Ⅱ"],
    "社会服务": ["旅游及景区", "酒店餐饮", "教育", "专业服务", "体育Ⅱ"],
    "农林牧渔": ["种植业", "养殖业", "渔业", "林业Ⅱ", "饲料", "农产品加工", "动物保健Ⅱ"],
    "农业": ["种植业", "养殖业", "渔业", "林业Ⅱ", "饲料", "农产品加工", "动物保健Ⅱ"],
    "交通运输": ["物流", "铁路公路", "航运港口", "航空机场"],
    "交运": ["物流", "铁路公路", "航运港口", "航空机场"],
    "公用事业": ["电力", "燃气Ⅱ"],
    "环保": ["环保设备Ⅱ", "环境治理"],
    "房地产服务": ["房地产服务"],
    "非银金融": ["证券Ⅱ", "保险Ⅱ", "多元金融"],
    "美容护理": ["化妆品", "个护用品", "医疗美容"],
    "医药生物": ["化学制药", "中药Ⅱ", "生物制品", "医疗器械", "医疗服务", "医药商业"],
    # 常见短词 / 口语
    "光伏": ["光伏设备"],
    "风电": ["风电设备"],
    "电网": ["电网设备"],
    "电机": ["电机Ⅱ"],
    "黄金": ["贵金属"],
    "旅游": ["旅游及景区", "旅游零售Ⅱ", "酒店餐饮"],
    "酒店": ["酒店餐饮"],
    "个护": ["个护用品"],
    "医美": ["医疗美容"],
    "服装": ["服装家纺"],
    "纺织": ["纺织制造"],
    "包装": ["包装印刷"],
    "家居": ["家居用品"],
    "文娱": ["文娱用品"],
    "养殖": ["养殖业"],
    "航运": ["航运港口"],
    "港口": ["航运港口"],
    "机场": ["航空机场"],
    "铁路": ["铁路公路"],
    "公路": ["铁路公路"],
    "影视": ["影视院线"],
    "院线": ["影视院线"],
    "广告": ["广告营销"],
    "综合行业": ["综合Ⅱ"],
}

# 去掉“Ⅱ”后会与常见词冲突的行业基名，不做自动去后缀别名
# （例如“综合”会误命中“综合得分”）
_AMBIGUOUS_BASE_NAMES = {"综合"}

SUFFIXES = ("Ⅱ", "II")


def strip_industry_suffix(name: str) -> str:
    s = str(name or "").strip()
    for suffix in SUFFIXES:
        if s.endswith(suffix):
            return s[: -len(suffix)].strip()
    return s


def display_industry(name: str) -> str:
    """界面展示用：去掉申万二级/东财的“Ⅱ”后缀。"""
    return strip_industry_suffix(name) or str(name or "")


def snapshot_industries() -> list[str]:
    df = load_scan()
    return sorted(set(df["industry"].dropna().astype(str)))


@lru_cache(maxsize=8)
def _alias_entries_cached(known_tuple: tuple[str, ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    known = set(known_tuple)
    alias_map: dict[str, list[str]] = {}

    # 1) 快照行业本身 + 去“Ⅱ”后缀 + NFKC 后的“II”写法（输入规范化会把 Ⅱ 转成 II）
    for industry in sorted(known):
        alias_map.setdefault(industry, [industry])
        nfkc_form = industry.replace("Ⅱ", "II")
        if nfkc_form != industry:
            alias_map.setdefault(nfkc_form, [industry])
        base = strip_industry_suffix(industry)
        if base and base != industry and base not in _AMBIGUOUS_BASE_NAMES:
            alias_map.setdefault(base, [industry])

    # 2) 静态别名/大类覆盖（目标必须是当前快照里真实存在的行业）
    for alias, targets in INDUSTRY_ALIASES.items():
        valid = [t for t in targets if t in known]
        if valid:
            alias_map[alias] = list(dict.fromkeys(valid))

    entries = sorted(alias_map.items(), key=lambda kv: (-len(kv[0]), kv[0]))
    return tuple((alias, tuple(targets)) for alias, targets in entries)


def alias_entries(known: set[str] | list[str] | None = None) -> list[tuple[str, tuple[str, ...]]]:
    if known is None:
        known = set(snapshot_industries())
    known_tuple = tuple(sorted(set(known)))
    return list(_alias_entries_cached(known_tuple))


def lookup_industry_alias(term: str, known: set[str] | list[str]) -> list[str]:
    """把单个词映射为快照行业列表；找不到返回 []。"""
    s = str(term or "").strip()
    if not s:
        return []
    known_set = set(known)
    if s in known_set:
        return [s]
    for alias, targets in alias_entries(known_set):
        if alias == s:
            return list(targets)
    # 也尝试去后缀
    base = strip_industry_suffix(s)
    if base != s:
        for alias, targets in alias_entries(known_set):
            if alias == base:
                return list(targets)
    return []


def _exclude_prefix_re() -> str:
    exclude_pat = "|".join(sorted(EXCLUDE_WORDS, key=len, reverse=True))
    return rf"(?:{exclude_pat})\s*(?:[^，,。；;\s的]{{0,6}}[和与及、])?\s*"


def _is_excluded_at(text: str, start: int) -> bool:
    prefix = text[max(0, start - 16):start]
    if not prefix:
        return False
    pat = _exclude_prefix_re() + r"$"
    return re.search(pat, prefix) is not None


@dataclass
class IndustryResolution:
    included: set[str] = field(default_factory=set)
    excluded: set[str] = field(default_factory=set)
    recognized: list[str] = field(default_factory=list)
    matched_terms: list[str] = field(default_factory=list)
    excluded_terms: set[str] = field(default_factory=set)


def resolve_industries(
    text: str,
    known: set[str] | list[str] | None = None,
) -> IndustryResolution:
    """从文本里解析包含/排除的行业（长词优先、整词匹配、屏蔽重叠）。"""
    if known is None:
        known = set(snapshot_industries())
    known_set = set(known)
    res = IndustryResolution()
    if not text or not known_set:
        return res

    claimed: list[tuple[int, int]] = []
    entries = alias_entries(known_set)

    for alias, targets in entries:
        if not alias or alias not in text:
            continue
        for m in re.finditer(re.escape(alias), text):
            start, end = m.span()
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            claimed.append((start, end))
            if alias not in res.matched_terms:
                res.matched_terms.append(alias)
            if _is_excluded_at(text, start):
                if alias not in res.excluded_terms:
                    res.excluded_terms.add(alias)
                res.excluded.update(targets)
            else:
                res.included.update(targets)
                if len(targets) == 1 and alias == targets[0]:
                    label = f"行业：{alias}"
                elif len(targets) == 1:
                    label = f"行业：{alias} → {targets[0]}"
                else:
                    label = f"行业：{alias} → {'/'.join(targets)}"
                if label not in res.recognized:
                    res.recognized.append(label)

    return res


def suggest_industries(
    text: str,
    known: set[str] | list[str] | None = None,
    limit: int = 3,
    min_score: float = 0.5,
) -> list[str]:
    """对未识别到的短行业词给出近似候选（基于字符序列相似度）。"""
    from difflib import SequenceMatcher

    s = str(text or "").strip()
    if not s or len(s) > 12:
        return []
    known_set = set(known) if known is not None else set(snapshot_industries())
    scored: list[tuple[float, str]] = []
    for alias, _targets in alias_entries(known_set):
        if len(alias) < 2:
            continue
        score = SequenceMatcher(None, s, alias).ratio()
        if score >= min_score:
            scored.append((score, alias))
    scored.sort(key=lambda item: (-item[0], -len(item[1]), item[1]))
    out: list[str] = []
    for _, alias in scored:
        if alias not in out:
            out.append(alias)
        if len(out) >= limit:
            break
    return out


def alias_prompt_text(known: set[str] | list[str] | None = None) -> str:
    """给 LLM Prompt 用的行业别名说明（只列静态别名/大类）。"""
    known_set = set(known) if known is not None else set(snapshot_industries())
    parts: list[str] = []
    for alias, targets in INDUSTRY_ALIASES.items():
        valid = [t for t in targets if t in known_set]
        if valid:
            parts.append(f"{alias}→{'/'.join(valid)}")
    return "；".join(parts)


def fuzzy_terms() -> set[str]:
    """供模糊纠错/保护使用的行业词表。

    返回所有长度 >= 2 的行业词：模糊纠错只改长度 >= 3 的词，
    2 字词仅用于“精确命中保护”，避免“不要白酒”被误改。
    """
    terms: set[str] = set()
    try:
        known = snapshot_industries()
    except Exception:  # noqa: BLE001 - 数据不可用时退回静态词表
        known = []
    for name in known:
        base = strip_industry_suffix(name)
        if len(base) >= 2 and base not in _AMBIGUOUS_BASE_NAMES:
            terms.add(base)
    for alias, targets in INDUSTRY_ALIASES.items():
        if len(alias) >= 2:
            terms.add(alias)
        for t in targets:
            base = strip_industry_suffix(t)
            if len(base) >= 2 and base not in _AMBIGUOUS_BASE_NAMES:
                terms.add(base)
    return terms


__all__ = [
    "EXCLUDE_WORDS", "INDUSTRY_ALIASES", "IndustryResolution",
    "alias_entries", "alias_prompt_text", "display_industry",
    "fuzzy_terms", "lookup_industry_alias", "resolve_industries",
    "snapshot_industries", "strip_industry_suffix", "suggest_industries",
]
