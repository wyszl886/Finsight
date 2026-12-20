"""轻量中文模糊纠错（无第三方依赖）。

只针对“行业词 / 核心指标词”做高置信纠正：
- 词表来自快照行业基名 + 行业别名/大类 + 核心指标词（长度 >= 3）；
- 等长窗口最多允许 1 个字符替换（如 半导休→半导体、光伏设各→光伏设备）；
- 不做 2 字词模糊替换，避免“电影→电力”这类误纠正；
- 设置阈值与长度保护，正常查询不会被误改。
"""
from __future__ import annotations

from functools import lru_cache

# 模糊纠错只保留高置信、长且不宜互相混淆的术语；
# 2–3 字指标词（如 成交额/成交量、毛利率/净利率）交给 normalize.TYPO_MAP 精确处理，
# 含数字/时间词的表述（60日涨幅/一个月涨幅）不做模糊替换。
CORE_METRIC_TERMS: tuple[str, ...] = (
    "净资产收益率", "净利润同比", "净利同比", "净利润增速", "营收同比",
    "营业收入同比", "市盈率分位", "市净率分位", "估值分位", "综合得分",
    "得分百分位", "均线趋势", "质押比例", "股权质押比例", "商誉占净资产",
    "数据覆盖率", "动量得分", "估值得分", "质量得分", "成长得分", "风险得分",
    "技术面得分", "综合评分", "毛利率因子", "成长因子",
)


def levenshtein(a: str, b: str) -> int:
    """标准编辑距离（插入/删除/替换代价均为 1）。"""
    a, b = str(a), str(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    return (max_len - levenshtein(a, b)) / max_len


@lru_cache(maxsize=1)
def _default_lexicon_cached() -> tuple[str, ...]:
    terms: set[str] = set(CORE_METRIC_TERMS)
    try:
        from .industry import fuzzy_terms
        terms.update(fuzzy_terms())
    except Exception:  # noqa: BLE001 - 数据/词表不可用时只用指标词
        pass
    return tuple(sorted(t for t in terms if len(t) >= 2))


def default_lexicon() -> list[str]:
    return list(_default_lexicon_cached())


def clear_lexicon_cache() -> None:
    _default_lexicon_cached.cache_clear()


def _is_term_char(ch: str) -> bool:
    return ch.isalnum() or "一" <= ch <= "鿿"


def find_corrections(
    text: str,
    lexicon: list[str] | tuple[str, ...] | None = None,
) -> list[tuple[int, int, str, str]]:
    """返回 [(start, end, 原片段, 纠正后词)]，不重叠、长词优先。"""
    if not text:
        return []
    terms = list(lexicon) if lexicon is not None else default_lexicon()
    all_terms = sorted({t for t in terms if len(t) >= 2}, key=len, reverse=True)
    by_len: dict[int, set[str]] = {}
    for term in all_terms:
        if len(term) >= 3:
            by_len.setdefault(len(term), set()).add(term)
    if not by_len:
        return []

    # 先占住精确命中的词：长词（>=3）硬保护；2 字词只做软保护（防止
    # “不要白酒”误改成“不非白酒”，同时允许“光伏设各”→“光伏设备”）
    hard_claimed: list[tuple[int, int]] = []
    short_claimed: list[tuple[int, int]] = []
    for term in all_terms:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx < 0:
                break
            span = (idx, idx + len(term))
            if len(term) >= 3:
                hard_claimed.append(span)
            else:
                short_claimed.append(span)
            start = idx + 1

    candidates: list[tuple[int, int, str, str]] = []
    for length, term_set in sorted(by_len.items(), reverse=True):
        sorted_terms = sorted(term_set)
        for i in range(0, len(text) - length + 1):
            window = text[i:i + length]
            if window in term_set:
                continue
            if not all(_is_term_char(ch) for ch in window):
                continue
            if any(i < c_end and c_start < i + length for c_start, c_end in hard_claimed):
                continue
            best: str | None = None
            for term in sorted_terms:
                diff = 0
                for a, b in zip(window, term):
                    if a != b:
                        # 不模糊替换数字/英文（避免 60日↔20日、ROE↔PEE 等语义变化）
                        if a.isascii() or b.isascii():
                            diff = 2
                            break
                        diff += 1
                        if diff > 1:
                            break
                if diff == 1:
                    # 等长窗口的 1 字符替换：3 字词相似度 0.67，4 字及以上更高
                    threshold = 0.66 if length == 3 else 0.75
                    if 1.0 - 1.0 / length >= threshold:
                        best = term
                        break
            if best is not None:
                candidates.append((i, i + length, window, best))

    # 长词优先，其次靠前位置；接受与已占区间不重叠、且不破坏 2 字精确词的候选
    candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
    accepted: list[tuple[int, int, str, str]] = []
    occupied = list(hard_claimed)
    for cand in candidates:
        start, end, _, new_term = cand
        if any(start < c_end and c_start < end for c_start, c_end in occupied):
            continue
        bad_short = False
        for s_start, s_end in short_claimed:
            if not (start < s_end and s_start < end):
                continue
            # 仅允许精确 2 字词作为新词前缀（如 光伏设各 → 光伏设备）
            if not (
                s_start == start
                and len(new_term) >= (s_end - s_start)
                and new_term[: s_end - s_start] == text[s_start:s_end]
            ):
                bad_short = True
                break
        if bad_short:
            continue
        occupied.append((start, end))
        accepted.append(cand)
    accepted.sort(key=lambda item: item[0])
    return accepted


def fuzzy_correct(text: str, lexicon: list[str] | tuple[str, ...] | None = None) -> str:
    """对文本做保守的模糊纠错，返回纠正后的文本。"""
    if not text:
        return text
    corrections = find_corrections(text, lexicon=lexicon)
    if not corrections:
        return text
    out: list[str] = []
    pos = 0
    for start, end, old, new in corrections:
        out.append(text[pos:start])
        out.append(new)
        pos = end
    out.append(text[pos:])
    return "".join(out)


__all__ = [
    "CORE_METRIC_TERMS", "clear_lexicon_cache", "default_lexicon",
    "find_corrections", "fuzzy_correct", "levenshtein", "similarity",
]
