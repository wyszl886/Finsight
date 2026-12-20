"""中文查询输入规范化与歧义槽位标准化。

供规则解析（rules.py）与 LLM 解析/混合解析共用：
1. NFKC 全半角统一；
2. 常见繁体字 → 简体（面向财经/选股词汇）；
3. 常见错别字 / 同义写法纠正（市赢率 → 市盈率、ROEE → ROE 等）；
4. 中文数字 / 百分比 / 单位归一（三十 → 30、百分之十 → 10%、五千块 → 5000块）；
5. 歧义槽位名归一化到 5 个枚举（cheap/steady/leader/period/quantity）。
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# 拟改错别字 / 常见变体（按词替换，长词优先）
# ---------------------------------------------------------------------------
TYPO_MAP: dict[str, str] = {
    "市赢率": "市盈率",
    "市盈利": "市盈率",
    "市盈律": "市盈率",
    "市净律": "市净率",
    "净资收益率": "净资产收益率",
    "净资产收益律": "净资产收益率",
    "毛利润": "毛利率",
    "毛利律": "毛利率",
    "换手律": "换手率",
    "涨跌副": "涨跌幅",
    "成交客": "成交额",
    "总市直": "总市值",
    "波动律": "波动率",
    "ROEEE": "ROE",
    "ROEE": "ROE",
    "PEE": "PE",
    "PBB": "PB",
}

# ---------------------------------------------------------------------------
# 常见繁体字 → 简体（覆盖选股查询高频字；逐字映射）
# ---------------------------------------------------------------------------
_TRAD_SIMP_PAIRS = (
    "體体 隻只 個个 塊块 萬万 億亿 漲涨 動动 換换 淨净 資资 產产 負负 債债 "
    "營营 業业 務务 潤润 額额 價价 銀银 證证 險险 龍龙 頭头 盤盘 電电 軟软 "
    "醫医 藥药 導导 積积 風风 屬属 創创 數数 據据 質质 報报 細细 節节 點点 "
    "連连 續续 虧亏 損损 轉转 減减 東东 譽誉 異异 評评 級级 標标 準准 綜综 "
    "長长 蓋盖 變变 買买 賣卖 進进 選选 擇择 這这 們们 嗎吗 沒没 為为 會会 "
    "來来 時时 間间 於于 從从 對对 應应 該该 還还 麼么 樣样 兒儿 開开 關关 "
    "幾几 給给 讓让 說说 請请 幫帮 號号 碼码 錢钱 兩两 單单 雙双 紅红 綠绿 "
    "藍蓝 財财 計计 審审 議议 決决 現现 實实 際际 趨趋 勢势 強强 優优 註注 "
    "釋释 義义 詞词 匯汇 總总 詳详 粗粗 週周 線线 圖图 貼贴 償偿 無无 與与 "
    "動动 損损 益益 負负 債债 權权 證证 資资 本本 利利 營营 收收 支支 出出 "
    "種种 類类 型型 規规 則则 條条 件件 條条 約约 束束 排排 序序 上上 限限 "
    "下下 限限 高高 低低 大大小小 多多 少少 強强 弱弱 穩稳 健健 便便 宜宜 "
    "龍龙 頭头 盤盘 隻只 檔档 檔档 漲涨 跌跌 幅幅 停停 牌牌 融融 資资 券券 "
    "質质 押押 商商 譽誉 微微 盤盘 股股 東东 減减 持持 增增 持持 業業 績绩 "
    "預预 告告 季季 報报 年年 報报 現现 金金 流流 投投 資资 收收 益益 財财 "
    "务务 報报 表表 淨净 資资 產产 收收 入入 成成 本本 費费 用用 稅税 前前 "
)
# 配对解析：每对是“繁体简体”2 个字符；跳过非 2 长度的异常片段
_TRAD_SIMP: dict[int, str] = {}
for _pair in _TRAD_SIMP_PAIRS.split():
    if len(_pair) == 2 and _pair[0] != _pair[1]:
        _TRAD_SIMP[ord(_pair[0])] = _pair[1]


# ---------------------------------------------------------------------------
# 中文数字解析
# ---------------------------------------------------------------------------
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_BIG = {"万": 10000, "亿": 100000000}
_NUM_CHARS = "零〇一二两三四五六七八九十百千万亿"


def cn_to_number(token: str) -> int | None:
    """把中文数字转成整数；无法解析返回 None。"""
    s = str(token or "").strip()
    if not s or any(ch not in _NUM_CHARS for ch in s):
        return None
    if all(ch in _CN_DIGITS for ch in s):
        digits = "".join(str(_CN_DIGITS[ch]) for ch in s)
        return int(digits) if digits else None
    total = 0
    section = 0
    number = 0
    for ch in s:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        elif ch in _CN_BIG:
            unit = _CN_BIG[ch]
            section += number
            if section == 0:
                section = 1
            total += section * unit
            section = 0
            number = 0
        else:
            return None
    return total + section + number


_PERCENT_RE = re.compile(rf"百分之\s*([{_NUM_CHARS}]+)")
_CMP = r"低于|小于|不超过|不高于|大于|高于|超过|不低于|不小于|<=|≤|<|>=|≥|>"
_CMP_NUM_RE = re.compile(rf"((?:{_CMP})\s*)([{_NUM_CHARS}]+)")
_METRIC_WORDS = (
    r"市盈率|PE|市净率|PB|ROE|净资产收益率|毛利率|净利润同比|净利同比|净利润增速|"
    r"营收同比|营业收入同比|成交额|换手率|涨跌幅|波动率|股价|价格|单价|收盘价|"
    r"(?<!流通)市值|上市天数|综合得分|得分百分位|涨幅|动量|质押比例|商誉"
)
_METRIC_NUM_RE = re.compile(
    rf"((?:{_METRIC_WORDS})\s*(?:{_CMP})?\s*)([{_NUM_CHARS}]+)"
    rf"(?=\s*(?:%|元|块|亿|万|倍|天|日|个交易日|以上|以下|以内|，|,|。|？|\?|$|\s))"
)
_UNIT_NUM_RE = re.compile(
    rf"([{_NUM_CHARS}]+)\s*(%|元|块|亿|万|倍|天|个交易日|日(?!期))"
)


def _normalize_numbers(text: str) -> str:
    def repl_percent(m: re.Match) -> str:
        n = cn_to_number(m.group(1))
        return f"{n}%" if n is not None else m.group(0)

    def repl_num(m: re.Match) -> str:
        n = cn_to_number(m.group(2))
        return f"{m.group(1)}{n}" if n is not None else m.group(0)

    def repl_metric(m: re.Match) -> str:
        n = cn_to_number(m.group(2))
        return f"{m.group(1)}{n}" if n is not None else m.group(0)

    def repl_unit(m: re.Match) -> str:
        n = cn_to_number(m.group(1))
        return f"{n}{m.group(2)}" if n is not None else m.group(0)

    out = _PERCENT_RE.sub(repl_percent, text)
    out = _CMP_NUM_RE.sub(repl_num, out)
    out = _METRIC_NUM_RE.sub(repl_metric, out)
    out = _UNIT_NUM_RE.sub(repl_unit, out)
    return out


def normalize_text(text: str) -> str:
    """规则解析前的轻量文本规范化（不改动语义，只为提高鲁棒性）。"""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", str(text))
    out = out.translate(_TRAD_SIMP)
    for bad, good in sorted(TYPO_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if bad in out:
            out = out.replace(bad, good)
    out = _normalize_numbers(out)
    try:
        from .fuzzy import fuzzy_correct
        out = fuzzy_correct(out)
    except Exception:  # noqa: BLE001 - 模糊纠错失败不应阻断主流程
        pass
    return out


# ---------------------------------------------------------------------------
# 歧义槽位枚举标准化
# ---------------------------------------------------------------------------
CANONICAL_SLOT_LABELS: dict[str, str] = {
    "cheap": "便宜",
    "steady": "稳",
    "leader": "龙头",
    "period": "涨幅周期",
    "quantity": "数量",
}

_SLOT_ALIASES: dict[str, tuple[str, ...]] = {
    "cheap": ("cheap", "low_valuation", "value", "便宜", "低估值", "估值", "低价"),
    "steady": ("steady", "stable", "稳", "低波动", "低风险", "稳健"),
    "leader": ("leader", "龙头", "龙头股", "龙头定义"),
    "period": ("period", "周期", "涨幅", "涨幅周期", "涨幅区间", "比较基准", "comparison_basis"),
    "quantity": ("quantity", "count", "limit", "数量", "几只", "个数"),
}


def canonical_slot(slot: str, typ: str = "") -> str | None:
    """把中英文/近义歧义槽位名映射为 5 个标准枚举之一；未知返回 None。"""
    s = str(slot or "").strip().lower()
    t = str(typ or "").strip().lower()
    if not s and t == "comparison_basis":
        return "period"
    if not s and t == "quantity_ambiguity":
        return "quantity"
    for kind, aliases in _SLOT_ALIASES.items():
        for alias in aliases:
            if s == alias or alias in s:
                # 防止“稳”误吃含“稳”的“涨幅”之类（alias 短时用精确/词义判断）
                if len(alias) <= 1 and s != alias and alias not in ("涨幅",):
                    continue
                if kind == "steady" and "涨幅" in s:
                    continue
                return kind
    # 兜底按类型
    if t == "comparison_basis":
        return "period"
    if t == "quantity_ambiguity":
        return "quantity"
    if t == "definition_ambiguity":
        return "leader"
    if t == "term_ambiguity":
        return "cheap" if "便宜" in s or "估值" in s else None
    return None


__all__ = [
    "CANONICAL_SLOT_LABELS", "TYPO_MAP", "canonical_slot",
    "cn_to_number", "normalize_text",
]
