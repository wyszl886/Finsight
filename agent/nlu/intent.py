"""轻量规则意图识别：只负责拦截明显不是选股筛选的输入。

定位：语策是股票条件筛选/搜索引擎，不做原因解释、涨跌预测和投资建议。
返回的意图：
- greeting：问候/感谢/告别
- capability：询问助手能做什么/怎么用
- out_of_scope：要求解释原因、预测涨跌、投资建议、下单等
- screen：其余按选股查询处理（交给 parse/LLM）
"""
from __future__ import annotations

import re

INTENT_GREETING = "greeting"
INTENT_CAPABILITY = "capability"
INTENT_OUT_OF_SCOPE = "out_of_scope"
INTENT_SCREEN = "screen"

_GREETING_RE = re.compile(
    r"^(?:你好|您好|嗨|哈喽|哈罗|hello|hi|hey|在吗|在不在|谢谢|感谢|多谢|"
    r"再见|拜拜|早上好|上午好|中午好|下午好|晚上好|好的|好|嗯|哦|ok)"
    r"[\s!！。.?？,，~～]*$",
    re.I,
)

_CAPABILITY_CUES = [
    "你能做什么", "你能干什么", "你会什么", "有什么功能", "能帮我做什么",
    "怎么用", "如何使用", "使用说明", "你是谁", "介绍一下你", "你能帮我",
]

_OUT_OF_SCOPE_CUES = [
    "原因", "为什么", "解释", "理由", "依据", "怎么选出来的",
    "推荐买", "可以买吗", "能买吗", "该买吗", "能不能买", "会涨吗", "会跌吗",
    "会涨", "会跌", "涨不涨", "跌不跌", "目标价", "收益预测", "帮我预测",
    "预测明天", "预测一下", "能赚吗", "值得买吗",
    "自动下单", "帮我下单", "券商接口", "自动交易",
]

GUIDANCE_MESSAGES: dict[str, str] = {
    INTENT_GREETING: (
        "你好！我是「语策」股票条件筛选助手。直接说选股条件即可，例如："
        "“市盈率低于30，找5只”“市值50到500亿，ROE大于10，找5只”。"
    ),
    INTENT_CAPABILITY: (
        "我可以把中文选股条件解析成结构化策略并在候选池中筛选：支持估值/财务/价量指标、"
        "行业与板块、排序、风险红旗、主动澄清、多轮修订和偏好记忆；"
        "不提供涨跌预测、原因解释或投资建议。"
    ),
    INTENT_OUT_OF_SCOPE: (
        "本工具是股票条件搜索引擎，只负责把筛选条件解析成策略并展示命中结果，"
        "不提供原因解释、涨跌预测或投资建议。你可以直接说明想筛选的条件，"
        "例如“市盈率低于30，找5只”。"
    ),
    "empty_query": (
        "没有识别到明确的筛选条件。可以这样说：“市盈率低于30，找5只”"
        "“半导体，按60日涨幅排序，找5只”“毛利率大于30%，ROE大于10，找5只”；"
        "也可以直接输入行业名，例如“银行”“汽车”“食品饮料”，默认展示综合得分前 10 只。"
    ),
}


def detect_intent(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return INTENT_GREETING
    if _GREETING_RE.match(raw):
        return INTENT_GREETING
    lower = raw.lower()
    if any(cue in raw or cue in lower for cue in _CAPABILITY_CUES):
        return INTENT_CAPABILITY
    if any(cue in raw for cue in _OUT_OF_SCOPE_CUES):
        return INTENT_OUT_OF_SCOPE
    return INTENT_SCREEN


def guidance_message(kind: str, unsupported: list[str] | None = None) -> str:
    if kind == "empty_query":
        base = GUIDANCE_MESSAGES["empty_query"]
        if unsupported:
            return "当前不支持：" + "；".join(unsupported) + "。\n\n" + base
        return base
    return GUIDANCE_MESSAGES.get(kind, GUIDANCE_MESSAGES["empty_query"])


__all__ = [
    "GUIDANCE_MESSAGES", "INTENT_CAPABILITY", "INTENT_GREETING",
    "INTENT_OUT_OF_SCOPE", "INTENT_SCREEN", "detect_intent", "guidance_message",
]
