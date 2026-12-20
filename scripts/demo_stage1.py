"""阶段 1 演示：5 条手写策略的真实执行结果。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from agent.schema import Strategy
from agent.tools.explain import explain_candidates
from agent.tools.screen import load_scan, screen

CASES = [
    ("C1 低PE + 排除高危风险", {
        "conditions": [{"field": "pe", "op": "lte", "value": 30}],
        "risk": {"exclude_high": True},
        "limit": 5,
    }),
    ("C2 市值50-500亿 + ROE>=10", {
        "conditions": [
            {"field": "total_mv_yi", "op": "between", "value": [50, 500]},
            {"field": "roe", "op": "gte", "value": 10},
        ],
        "limit": 5,
    }),
    ("C3 半导体 + 按60日涨幅排序", {
        "universe": {"industries": ["半导体"]},
        "conditions": [{"field": "pe", "op": "gt", "value": 0}],
        "ranking": {"by": "ret_60_pct", "order": "desc"},
        "limit": 5,
    }),
    ("C4 股价<=10 + 市值50-500亿", {
        "conditions": [{"field": "total_mv_yi", "op": "between", "value": [50, 500]}],
        "constraints": {"max_price": 10},
        "limit": 5,
    }),
    ("C5 仅排除高危风险", {
        "risk": {"exclude_high": True},
        "limit": 5,
    }),
]


def main() -> None:
    df = load_scan()
    print(f"数据快照: {df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"risk_high>=1: {int((df['risk_high'] >= 1).sum())} 只\n")

    for title, spec in CASES:
        r = screen(Strategy.model_validate(spec))
        print("=" * 78)
        print(f"{title} | 候选池 {r.n_universe} → 条件后 {r.n_after_conditions} → 返回 {r.n_returned}")
        for s in r.condition_stats:
            print(f"  条件 {s['text']:<36} {s['before']:>5} → {s['after']:>5}  (-{s['removed']})")
        if r.n_returned:
            cols = [c for c in ["name", "industry", "price", "pe", "roe",
                                "ret_60_pct", "risk_high", "score"] if c in r.table.columns]
            print(r.table[cols].to_string())
        for n in r.notes:
            print("  ·", n)
        print()

    r = screen(Strategy.model_validate(CASES[1][1]))
    print("=" * 78)
    print("解释样例（C2 第一名）:")
    detail = explain_candidates(r, top=1)[0]
    print(f"  {detail['code']} {detail['name']} / {detail['industry']}")
    for c in detail["conditions"]:
        print(f"  - {c['text']}: 实际 {c['actual']} {'✓' if c['passed'] else '✗'}")
    print(f"  风险: {detail['risk']['statement']}")
    print(f"  因子: {detail['factors']}")


if __name__ == "__main__":
    main()
