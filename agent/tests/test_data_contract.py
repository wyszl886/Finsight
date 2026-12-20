"""数据契约：把 scan_latest.parquet 的语义固定住，防止字段含义漂移。

这些断言在数据更新后失败，是提醒我们重新核对口径，而不是 bug。
"""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
# 精确值测试只针对 2026-10-09 基线快照；更新数据后基线保持不变
DATA = ROOT / "data" / "snapshots" / "scan_2026-10-09.parquet"


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_parquet(DATA)


def test_shape_and_index(df):
    assert df.shape == (3931, 53)
    assert df.index.name == "code"
    assert not df.index.duplicated().any()
    assert all(len(str(c)) == 6 and str(c).isdigit() for c in df.index)


def test_risk_high_is_a_count_not_a_boolean(df):
    counts = df["risk_high"].value_counts().sort_index().to_dict()
    assert counts == {0: 2342, 1: 1547, 2: 40, 3: 2}
    assert int((df["risk_high"] >= 1).sum()) == 1589
    assert df["risk_high"].max() <= 5


def test_forbidden_fields_absent(df):
    # 数据快照没有这两个字段，Demo/PPT 不得承诺
    assert "div_yield" not in df.columns
    assert "ret_20_pct" not in df.columns


def test_negative_pe_is_material(df):
    assert int((df["pe"] < 0).sum()) == 1096


def test_industry_is_dongcai_128(df):
    assert df["industry"].nunique() == 128
    assert "半导体" in set(df["industry"])


def test_risk_coverage_is_known(df):
    assert df["pledge_ratio"].isna().mean() == pytest.approx(0.557, abs=0.002)
    assert df["goodwill_ratio"].isna().mean() == pytest.approx(0.449, abs=0.002)
    assert df["net_sell_wan"].isna().mean() == pytest.approx(0.914, abs=0.002)


def test_universe_is_already_cleaned(df):
    assert int((df["price"] <= 0).sum()) == 0
    assert int(df["name"].astype(str).str.contains("ST", case=False, na=False).sum()) == 0
    assert df["listed_days"].min() >= 250


def test_current_snapshot_invariants():
    """当前指针指向的快照必须满足以下不变量（不绑定具体日期数字）。"""
    from agent.data_store import load_current_snapshot

    df, meta = load_current_snapshot()
    assert len(df) > 0
    required = {
        "name", "industry", "price", "pe", "pb", "roe", "total_mv_yi",
        "ret_5_pct", "ret_60_pct", "vol_20_pct", "score",
        "risk_high", "risk_medium", "risk_flags",
        "sc_momentum", "sc_value", "sc_quality", "sc_growth", "sc_risk", "sc_technical",
    }
    assert required.issubset(df.columns)
    assert df.index.is_unique
    assert all(len(str(c)) == 6 and str(c).isdigit() for c in df.index)
    assert (pd.to_numeric(df["price"], errors="coerce") > 0).all()
    assert pd.to_numeric(df["risk_high"], errors="coerce").between(0, 5).all()
    assert meta.get("trade_date")
