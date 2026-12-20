"""阶段 0 自检：环境、数据快照、关键字段。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

DATA = ROOT / "data" / "scan_latest.parquet"

def main() -> None:
    print(f"python: {sys.version.split()[0]}")
    import pydantic, openai, dotenv, streamlit, pytest
    print(f"pydantic={pydantic.__version__} openai={openai.__version__} "
          f"streamlit={streamlit.__version__} pytest={pytest.__version__}")

    df = pd.read_parquet(DATA)
    print(f"scan_latest: {df.shape[0]} rows x {df.shape[1]} cols, index={df.index.name}")
    print(f"数据日期: {df['rank'].notna().sum()} ranked, sample codes: {list(df.index[:3])}")

    key_fields = ["price", "total_mv_yi", "pe", "pb", "roe", "ret_5_pct",
                  "ret_60_pct", "vol_20_pct", "risk_high", "risk_flags"]
    missing = [c for c in key_fields if c not in df.columns]
    print(f"关键字段缺失: {missing or '无'}")
    print(f"股息率字段: {'有' if 'div_yield' in df.columns else '无（Demo 不得承诺分红条件）'}")
    print(f"ret_20_pct: {'有' if 'ret_20_pct' in df.columns else '无（统一用 ret_5_pct / ret_60_pct）'}")

    pe = pd.to_numeric(df["pe"], errors="coerce")
    print(f"PE<0: {(pe < 0).sum()} 只 ({(pe < 0).mean():.1%})")
    print(f"risk_high=1: {int(df['risk_high'].sum())} 只 ({df['risk_high'].mean():.1%})")
    for col in ["pledge_ratio", "goodwill_ratio", "net_sell_wan"]:
        if col in df.columns:
            miss = df[col].isna().mean()
            print(f"{col} 缺失率: {miss:.1%}")

    assert df.shape[0] == 3931 and df.shape[1] == 53
    assert "ret_20_pct" not in df.columns
    print("CHECK_OK")

if __name__ == "__main__":
    main()
