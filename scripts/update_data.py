"""数据更新脚本：astock-quant update → scan → 校验 → 归档快照 → 切换指针。

可以手动运行，也可由 agent.auto_update 在后台调用。

用法：
    python scripts/update_data.py            # 自动判断是否全量
    python scripts/update_data.py --force-full
    python scripts/update_data.py --check    # 只看状态，不更新
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from agent import data_store, update_state  # noqa: E402
from agent.auto_update import check_freshness  # noqa: E402

REQUIRED_COLUMNS = {
    "name", "industry", "price", "pe", "pb", "roe", "total_mv_yi",
    "ret_5_pct", "ret_60_pct", "vol_20_pct", "score",
    "risk_high", "risk_medium", "risk_flags",
    "sc_momentum", "sc_value", "sc_quality", "sc_growth", "sc_risk", "sc_technical",
}


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def default_astock_dir() -> Path:
    """定位 astock-quant：环境变量优先，其次项目内/同级目录，最后默认 ~/astock-quant。"""
    env = os.getenv("ASTOCK_QUANT_DIR")
    if env:
        return Path(env)
    candidates = [
        ROOT / "astock-quant",
        ROOT / "astock-quant" / "astock-quant",
        ROOT.parent / "astock-quant",
        ROOT.parent / "astock-quant" / "astock-quant",
        ROOT.parents[1] / "astock-quant",
        ROOT.parents[1] / "astock-quant" / "astock-quant",
        ROOT.parents[1] / "astock_quant",
        ROOT.parents[1] / "astock_quant" / "astock-quant",
        Path.home() / "astock-quant",
        Path.home() / "astock-quant" / "astock-quant",
    ]
    for cand in candidates:
        if (cand / "main.py").exists():
            return cand
    return Path.home() / "astock-quant"


def default_python(astock_dir: Path) -> Path:
    env = os.getenv("ASTOCK_PYTHON")
    if env:
        return Path(env)
    cand = astock_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return cand if cand.exists() else Path(sys.executable)


def run_cmd(cmd: list, cwd: Path) -> None:
    log("$ " + " ".join(str(x) for x in cmd))
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), env=env, check=True)


def validate_scan(table_path: Path, meta_path: Path, current_date: str | None):
    if not table_path.exists():
        raise FileNotFoundError(f"缺少扫描结果: {table_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少扫描元数据: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trade_date = str(meta.get("trade_date") or "").strip()
    if not trade_date:
        raise ValueError("scan_latest_meta.json 缺少 trade_date")

    df = pd.read_parquet(table_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"扫描结果缺少字段: {sorted(missing)}")
    if df.empty:
        raise ValueError("扫描结果为空")
    if df.index.duplicated().any():
        raise ValueError("扫描结果存在重复股票代码")
    if not all(len(str(c)) == 6 and str(c).isdigit() for c in df.index):
        raise ValueError("股票代码不是 6 位数字")
    if (pd.to_numeric(df["price"], errors="coerce") <= 0).any():
        raise ValueError("存在价格 <= 0 的记录")
    risk_high = pd.to_numeric(df["risk_high"], errors="coerce")
    if risk_high.isna().any() or not risk_high.between(0, 5).all():
        raise ValueError("risk_high 超出 0-5 范围")

    if current_date:
        cur = pd.Timestamp(current_date).date()
        new = pd.Timestamp(trade_date).date()
        if new < cur:
            raise ValueError(f"新快照交易日 {trade_date} 早于当前快照 {current_date}")

    return trade_date, meta, df


def main() -> None:
    parser = argparse.ArgumentParser(description="更新语策数据快照")
    parser.add_argument("--auto", action="store_true", help="自动更新模式（兼容参数）")
    parser.add_argument("--force-full", action="store_true", help="强制 astock-quant 全量刷新")
    parser.add_argument("--skip-history", action="store_true", help="跳过个股历史（调试用）")
    parser.add_argument("--skip-update", action="store_true", help="只重新 scan，不更新上游数据")
    parser.add_argument("--no-scan", action="store_true", help="不执行 scan")
    parser.add_argument("--astock-dir", type=str, default=None)
    parser.add_argument("--python", type=str, default=None)
    parser.add_argument("--check", action="store_true", help="只查看新鲜度与更新状态")
    args = parser.parse_args()

    if args.check:
        print(json.dumps({
            "freshness": check_freshness(),
            "state": update_state.load_state(),
            "pointer": data_store.load_pointer(),
        }, ensure_ascii=False, indent=2))
        return

    astock_dir = Path(args.astock_dir) if args.astock_dir else default_astock_dir()
    py = Path(args.python) if args.python else default_python(astock_dir)

    if not (astock_dir / "main.py").exists():
        log(f"找不到 astock-quant: {astock_dir}")
        update_state.record_failure(f"astock-quant not found: {astock_dir}")
        sys.exit(1)

    state = update_state.load_state()
    update_state.record_started(
        os.getpid(), state.get("log", ""),
        current_trade_date=data_store.current_trade_date(),
    )

    try:
        log(f"数据更新开始；astock-quant={astock_dir}")
        if not args.skip_update:
            cmd = [py, "main.py", "update"]
            if args.force_full:
                cmd.append("--full")
            if args.skip_history:
                cmd.append("--skip-history")
            run_cmd(cmd, astock_dir)

        if not args.no_scan:
            run_cmd([py, "main.py", "scan"], astock_dir)

        table_path = astock_dir / "data" / "output" / "scan_latest.parquet"
        meta_path = astock_dir / "data" / "output" / "scan_latest_meta.json"
        current_date = data_store.current_trade_date()
        trade_date, _, df = validate_scan(table_path, meta_path, current_date)

        if current_date and trade_date == current_date:
            update_state.record_success(
                trade_date,
                note=f"数据源未产生更新的交易日（仍为 {trade_date}）",
            )
            log(f"无更新交易日：仍为 {trade_date}，保留当前快照")
            return

        pointer = data_store.archive_snapshot(table_path, meta_path, trade_date, activate=True)
        update_state.record_success(
            trade_date,
            note=f"rows={len(df)} cols={df.shape[1]} sha256={pointer['sha256'][:12]}",
        )
        log(f"更新完成：快照 {trade_date}，{len(df)} 行 × {df.shape[1]} 列")
    except Exception as exc:  # noqa: BLE001
        log(f"更新失败：{exc!r}")
        traceback.print_exc()
        update_state.record_failure(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
