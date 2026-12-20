"""数据快照管理。

Agent 只读 `data/current.json` 指向的快照；更新时先归档新快照、
校验通过后再原子切换指针，失败则保留旧快照。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
CURRENT_PATH = DATA_DIR / "current.json"
LATEST_PATH = DATA_DIR / "scan_latest.parquet"
LATEST_META_PATH = DATA_DIR / "scan_latest_meta.json"
CALENDAR_PATH = DATA_DIR / "trade_calendar.parquet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def activate_pointer(pointer: dict) -> None:
    """原子写 current.json，避免读到半截文件。"""
    tmp = CURRENT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(pointer, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, CURRENT_PATH)


def archive_snapshot(
    table_path: str | Path,
    meta_path: str | Path | None = None,
    trade_date: str | None = None,
    activate: bool = True,
) -> dict:
    """把扫描结果归档为带日期的快照，并可选地切换为当前快照。"""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = _read_json(Path(meta_path)) if meta_path else {}
    trade_date = str(trade_date or meta.get("trade_date") or "").strip()
    if not trade_date:
        raise ValueError("归档快照缺少 trade_date")

    dest = SNAPSHOTS_DIR / f"scan_{trade_date}.parquet"
    shutil.copy2(table_path, dest)

    meta_dest = SNAPSHOTS_DIR / f"scan_{trade_date}.meta.json"
    meta_dest.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    digest = sha256_file(dest)
    (SNAPSHOTS_DIR / f"scan_{trade_date}.sha256").write_text(digest + "\n", encoding="utf-8")

    pointer = {
        "snapshot": str(dest.relative_to(DATA_DIR)).replace("\\", "/"),
        "meta": str(meta_dest.relative_to(DATA_DIR)).replace("\\", "/"),
        "trade_date": trade_date,
        "sha256": digest,
        "activated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if activate:
        activate_pointer(pointer)
    return pointer


def load_pointer() -> dict | None:
    pointer = _read_json(CURRENT_PATH)
    return pointer or None


def init_baseline(force: bool = False) -> dict:
    """首次运行：把 scan_latest 归档为带日期的基线快照并建立指针。"""
    if CURRENT_PATH.exists() and not force:
        return load_pointer() or {}
    if not LATEST_PATH.exists():
        raise FileNotFoundError(f"找不到初始扫描结果: {LATEST_PATH}")
    meta = _read_json(LATEST_META_PATH)
    return archive_snapshot(LATEST_PATH, LATEST_META_PATH, meta.get("trade_date"), activate=True)


def load_current_snapshot() -> tuple[pd.DataFrame, dict]:
    """读取当前快照；指针缺失时回退到 scan_latest。"""
    pointer = load_pointer()
    if pointer:
        path = DATA_DIR / pointer["snapshot"]
        meta_path = DATA_DIR / pointer.get("meta", "")
        if path.exists():
            df = pd.read_parquet(path)
            df.index = df.index.astype(str)
            meta = _read_json(meta_path)
            meta.setdefault("trade_date", pointer.get("trade_date"))
            return df, meta

    df = pd.read_parquet(LATEST_PATH)
    df.index = df.index.astype(str)
    return df, _read_json(LATEST_META_PATH)


def current_trade_date() -> str | None:
    pointer = load_pointer()
    if pointer and pointer.get("trade_date"):
        return str(pointer["trade_date"])
    meta = _read_json(LATEST_META_PATH)
    return str(meta["trade_date"]) if meta.get("trade_date") else None


def verify_pointer(pointer: dict | None = None) -> bool:
    pointer = pointer or load_pointer()
    if not pointer:
        return False
    path = DATA_DIR / pointer.get("snapshot", "")
    if not path.exists():
        return False
    return sha256_file(path) == pointer.get("sha256")


def load_calendar() -> list:
    """读取交易日历；缺失时返回空列表（由调用方走工作日兜底）。"""
    if not CALENDAR_PATH.exists():
        return []
    try:
        df = pd.read_parquet(CALENDAR_PATH)
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        return list(pd.to_datetime(df[col]).dt.date)
    except Exception:  # noqa: BLE001
        return []


__all__ = [
    "CALENDAR_PATH", "CURRENT_PATH", "DATA_DIR", "LATEST_PATH", "SNAPSHOTS_DIR",
    "activate_pointer", "archive_snapshot", "current_trade_date", "init_baseline",
    "load_calendar", "load_current_snapshot", "load_pointer", "sha256_file",
    "verify_pointer",
]
