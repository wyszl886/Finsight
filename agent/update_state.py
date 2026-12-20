"""自动更新状态文件（data/update_state.json）的读写。"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "data" / "update_state.json"


def _now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now()).isoformat(timespec="seconds")


def _today(now: datetime | None = None) -> str:
    return (now or datetime.now()).date().isoformat()


def load_state(path: str | Path | None = None) -> dict:
    p = Path(path) if path else STATE_PATH
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state: dict, path: str | Path | None = None) -> None:
    p = Path(path) if path else STATE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def record_started(
    pid: int | None,
    log_path: str | Path = "",
    now: datetime | None = None,
    path: str | Path | None = None,
    **extra,
) -> dict:
    state = load_state(path)
    state.update({
        "status": "running",
        "pid": pid,
        "last_attempt_date": _today(now),
        "started_at": _now_iso(now),
        "finished_at": None,
        "log": str(log_path) if log_path else state.get("log", ""),
        "error": None,
    })
    state.update(extra)
    save_state(state, path)
    return state


def record_success(
    snapshot_trade_date: str,
    now: datetime | None = None,
    path: str | Path | None = None,
    note: str = "",
    **extra,
) -> dict:
    state = load_state(path)
    state.update({
        "status": "success",
        "pid": None,
        "last_attempt_date": _today(now),
        "last_success_date": _today(now),
        "finished_at": _now_iso(now),
        "snapshot_trade_date": str(snapshot_trade_date),
        "error": None,
        "note": note,
    })
    state.update(extra)
    save_state(state, path)
    return state


def record_failure(
    error: str,
    now: datetime | None = None,
    path: str | Path | None = None,
    **extra,
) -> dict:
    state = load_state(path)
    state.update({
        "status": "failed",
        "pid": None,
        "last_attempt_date": _today(now),
        "finished_at": _now_iso(now),
        "error": str(error)[:1000],
    })
    state.update(extra)
    save_state(state, path)
    return state


__all__ = [
    "STATE_PATH", "load_state", "record_failure", "record_started",
    "record_success", "save_state",
]
