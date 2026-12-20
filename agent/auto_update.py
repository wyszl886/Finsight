"""Agent 启动时的数据新鲜度检查与每日自动更新。

典型用法（Streamlit/CLI 启动时调用一次）：
    from agent.auto_update import ensure_fresh_data
    status = ensure_fresh_data()
    # status["action"]: none / started / running / skipped_today / completed / failed

规则：
- 只比较“当前快照交易日”和“最近一个已收盘交易日”；
- 同一天最多自动尝试一次，避免反复启动；
- 更新在后台子进程执行，不阻塞当前对话；成功后由更新脚本原子切换快照；
- 失败保留旧快照，第二天再试（或 force=True 立即重试）。
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import pandas as pd

from . import data_store, update_state

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "data" / "logs"
UPDATE_SCRIPT = ROOT / "scripts" / "update_data.py"
MARKET_CLOSE = dtime(15, 5)


def _normalize_calendar(calendar) -> list:
    if calendar is None:
        return []
    if isinstance(calendar, pd.DataFrame):
        col = "trade_date" if "trade_date" in calendar.columns else calendar.columns[0]
        values = calendar[col]
    else:
        values = calendar
    out = []
    for value in values:
        try:
            out.append(pd.Timestamp(value).date())
        except (TypeError, ValueError):
            continue
    return sorted(set(out))


def expected_last_closed_trade_date(now: datetime | None = None, calendar=None):
    """最近一个已经收盘的交易日。

    - 交易日 15:05 前 → 上一交易日；
    - 交易日 15:05 后 → 当天；
    - 周末/节假日 → 之前最近交易日；
    - 没有日历数据时，按工作日做保守兜底。
    """
    now = now or datetime.now()
    today = now.date()
    dates = _normalize_calendar(calendar if calendar is not None else data_store.load_calendar())

    if dates:
        eligible = [d for d in dates if d <= today]
        if not eligible:
            return today
        if eligible[-1] == today and now.time() < MARKET_CLOSE:
            return eligible[-2] if len(eligible) >= 2 else today
        return eligible[-1]

    # 无日历兜底
    day = today
    if day.weekday() >= 5:
        return day - timedelta(days=day.weekday() - 4)
    if now.time() < MARKET_CLOSE:
        day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    return day


def check_freshness(
    now: datetime | None = None,
    calendar=None,
    current_trade_date: str | None = None,
) -> dict:
    """当前快照是否落后于最近已收盘交易日。"""
    now = now or datetime.now()
    current = current_trade_date if current_trade_date is not None else data_store.current_trade_date()
    expected = expected_last_closed_trade_date(now=now, calendar=calendar)

    if not current:
        return {
            "current_trade_date": None,
            "expected_trade_date": expected.isoformat(),
            "stale": True,
            "lag_days": None,
            "message": "没有可用的数据快照",
        }

    try:
        current_date = pd.Timestamp(current).date()
    except (TypeError, ValueError):
        return {
            "current_trade_date": str(current),
            "expected_trade_date": expected.isoformat(),
            "stale": True,
            "lag_days": None,
            "message": f"快照交易日无法解析: {current}",
        }

    lag = (expected - current_date).days
    stale = current_date < expected
    if stale:
        message = f"数据截至 {current}，最近已收盘交易日是 {expected.isoformat()}，落后 {lag} 天"
    else:
        message = f"数据已是最新（截至 {current}）"
    return {
        "current_trade_date": current_date.isoformat(),
        "expected_trade_date": expected.isoformat(),
        "stale": stale,
        "lag_days": lag,
        "message": message,
    }


def _is_pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    try:
        if os.name == "nt":
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=5,
            ).stdout
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except Exception:  # noqa: BLE001
        return False


def _creation_flags() -> int:
    if os.name != "nt":
        return 0
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


def _build_command(force: bool = False) -> list[str]:
    cmd = [sys.executable, str(UPDATE_SCRIPT), "--auto"]
    if force:
        cmd.append("--force-full")
    return cmd


def _new_log_path() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR / f"update_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"


def _spawn_update(force: bool = False) -> tuple[int, Path]:
    """后台启动更新脚本，返回 (pid, 日志路径)。"""
    log_path = _new_log_path()
    with open(log_path, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            _build_command(force),
            cwd=str(ROOT),
            stdout=fh,
            stderr=subprocess.STDOUT,
            creationflags=_creation_flags(),
        )
    return proc.pid, log_path


def _run_update_sync(force: bool = False) -> subprocess.CompletedProcess:
    log_path = _new_log_path()
    with open(log_path, "w", encoding="utf-8") as fh:
        return subprocess.run(
            _build_command(force),
            cwd=str(ROOT),
            stdout=fh,
            stderr=subprocess.STDOUT,
        )


def ensure_fresh_data(
    now: datetime | None = None,
    force: bool = False,
    sync: bool = False,
    state_path: str | Path | None = None,
    calendar=None,
    current_trade_date: str | None = None,
    spawn_fn=None,
) -> dict:
    """Agent 启动时调用：必要时每天最多启动一次数据更新。

    Args:
        now: 便于测试注入时间。
        force: 忽略“今天已尝试过”和“已最新”判断。
        sync: 同步等待更新完成（CLI/测试用）；默认后台执行。
        state_path: 状态文件路径（测试用）。
        calendar: 交易日历（测试用）。
        current_trade_date: 当前快照日期（测试用）。
        spawn_fn: 替换后台启动函数（测试用）。
    """
    now = now or datetime.now()

    if current_trade_date is None and data_store.load_pointer() is None:
        if data_store.LATEST_PATH.exists():
            try:
                data_store.init_baseline()
            except Exception:  # noqa: BLE001
                pass

    fresh = check_freshness(now=now, calendar=calendar, current_trade_date=current_trade_date)
    if not fresh["stale"] and not force:
        return {"action": "none", **fresh, "pid": None, "log": None}

    state = update_state.load_state(state_path)
    if state.get("status") == "running" and _is_pid_alive(state.get("pid")):
        return {
            "action": "running", **fresh,
            "pid": state.get("pid"), "log": state.get("log"),
        }

    today = now.date().isoformat()
    if (
        not force
        and state.get("last_attempt_date") == today
        and state.get("status") in {"success", "failed"}
    ):
        return {
            "action": "skipped_today", **fresh,
            "pid": None, "log": state.get("log"),
        }

    if sync:
        if spawn_fn is not None:
            spawn_fn(force=force)
        else:
            proc = _run_update_sync(force=force)
        state = update_state.load_state(state_path)
        action = "completed" if state.get("status") == "success" else "failed"
        return {
            "action": action, **fresh,
            "pid": None,
            "log": state.get("log"),
            "error": state.get("error"),
        }

    try:
        if spawn_fn is not None:
            result = spawn_fn(force=force)
            if isinstance(result, dict):
                pid, log_path = result.get("pid"), result.get("log", "")
            else:
                pid, log_path = result
        else:
            pid, log_path = _spawn_update(force=force)
    except Exception as exc:  # noqa: BLE001
        update_state.record_failure(exc, now=now, path=state_path)
        return {"action": "failed", **fresh, "pid": None, "log": None, "error": str(exc)}

    update_state.record_started(
        pid, log_path, now=now, path=state_path,
        current_trade_date=fresh.get("current_trade_date"),
        expected_trade_date=fresh.get("expected_trade_date"),
    )
    return {
        "action": "started", **fresh,
        "pid": pid, "log": str(log_path),
    }


def get_status(
    now: datetime | None = None,
    state_path: str | Path | None = None,
    calendar=None,
    current_trade_date: str | None = None,
) -> dict:
    """给 UI 用的完整状态：新鲜度 + 更新进度。"""
    fresh = check_freshness(now=now, calendar=calendar, current_trade_date=current_trade_date)
    state = update_state.load_state(state_path)
    running = state.get("status") == "running" and _is_pid_alive(state.get("pid"))
    if running:
        message = "数据更新中，当前先使用旧快照"
    elif state.get("status") == "failed" and state.get("last_attempt_date"):
        message = f"上次更新失败（{state.get('last_attempt_date')}）：{state.get('error', '')}"
    else:
        message = fresh["message"]
    return {
        **fresh,
        "running": running,
        "message": message,
        "state": state,
    }


__all__ = [
    "MARKET_CLOSE", "check_freshness", "ensure_fresh_data",
    "expected_last_closed_trade_date", "get_status",
]
