"""每日自动更新部件的逻辑测试（不触网、不启动真实更新）。"""
from datetime import date, datetime

import pytest

from agent import auto_update, data_store, update_state

CAL = [date(2026, 12, 10), date(2026, 12, 11), date(2026, 12, 14), date(2026, 12, 15)]


def test_expected_trade_date_before_close():
    # 2026-12-14 是交易日，15:05 前只能算到上一交易日
    assert auto_update.expected_last_closed_trade_date(
        datetime(2026, 12, 14, 10, 0), CAL
    ) == date(2026, 12, 11)


def test_expected_trade_date_after_close():
    assert auto_update.expected_last_closed_trade_date(
        datetime(2026, 12, 14, 16, 0), CAL
    ) == date(2026, 12, 14)


def test_expected_trade_date_weekend():
    assert auto_update.expected_last_closed_trade_date(
        datetime(2026, 12, 13, 12, 0), CAL
    ) == date(2026, 12, 11)


def test_expected_trade_date_fallback_without_calendar():
    assert auto_update.expected_last_closed_trade_date(
        datetime(2026, 12, 14, 10, 0), []
    ) == date(2026, 12, 11)
    assert auto_update.expected_last_closed_trade_date(
        datetime(2026, 12, 14, 16, 0), []
    ) == date(2026, 12, 14)


def test_check_freshness_stale():
    r = auto_update.check_freshness(
        now=datetime(2026, 12, 14, 16, 0),
        calendar=CAL,
        current_trade_date="2026-10-09",
    )
    assert r["stale"] is True
    assert r["expected_trade_date"] == "2026-12-14"
    assert r["lag_days"] == 66


def test_ensure_fresh_does_nothing_when_current():
    called = []
    r = auto_update.ensure_fresh_data(
        now=datetime(2026, 12, 14, 16, 0),
        calendar=CAL,
        current_trade_date="2026-12-14",
        spawn_fn=lambda force: called.append(force),
    )
    assert r["action"] == "none"
    assert called == []


def test_ensure_starts_once_per_day(tmp_path, monkeypatch):
    calls = []
    state_path = tmp_path / "update_state.json"

    def fake_spawn(force):
        calls.append(force)
        return 4242, tmp_path / "update.log"

    r = auto_update.ensure_fresh_data(
        now=datetime(2026, 12, 14, 16, 0),
        calendar=CAL,
        current_trade_date="2026-10-09",
        state_path=state_path,
        spawn_fn=fake_spawn,
    )
    assert r["action"] == "started"
    assert r["pid"] == 4242
    assert calls == [False]

    state = update_state.load_state(state_path)
    assert state["status"] == "running"
    assert state["last_attempt_date"] == "2026-12-14"

    # 子进程还活着 → 不重复启动
    monkeypatch.setattr(auto_update, "_is_pid_alive", lambda pid: True)
    r2 = auto_update.ensure_fresh_data(
        now=datetime(2026, 12, 14, 16, 5),
        calendar=CAL,
        current_trade_date="2026-10-09",
        state_path=state_path,
        spawn_fn=fake_spawn,
    )
    assert r2["action"] == "running"
    assert calls == [False]


def test_skipped_after_success_today(tmp_path):
    state_path = tmp_path / "update_state.json"
    update_state.record_success("2026-12-14", now=datetime(2026, 12, 14, 16, 0), path=state_path)
    calls = []
    r = auto_update.ensure_fresh_data(
        now=datetime(2026, 12, 14, 16, 5),
        calendar=CAL,
        current_trade_date="2026-10-09",
        state_path=state_path,
        spawn_fn=lambda force: calls.append(force),
    )
    assert r["action"] == "skipped_today"
    assert calls == []


def test_force_ignores_today_guard(tmp_path):
    state_path = tmp_path / "update_state.json"
    update_state.record_success("2026-12-14", now=datetime(2026, 12, 14, 16, 0), path=state_path)
    calls = []
    r = auto_update.ensure_fresh_data(
        now=datetime(2026, 12, 14, 16, 5),
        force=True,
        calendar=CAL,
        current_trade_date="2026-10-09",
        state_path=state_path,
        spawn_fn=lambda force: (calls.append(force), (111, tmp_path / "log"))[1],
    )
    assert r["action"] == "started"
    assert calls == [True]


def test_baseline_snapshot_integrity():
    baseline = data_store.SNAPSHOTS_DIR / "scan_2026-10-09.parquet"
    sha_file = data_store.SNAPSHOTS_DIR / "scan_2026-10-09.sha256"
    assert baseline.exists()
    assert sha_file.exists()
    assert data_store.sha256_file(baseline) == sha_file.read_text(encoding="utf-8").strip()

    pointer = data_store.load_pointer()
    assert pointer is not None
    assert data_store.verify_pointer(pointer)
