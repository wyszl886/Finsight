"""阶段 5：本地 SQLite 记忆。

两张表：
- turns：持久化每轮对话与策略快照，便于新会话回看；
- preferences：从历史策略中沉淀的个人偏好（预算、风险偏好、常排除行业、已持仓）。

偏好只在用户明确触发召回（“还是老样子 / 按之前偏好”）时合并进策略，
并在结果里逐条标明来源，避免静默覆盖用户当前输入。
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from ..schema import Strategy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = Path(
    os.environ.get("FINSIGHT_MEMORY_DB") or (ROOT / "data" / "memory.sqlite")
)

RECALL_CUES = [
    "还是老样子", "老样子", "按之前偏好", "按之前的偏好", "按之前条件",
    "按之前的条件", "用之前偏好", "用之前的偏好", "沿用之前", "老偏好",
    "老规矩", "照旧", "按我的偏好", "按我的习惯", "和之前一样", "跟之前一样",
]

PREF_LABELS = {
    "budget": "预算",
    "risk_exclude_high": "排除高危风险",
    "excluded_industries": "常排除行业",
    "holdings_exclude": "排除持仓",
}


def is_recall_request(text: str) -> bool:
    t = str(text or "")
    return any(cue in t for cue in RECALL_CUES)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _source_desc(source_text: str | None, updated_at: str | None = None) -> str:
    text = (source_text or "").strip().replace("\n", " ")
    if len(text) > 28:
        text = text[:28] + "…"
    date = (updated_at or "")[:10]
    if text and date:
        return f"{date}“{text}”"
    if text:
        return f"“{text}”"
    if date:
        return date
    return "历史记录"


def _clone(strategy: Strategy) -> Strategy:
    return strategy.model_copy(deep=True)


class MemoryStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ------------------------------------------------------------------
    # 底层连接与建表
    # ------------------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """每次操作独立连接，用完提交并关闭（避免 Windows 下文件被占用）。"""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    user_text TEXT NOT NULL,
                    action TEXT NOT NULL DEFAULT 'new',
                    strategy_json TEXT NOT NULL,
                    changes_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_session
                    ON turns(session_id, turn);
                CREATE TABLE IF NOT EXISTS preferences (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    source_text TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # 旧版本数据库迁移：turns 里有记录但 sessions 没有对应行时补齐
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions(session_id, title, created_at, updated_at)
                SELECT t.session_id,
                       substr(replace(t.user_text, char(10), ' '), 1, 30),
                       t.created_at,
                       COALESCE(
                           (SELECT MAX(t2.created_at) FROM turns t2
                            WHERE t2.session_id = t.session_id),
                           t.created_at
                       )
                FROM turns t
                INNER JOIN (
                    SELECT session_id, MIN(id) AS first_id
                    FROM turns GROUP BY session_id
                ) g ON t.id = g.first_id
                """
            )

    # ------------------------------------------------------------------
    # 轮次持久化
    # ------------------------------------------------------------------
    def save_turn(
        self,
        session_id: str,
        turn: int,
        user_text: str,
        strategy: Strategy,
        action: str = "new",
        changes: list[str] | None = None,
    ) -> None:
        now = _now()
        title_text = str(user_text or "").strip().replace("\n", " ")[:30] or "未命名对话"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT title FROM sessions WHERE session_id = ?", (str(session_id),)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions(session_id, title, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    (str(session_id), title_text, now, now),
                )
            else:
                title = row["title"] or title_text
                conn.execute(
                    "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (title, now, str(session_id)),
                )
            conn.execute(
                "INSERT INTO turns(session_id, turn, user_text, action, strategy_json, "
                "changes_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    str(session_id), int(turn), str(user_text), str(action),
                    json.dumps(strategy.model_dump(), ensure_ascii=False),
                    json.dumps(list(changes or []), ensure_ascii=False),
                    now,
                ),
            )

    def recent_turns(self, limit: int = 20, session_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM turns"
        params: list[Any] = []
        if session_id is not None:
            sql += " WHERE session_id = ?"
            params.append(str(session_id))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append({
                "id": row["id"],
                "session_id": row["session_id"],
                "turn": row["turn"],
                "user_text": row["user_text"],
                "action": row["action"],
                "strategy": json.loads(row["strategy_json"]),
                "changes": json.loads(row["changes_json"] or "[]"),
                "created_at": row["created_at"],
            })
        return out

    def count_turns(self, session_id: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM turns"
        params: list[Any] = []
        if session_id is not None:
            sql += " WHERE session_id = ?"
            params.append(str(session_id))
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return int(row["n"]) if row else 0

    # ------------------------------------------------------------------
    # 会话（历史对话）管理
    # ------------------------------------------------------------------
    def load_session(self, session_id: str) -> list[dict[str, Any]]:
        """按时间顺序读取某个会话的全部轮次（历史对话恢复用）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY id ASC",
                (str(session_id),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            out.append({
                "id": row["id"],
                "session_id": row["session_id"],
                "turn": row["turn"],
                "user_text": row["user_text"],
                "action": row["action"],
                "strategy": json.loads(row["strategy_json"]),
                "changes": json.loads(row["changes_json"] or "[]"),
                "created_at": row["created_at"],
            })
        return out

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """列出历史会话（按最近更新排序），供界面侧栏“历史对话”展示。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.title, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM turns t WHERE t.session_id = s.session_id) AS n_turns,
                       (SELECT t.user_text FROM turns t WHERE t.session_id = s.session_id
                        ORDER BY t.id DESC LIMIT 1) AS last_text
                FROM sessions s
                WHERE EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.session_id)
                ORDER BY s.updated_at DESC, s.rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "title": row["title"] or "未命名对话",
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "n_turns": int(row["n_turns"]),
                "last_text": row["last_text"] or "",
            }
            for row in rows
        ]

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM turns WHERE session_id = ?", (str(session_id),))
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (str(session_id),))

    # ------------------------------------------------------------------
    # 偏好读写
    # ------------------------------------------------------------------
    def set_preference(self, key: str, value: Any, source_text: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO preferences(key, value_json, source_text, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, "
                "source_text=excluded.source_text, updated_at=excluded.updated_at",
                (key, json.dumps(value, ensure_ascii=False), source_text, _now()),
            )

    def load_preferences(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM preferences ORDER BY key").fetchall()
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                value = json.loads(row["value_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            out[row["key"]] = {
                "value": value,
                "source_text": row["source_text"] or "",
                "updated_at": row["updated_at"] or "",
            }
        return out

    def clear_preferences(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM preferences")

    def clear_turns(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM turns")
            conn.execute("DELETE FROM sessions")

    def clear_all(self) -> None:
        self.clear_preferences()
        self.clear_turns()

    # ------------------------------------------------------------------
    # 从策略中学习偏好
    # ------------------------------------------------------------------
    def learn_from_strategy(
        self,
        strategy: Strategy,
        text: str = "",
        action: str | None = None,
    ) -> None:
        """把当前策略里明确的个人约束沉淀为偏好（只增不减，避免被默认值冲掉）。"""
        source = (text or strategy.text or "").strip()

        if strategy.constraints.budget is not None:
            self.set_preference("budget", float(strategy.constraints.budget), source)

        if strategy.risk.exclude_high:
            self.set_preference("risk_exclude_high", True, source)

        if strategy.universe.exclude_industries:
            current = self.load_preferences().get("excluded_industries")
            counts: dict[str, int] = {}
            if current and isinstance(current.get("value"), dict):
                counts = {str(k): int(v) for k, v in current["value"].items()}
            changed = False
            for ind in strategy.universe.exclude_industries:
                if ind not in counts:
                    counts[ind] = 0
                counts[ind] += 1
                changed = True
            if changed:
                self.set_preference("excluded_industries", counts, source)

        if strategy.constraints.holdings_exclude:
            current = self.load_preferences().get("holdings_exclude")
            holdings: list[str] = []
            if current and isinstance(current.get("value"), list):
                holdings = [str(x) for x in current["value"]]
            added = [str(x) for x in strategy.constraints.holdings_exclude
                     if str(x) not in holdings]
            if added:
                self.set_preference("holdings_exclude", holdings + added, source)

    # ------------------------------------------------------------------
    # 偏好召回与合并
    # ------------------------------------------------------------------
    def apply_preferences(
        self,
        strategy: Strategy,
        preferences: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[Strategy, list[str], list[str]]:
        """把已保存偏好并入当前策略；返回 (新策略, 变更说明, 使用到的偏好键)。"""
        prefs = preferences if preferences is not None else self.load_preferences()
        merged = _clone(strategy)
        changes: list[str] = []
        used: list[str] = []

        budget = prefs.get("budget")
        if budget is not None and merged.constraints.budget is None:
            value = float(budget["value"])
            merged.constraints.budget = value
            src = _source_desc(budget.get("source_text"), budget.get("updated_at"))
            changes.append(f"记忆偏好：预算 {value:g} 元（来源：{src}）")
            used.append("budget")

        risk = prefs.get("risk_exclude_high")
        if risk is not None and bool(risk["value"]) and not merged.risk.exclude_high:
            merged.risk.exclude_high = True
            src = _source_desc(risk.get("source_text"), risk.get("updated_at"))
            changes.append(f"记忆偏好：排除高危风险（来源：{src}）")
            used.append("risk_exclude_high")

        excl = prefs.get("excluded_industries")
        if excl is not None and isinstance(excl.get("value"), dict):
            counts: dict[str, int] = excl["value"]
            # 用户当前明确想看的行业不强制排除
            candidates = sorted(
                ind for ind in counts
                if ind not in merged.universe.exclude_industries
                and ind not in merged.universe.industries
            )
            if candidates:
                merged.universe.exclude_industries = sorted(
                    set(merged.universe.exclude_industries) | set(candidates)
                )
                src = _source_desc(excl.get("source_text"), excl.get("updated_at"))
                detail = "、".join(f"{ind}×{int(counts[ind])}" for ind in candidates)
                changes.append(f"记忆偏好：常排除行业 {detail}（来源：{src}）")
                used.append("excluded_industries")

        holdings_pref = prefs.get("holdings_exclude")
        if holdings_pref is not None and isinstance(holdings_pref.get("value"), list):
            existing = [str(x) for x in merged.constraints.holdings_exclude]
            added = [str(x) for x in holdings_pref["value"] if str(x) not in existing]
            if added:
                merged.constraints.holdings_exclude = existing + added
                src = _source_desc(holdings_pref.get("source_text"), holdings_pref.get("updated_at"))
                changes.append(f"记忆偏好：排除持仓 {'、'.join(added)}（来源：{src}）")
                used.append("holdings_exclude")

        return merged, changes, used

    def format_preferences(self) -> list[str]:
        """给人看的偏好摘要（界面侧栏用）。"""
        prefs = self.load_preferences()
        lines: list[str] = []
        budget = prefs.get("budget")
        if budget is not None:
            src = _source_desc(budget.get("source_text"), budget.get("updated_at"))
            lines.append(f"预算：{float(budget['value']):g} 元（来源：{src}）")
        risk = prefs.get("risk_exclude_high")
        if risk is not None and risk.get("value"):
            src = _source_desc(risk.get("source_text"), risk.get("updated_at"))
            lines.append(f"排除高危风险（来源：{src}）")
        excl = prefs.get("excluded_industries")
        if excl is not None and isinstance(excl.get("value"), dict) and excl["value"]:
            counts = excl["value"]
            detail = "、".join(f"{k}×{int(v)}" for k, v in sorted(counts.items()))
            src = _source_desc(excl.get("source_text"), excl.get("updated_at"))
            lines.append(f"常排除行业：{detail}（来源：{src}）")
        holdings = prefs.get("holdings_exclude")
        if holdings is not None and isinstance(holdings.get("value"), list) and holdings["value"]:
            src = _source_desc(holdings.get("source_text"), holdings.get("updated_at"))
            lines.append(f"排除持仓：{'、'.join(holdings['value'])}（来源：{src}）")
        return lines


__all__ = [
    "DEFAULT_DB_PATH", "RECALL_CUES", "MemoryStore",
    "is_recall_request",
]
