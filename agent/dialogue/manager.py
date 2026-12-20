"""对话状态管理（阶段 4 版）。

- 保存当前策略与历史版本，支持撤销；
- 新查询 → 解析 → 歧义影响度评估 → 必要时生成澄清问题（≤2 个）；
- 回答澄清问题 → 合并进当前策略（不产生新查询）；
- 后续话语 → 识别为增量修订（revise），在旧策略上做 diff；
- 撤销回到上一版策略。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from ..nlu.intent import (
    INTENT_SCREEN,
    detect_intent,
    guidance_message,
)
from ..nlu.rules import ParseResult, parse
from ..schema import Strategy
from ..store.memory import MemoryStore, is_recall_request
from .clarify import (
    DEFAULT_JACCARD_THRESHOLD,
    DEFAULT_MAX_QUESTIONS,
    ClarificationQuestion,
    ClarifyDecision,
    analyze_ambiguities,
    apply_clarification,
    match_answer,
)
from .revise import revise


@dataclass
class ConversationTurn:
    turn: int
    text: str
    strategy: Strategy
    result: ParseResult
    action: str = "new"
    changes: list[str] = field(default_factory=list)
    questions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "text": self.text,
            "strategy": self.strategy.model_dump(),
            "recognized": self.result.recognized,
            "notes": self.result.notes,
            "unsupported": self.result.unsupported,
            "ambiguities": self.result.ambiguities,
            "action": self.action,
            "changes": self.changes,
            "questions": self.questions,
        }


def is_empty_strategy(strategy: Strategy) -> bool:
    """策略是否没有任何有效筛选条件（只有 limit/budget 不算有效筛选）。"""
    if strategy.conditions:
        return False
    if strategy.universe.industries or strategy.universe.exclude_industries:
        return False
    if set(strategy.universe.boards) != {"main", "gem", "star"}:
        return False
    if strategy.ranking is not None:
        return False
    c = strategy.constraints
    if c.max_price is not None or c.min_amount_yi is not None or c.holdings_exclude:
        return False
    if strategy.risk.exclude_high or strategy.risk.exclude_medium or strategy.risk.max_high > 0:
        return False
    return True


@dataclass
class TurnOutcome:
    """一轮对话的结构化结果，供界面与评测使用。"""

    result: ParseResult
    action: str  # new / revise / answer / undo
    changes: list[str] = field(default_factory=list)
    questions: list[ClarificationQuestion] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)

    @property
    def strategy(self) -> Strategy:
        return self.result.strategy

    @property
    def pending_clarifications(self) -> list[dict[str, Any]]:
        return [q.to_dict() for q in self.questions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "changes": self.changes,
            "questions": [q.to_dict() for q in self.questions],
            "skipped": self.skipped,
            "result": self.result.to_dict(),
        }


class DialogueManager:
    def __init__(
        self,
        max_history: int = 50,
        jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
        max_questions: int = DEFAULT_MAX_QUESTIONS,
        enable_clarify: bool = True,
        enable_revise: bool = True,
        memory: MemoryStore | None = None,
        session_id: str | None = None,
    ):
        self.max_history = max_history
        self.jaccard_threshold = jaccard_threshold
        self.max_questions = max_questions
        self.enable_clarify = enable_clarify
        self.enable_revise = enable_revise
        self.memory = memory
        if session_id is None:
            self.session_id = self._new_session_id() if memory is not None else "default"
        else:
            self.session_id = session_id
        self.history: list[ConversationTurn] = []
        self.turn = 0
        self.pending_questions: list[ClarificationQuestion] = []
        self.last_decision: ClarifyDecision | None = None

    @property
    def current_strategy(self) -> Strategy | None:
        return self.history[-1].strategy if self.history else None

    @property
    def current_turn(self) -> ConversationTurn | None:
        return self.history[-1] if self.history else None

    @property
    def can_undo(self) -> bool:
        return len(self.history) >= 2

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def handle(
        self,
        text: str,
        parse_fn: Callable[[str], ParseResult] | None = None,
        revision_fn: Callable[[Strategy, str], Any] | None = None,
    ) -> ParseResult:
        """兼容阶段 2 的接口：只返回 ParseResult。"""
        return self.handle_turn(text, parse_fn=parse_fn, revision_fn=revision_fn).result

    def handle_turn(
        self,
        text: str,
        parse_fn: Callable[[str], ParseResult] | None = None,
        revision_fn: Callable[[Strategy, str], Any] | None = None,
    ) -> TurnOutcome:
        parse_fn = parse_fn or parse
        text = (text or "").strip()
        if not text:
            return self._guidance("empty_query")

        # 0) 意图守卫：问候 / 能力询问 / 超出职责（原因解释、预测、投资建议等）
        intent = detect_intent(text)
        if intent != INTENT_SCREEN:
            return self._guidance(intent)

        # 1) 待澄清状态：先看这句话是否在回答问题
        if self.pending_questions:
            answered: list[tuple[ClarificationQuestion, str]] = []
            for q in list(self.pending_questions):
                key = match_answer(q, text)
                if key is not None:
                    answered.append((q, key))
            if answered:
                return self._apply_answers(answered, text=text)
            # 不是回答：放弃未回答的澄清，按新话语继续处理
            self.pending_questions = []

        # 2) 记忆召回（“还是老样子 / 按之前偏好”）
        if self.memory is not None and is_recall_request(text):
            parsed = parse_fn(text)
            prefs = self.memory.load_preferences()
            if prefs:
                merged, changes, used = self.memory.apply_preferences(parsed.strategy, prefs)
                if changes:
                    notes = list(parsed.notes) + ["从记忆合并偏好：" + "；".join(changes)]
                    result = ParseResult(
                        strategy=merged,
                        notes=list(dict.fromkeys(notes)),
                        ambiguities=list(parsed.ambiguities),
                        unsupported=list(parsed.unsupported),
                        recognized=list(dict.fromkeys(list(parsed.recognized) + changes)),
                        source=f"{parsed.source or 'rules'}+memory",
                        meta={"memory": used, "preferences": prefs},
                    )
                    return self._finalize(text, result, action="recall", changes=changes)
                if is_empty_strategy(parsed.strategy):
                    return self._guidance(
                        "empty_query", unsupported=parsed.unsupported, notes=parsed.notes
                    )
                return self._finalize(text, parsed, action="new", changes=[])
            parsed.notes = list(parsed.notes) + ["尚未保存历史偏好，请先说明筛选条件"]
            if is_empty_strategy(parsed.strategy):
                return self._guidance(
                    "empty_query", unsupported=parsed.unsupported, notes=parsed.notes
                )
            return self._finalize(text, parsed, action="new", changes=[])

        # 3) 增量修订（有上一版策略时；规则优先，hybrid/llm 模式可由 LLM 兜底）
        if self.enable_revise and self.current_strategy is not None:
            rev = revise(self.current_strategy, text)
            if rev.changed:
                result = ParseResult(
                    strategy=rev.strategy,
                    notes=list(rev.notes),
                    ambiguities=list(rev.ambiguities),
                    unsupported=list(rev.unsupported),
                    recognized=list(rev.changes),
                    source="revise",
                    meta={"changes": rev.changes},
                )
                return self._finalize(text, result, action="revise", changes=list(rev.changes))

            if revision_fn is not None:
                # 门控：仅当规则解析抽不出任何新条件（省略式短跟进）时才问 LLM
                probe = parse(text)
                if is_empty_strategy(probe.strategy):
                    try:
                        llm_rev = revision_fn(self.current_strategy, text)
                    except Exception:  # noqa: BLE001
                        llm_rev = None
                    if llm_rev is not None and getattr(llm_rev, "changed", False):
                        result = ParseResult(
                            strategy=llm_rev.strategy,
                            notes=list(getattr(llm_rev, "notes", []) or []),
                            ambiguities=list(getattr(llm_rev, "ambiguities", []) or []),
                            unsupported=list(getattr(llm_rev, "unsupported", []) or []),
                            recognized=list(llm_rev.changes),
                            source="revise_llm",
                            meta={"changes": llm_rev.changes},
                        )
                        return self._finalize(
                            text, result, action="revise", changes=list(llm_rev.changes)
                        )

        # 4) 新查询
        result = parse_fn(text)
        if is_empty_strategy(result.strategy):
            return self._guidance(
                "empty_query", unsupported=result.unsupported, notes=result.notes
            )
        return self._finalize(text, result, action="new", changes=[])

    def _guidance(
        self,
        kind: str,
        unsupported: list[str] | None = None,
        notes: list[str] | None = None,
    ) -> TurnOutcome:
        """不改变策略/历史/偏好的引导回复。"""
        message = guidance_message(kind, unsupported)
        extras = [
            n for n in (notes or [])
            if n and not str(n).startswith("没有识别到") and str(n) not in message
        ]
        if extras:
            message = "\n".join(str(x) for x in extras) + "\n\n" + message
        result = ParseResult(
            strategy=Strategy(),
            notes=[message],
            ambiguities=[],
            unsupported=list(unsupported or []),
            recognized=[],
            source="guidance",
            meta={"guidance": kind},
        )
        return TurnOutcome(result=result, action="guidance", changes=[], questions=[])

    # ------------------------------------------------------------------
    # 澄清回答
    # ------------------------------------------------------------------
    def answer_questions(self, answers: dict[str, str]) -> TurnOutcome | None:
        """按界面提交的 {slot: option_key} 回答待澄清问题。"""
        if not self.pending_questions:
            return None
        answered: list[tuple[ClarificationQuestion, str]] = []
        for q in list(self.pending_questions):
            key = answers.get(q.slot)
            if key is None:
                # 兼容用选项 label 提交
                for opt in q.options:
                    if answers.get(q.slot) == opt.label:
                        key = opt.key
                        break
            if key is not None:
                answered.append((q, key))
        if not answered:
            return None
        text = "；".join(
            f"{q.slot}={next((o.label for o in q.options if o.key == key), key)}"
            for q, key in answered
        )
        return self._apply_answers(answered, text=text)

    def _apply_answers(
        self,
        answered: list[tuple[ClarificationQuestion, str]],
        text: str = "",
    ) -> TurnOutcome:
        turn = self.current_turn
        base = self.current_strategy or Strategy()
        strategy = base
        changes: list[str] = []
        for q, key in answered:
            new_strategy = apply_clarification(strategy, q.slot, key, q.type)
            if new_strategy is None:
                continue
            strategy = new_strategy
            label = next((o.label for o in q.options if o.key == key), key)
            changes.append(f"澄清「{q.slot}」→ {label}")
            if q in self.pending_questions:
                self.pending_questions.remove(q)

        prev_result = turn.result if turn is not None else None
        notes = list(prev_result.notes) if prev_result else []
        notes.extend(changes)
        result = ParseResult(
            strategy=strategy,
            notes=list(dict.fromkeys(notes)),
            ambiguities=[],
            unsupported=list(prev_result.unsupported) if prev_result else [],
            recognized=list(changes),
            source="clarify",
            meta={"clarified": changes},
        )
        # 回答澄清也记作一轮，便于撤销回默认策略
        self.turn += 1
        self.history.append(ConversationTurn(
            turn=self.turn,
            text=text,
            strategy=strategy,
            result=result,
            action="answer",
            changes=list(changes),
            questions=[q.to_dict() for q in self.pending_questions],
        ))
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        self._remember(text, strategy, changes, action="answer")
        return TurnOutcome(
            result=result,
            action="answer",
            changes=changes,
            questions=list(self.pending_questions),
        )

    # ------------------------------------------------------------------
    # 记录与撤销
    # ------------------------------------------------------------------
    def _finalize(
        self,
        text: str,
        result: ParseResult,
        action: str,
        changes: list[str],
    ) -> TurnOutcome:
        questions: list[ClarificationQuestion] = []
        skipped: list[dict[str, Any]] = []
        if self.enable_clarify:
            decision = analyze_ambiguities(
                result,
                threshold=self.jaccard_threshold,
                max_questions=self.max_questions,
            )
            questions = decision.questions
            skipped = decision.skipped
            self.last_decision = decision
        self.pending_questions = list(questions)
        self.turn += 1
        self.history.append(ConversationTurn(
            turn=self.turn,
            text=text,
            strategy=result.strategy,
            result=result,
            action=action,
            changes=list(changes),
            questions=[q.to_dict() for q in questions],
        ))
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        self._remember(text, result.strategy, changes, action=action)
        return TurnOutcome(
            result=result,
            action=action,
            changes=changes,
            questions=questions,
            skipped=skipped,
        )

    def _remember(
        self,
        text: str,
        strategy: Strategy,
        changes: list[str],
        action: str,
    ) -> None:
        if self.memory is None:
            return
        try:
            self.memory.save_turn(
                self.session_id, self.turn, text, strategy,
                action=action, changes=changes,
            )
            if action != "recall":
                self.memory.learn_from_strategy(strategy, text, action=action)
        except Exception:  # noqa: BLE001 - 记忆写入失败不应阻断主流程
            pass

    def undo(self) -> ConversationTurn | None:
        """回退到上一版策略。"""
        if len(self.history) < 2:
            return None
        self.history.pop()
        self.turn = self.history[-1].turn
        self.pending_questions = []
        self.last_decision = None
        return self.history[-1]

    def reset(self) -> None:
        self.history.clear()
        self.turn = 0
        self.pending_questions = []
        self.last_decision = None

    @staticmethod
    def _new_session_id() -> str:
        return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]

    def start_new_session(self, session_id: str | None = None) -> str:
        """新开一个空白会话；旧会话仍保留在 SQLite 历史里。"""
        self.history.clear()
        self.turn = 0
        self.pending_questions = []
        self.last_decision = None
        self.session_id = session_id or self._new_session_id()
        return self.session_id

    def load_session(self, session_id: str) -> bool:
        """把 SQLite 里的历史会话恢复为当前对话上下文。"""
        if self.memory is None:
            return False
        rows = self.memory.load_session(session_id)
        if not rows:
            return False
        history: list[ConversationTurn] = []
        for row in rows:
            strategy = Strategy.model_validate(row["strategy"])
            result = ParseResult(
                strategy=strategy,
                notes=[],
                ambiguities=[],
                unsupported=[],
                recognized=[],
                source=str(row.get("action") or "new"),
                meta={"restored": True},
            )
            history.append(ConversationTurn(
                turn=int(row["turn"]),
                text=str(row.get("user_text") or ""),
                strategy=strategy,
                result=result,
                action=str(row.get("action") or "new"),
                changes=list(row.get("changes") or []),
                questions=[],
            ))
        self.history = history
        self.turn = history[-1].turn
        self.session_id = session_id
        self.pending_questions = []
        self.last_decision = None
        return True


__all__ = ["ConversationTurn", "DialogueManager", "TurnOutcome"]
