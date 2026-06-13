"""
Adaptive difficulty engine.

Tracks per-session answer history, computes rolling accuracy per difficulty
level, and recommends the next difficulty based on escalation / de-escalation
thresholds.

Rules
-----
- Accuracy ≥ 80 % on current difficulty  → escalate  (Easy → Medium → Hard)
- Accuracy ≤ 40 % on current difficulty  → de-escalate (Hard → Medium → Easy)
- Otherwise                              → stay at current difficulty
"""

from __future__ import annotations

import logging
from collections import defaultdict

from app.schemas.quiz import (
    AdaptiveState,
    Difficulty,
    PerformanceRecord,
    PerformanceSubmission,
)

logger = logging.getLogger(__name__)

# ── Thresholds ───────────────────────────────────────────────────────────────
_ESCALATE_THRESHOLD = 0.80
_DEESCALATE_THRESHOLD = 0.40
_MIN_ANSWERS_FOR_ADJUSTMENT = 3  # require at least N answers before adjusting

# Ordered difficulty ladder
_DIFFICULTY_LADDER: list[Difficulty] = [
    Difficulty.EASY,
    Difficulty.MEDIUM,
    Difficulty.HARD,
]


class AdaptiveEngine:
    """In-memory adaptive state manager keyed by session_id."""

    def __init__(self) -> None:
        self._states: dict[str, AdaptiveState] = {}

    # ── Public API ───────────────────────────────────────────────────────

    def get_or_create_state(self, session_id: str) -> AdaptiveState:
        """Return existing state or bootstrap a new one."""
        if session_id not in self._states:
            self._states[session_id] = AdaptiveState(session_id=session_id)
        return self._states[session_id]

    def submit_performance(
        self,
        submission: PerformanceSubmission,
        question_difficulty: Difficulty = Difficulty.MEDIUM,
    ) -> AdaptiveState:
        """
        Record one answer and recalculate the recommended difficulty.

        Parameters
        ----------
        submission : PerformanceSubmission
            The user's answer submission.
        question_difficulty : Difficulty
            Difficulty of the question being answered (defaults to Medium
            when the caller doesn't track it).

        Returns
        -------
        AdaptiveState
            Updated state snapshot.
        """
        state = self.get_or_create_state(submission.session_id)

        # Append record
        record = PerformanceRecord(
            question_id=submission.question_id,
            difficulty=question_difficulty,
            is_correct=submission.is_correct,
            time_taken_seconds=submission.time_taken_seconds,
        )
        state.history.append(record)
        state.total_answered = len(state.history)

        # Recompute accuracy per difficulty
        state.accuracy_by_difficulty = self._compute_accuracy(state.history)

        # Determine next difficulty
        state.current_difficulty = question_difficulty
        state.recommended_difficulty = self._next_difficulty(state)

        return state

    def get_state(self, session_id: str) -> AdaptiveState:
        """Return the current adaptive state for a session."""
        return self.get_or_create_state(session_id)

    # ── Internals ────────────────────────────────────────────────────────

    @staticmethod
    def _compute_accuracy(
        history: list[PerformanceRecord],
    ) -> dict[str, float]:
        """Compute accuracy (0-1) grouped by difficulty level."""
        correct: dict[str, int] = defaultdict(int)
        total: dict[str, int] = defaultdict(int)

        for rec in history:
            key = rec.difficulty.value
            total[key] += 1
            if rec.is_correct:
                correct[key] += 1

        return {
            diff: (correct[diff] / total[diff]) if total[diff] else 0.0
            for diff in total
        }

    @staticmethod
    def _next_difficulty(state: AdaptiveState) -> Difficulty:
        """Apply escalation / de-escalation rules."""
        current = state.current_difficulty
        current_accuracy = state.accuracy_by_difficulty.get(current.value, 0.0)

        # Count how many answers at the current difficulty
        answers_at_level = sum(
            1 for r in state.history if r.difficulty == current
        )
        if answers_at_level < _MIN_ANSWERS_FOR_ADJUSTMENT:
            return current  # not enough data yet

        idx = _DIFFICULTY_LADDER.index(current)

        if current_accuracy >= _ESCALATE_THRESHOLD and idx < len(_DIFFICULTY_LADDER) - 1:
            new = _DIFFICULTY_LADDER[idx + 1]
            logger.info(
                "Session %s: escalating %s → %s (accuracy %.0f%%)",
                state.session_id, current.value, new.value, current_accuracy * 100,
            )
            return new

        if current_accuracy <= _DEESCALATE_THRESHOLD and idx > 0:
            new = _DIFFICULTY_LADDER[idx - 1]
            logger.info(
                "Session %s: de-escalating %s → %s (accuracy %.0f%%)",
                state.session_id, current.value, new.value, current_accuracy * 100,
            )
            return new

        return current
