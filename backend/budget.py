"""The daily budget for paid model calls, and the predictor that spends it.

Every live session's predictor is wrapped in BudgetedPredictor. Each call
draws one unit from the process-wide DailyBudget and one from the session's
own allowance. When either is spent the call returns no candidates and the
session is told, so the page can say plainly that today's budget is used up.
"""
from __future__ import annotations

import datetime as _dt
from typing import Callable

from .predictor.base import WordPredictor
from .schemas import Candidate


def _today() -> str:
    return _dt.datetime.now(_dt.timezone.utc).date().isoformat()


class DailyBudget:
    def __init__(self, calls_per_day: int, today: Callable[[], str] = _today) -> None:
        self.calls_per_day = max(0, int(calls_per_day))
        self._today = today
        self._day = today()
        self.used = 0

    def _roll(self) -> None:
        day = self._today()
        if day != self._day:
            self._day = day
            self.used = 0

    def remaining(self) -> int:
        self._roll()
        return max(0, self.calls_per_day - self.used)

    def take(self) -> bool:
        self._roll()
        if self.used >= self.calls_per_day:
            return False
        self.used += 1
        return True


class BudgetedPredictor(WordPredictor):
    """Spends one unit of the daily and the session budget per model call."""

    def __init__(self, inner: WordPredictor, daily: DailyBudget, session_calls: int,
                 on_exhausted: Callable[[], None] | None = None) -> None:
        self.inner = inner
        self.daily = daily
        self.session_left = max(0, int(session_calls))
        self.on_exhausted = on_exhausted
        self.calls = 0
        self.exhausted = False
        if hasattr(inner, "predict_stream"):
            # Offered only when the inner provider streams, so the pipeline's
            # first-word path is taken exactly when it can help.
            self.predict_stream = self._predict_stream

    def _spend(self) -> bool:
        if self.session_left <= 0 or not self.daily.take():
            if not self.exhausted:
                self.exhausted = True
                if self.on_exhausted is not None:
                    self.on_exhausted()
            return False
        self.session_left -= 1
        self.calls += 1
        return True

    async def _predict_stream(self, context, fragment, **kwargs):
        if not self._spend():
            yield []
            return
        async for partial in self.inner.predict_stream(context, fragment, **kwargs):
            yield partial

    @property
    def capabilities(self):
        return self.inner.capabilities

    async def predict(self, context: list[str], fragment: str,
                      excluded: list[str] | None = None,
                      entities: list[str] | None = None,
                      already_served: list[str] | None = None) -> list[Candidate]:
        if not self._spend():
            return []
        return await self.inner.predict(context, fragment, excluded=excluded,
                                        entities=entities, already_served=already_served)
