"""Live sessions, one per visitor, and the limits that protect a public host.

The registry is the only process-wide state that touches visitors, and it
holds nothing a visitor said: sessions are created when a page's /ws opens
and dropped when it closes, taking their conversation with them. What stays
is counters (sessions per address, the daily call budget) and the set of
spent session ids, which lets a token be used once.
"""
from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from .budget import BudgetedPredictor, DailyBudget
from .config import Settings
from .predictor.base import WordPredictor
from .security import SlidingWindow, sign_token

TOKEN_TTL_S = 120.0  # a token must be presented within this long of issue


@dataclass
class LiveSession:
    sid: str
    mode: str
    session: Any                       # backend.session.EchoSession
    predictor: WordPredictor
    started: float = field(default_factory=time.monotonic)
    last_input: float = field(default_factory=time.monotonic)
    audio: Any = None                  # the paired /ws/audio socket, if any
    segment_start: int | None = None   # page-clock start of the next speech segment
    audio_seconds: float = 0.0         # speech sent for server transcription
    segment_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def touch(self) -> None:
        self.last_input = time.monotonic()


class Registry:
    def __init__(self, settings: Settings, live_predictor: WordPredictor | None,
                 replay_predictor: WordPredictor) -> None:
        self.settings = settings
        self.secret = settings.session_secret or secrets.token_urlsafe(32)
        self.live_predictor = live_predictor
        self.replay_predictor = replay_predictor
        self.budget = DailyBudget(settings.daily_llm_calls)
        self.per_ip = SlidingWindow(settings.sessions_per_ip_hour, 3600.0)
        self._live: dict[str, LiveSession] = {}
        self._spent: dict[str, float] = {}   # sid -> token expiry (monotonic)

    # --- admission ------------------------------------------------------
    def live_state(self) -> str:
        """Whether a new live session could start right now."""
        if self.settings.kill_switch or self.live_predictor is None:
            return "paused"
        if self.budget.remaining() <= 0:
            return "budget_exhausted"
        return "ready"

    def issue(self, mode: str, address: str) -> tuple[int, dict]:
        """(HTTP status, body) for POST /api/session."""
        if mode not in ("live", "replay"):
            return 400, {"state": "bad_request"}
        if mode == "live":
            state = self.live_state()
            if state != "ready":
                return 200, {"state": state}
        if self.active_count() >= self.settings.max_sessions:
            return 200, {"state": "busy"}
        if not self.per_ip.allow(address):
            return 429, {"state": "rate_limited"}
        sid = secrets.token_urlsafe(12)
        token = sign_token({"sid": sid, "mode": mode}, self.secret, TOKEN_TTL_S)
        return 200, {
            "state": "ready",
            "token": token,
            "mode": mode,
            "session_max_s": self.settings.session_max_s,
            "idle_s": self.settings.session_idle_s,
        }

    # --- lifecycle --------------------------------------------------------
    def open(self, claims: dict, on_exhausted) -> LiveSession | None:
        """Create the session for a verified token, or None if it was used."""
        from .session import EchoSession  # import here: session pulls in the pipeline

        sid = str(claims.get("sid", ""))
        self._prune()
        if not sid or sid in self._spent or sid in self._live:
            return None
        self._spent[sid] = time.monotonic() + TOKEN_TTL_S + 5
        mode = str(claims.get("mode", "live"))
        if mode == "replay":
            predictor: WordPredictor = self.replay_predictor
        else:
            if self.live_predictor is None:
                return None
            predictor = BudgetedPredictor(self.live_predictor, self.budget,
                                          self.settings.session_llm_calls, on_exhausted)
        live = LiveSession(sid=sid, mode=mode,
                           session=EchoSession(self.settings, predictor=predictor),
                           predictor=predictor)
        self._live[sid] = live
        return live

    def get(self, sid: str) -> LiveSession | None:
        return self._live.get(sid)

    def close(self, sid: str) -> None:
        live = self._live.pop(sid, None)
        if live is None:
            return
        pipeline = live.session.pipeline
        for task in list(getattr(pipeline, "_shadow_tasks", ())):
            task.cancel()

    def active_count(self) -> int:
        return len(self._live)

    def _prune(self) -> None:
        now = time.monotonic()
        for sid, until in list(self._spent.items()):
            if until < now:
                del self._spent[sid]
        self.per_ip.prune()
