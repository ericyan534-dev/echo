"""Recorded predictor for the replay demonstrations.

The replay clips have fixed words, so every fragment the pipeline can ask
about is known in advance. scripts/record_replay.py runs each clip through
the real pipeline with the live model once and saves what the model answered
for every fragment it was asked about (backend/replay/recorded.json). Replay
sessions answer from that file, so a visitor watching a replay costs nothing
and sees what the real model said.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..schemas import Candidate
from .base import WordPredictor

RECORDING = Path(__file__).resolve().parent.parent / "replay" / "recorded.json"


def _key(fragment: str) -> str:
    return " ".join(fragment.lower().split())


def recorded_key(fragment: str, excluded: list[str] | None = None) -> str:
    """The file's key: the fragment, plus the rejected words when there are any."""
    key = _key(fragment)
    if excluded:
        key += " || not " + ", ".join(sorted(w.lower() for w in excluded))
    return key


class RecordedPredictor(WordPredictor):
    def __init__(self, path: Path = RECORDING, max_candidates: int = 3) -> None:
        self.max_candidates = max_candidates
        self.table: dict[str, list[dict]] = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.table = {_key(k): v for k, v in data.get("answers", {}).items()}

    async def predict(self, context: list[str], fragment: str,
                      excluded: list[str] | None = None,
                      entities: list[str] | None = None,
                      already_served: list[str] | None = None) -> list[Candidate]:
        answer = self.table.get(recorded_key(fragment, excluded))
        key = _key(fragment)
        if answer is None:
            answer = self.table.get(key)
        if answer is None:
            # The nearest recorded fragment this one extends, so a fragment
            # that drifted by a word still gets the answer recorded for it.
            prefixes = [k for k in self.table if " || " not in k and key.startswith(k)]
            if not prefixes:
                return []
            answer = self.table[max(prefixes, key=len)]
        skip = {w.lower() for w in (excluded or [])}
        out = [Candidate(word=c["word"], confidence=float(c.get("confidence", 0.0)))
               for c in answer if c["word"].lower() not in skip]
        return out[: self.max_candidates]
