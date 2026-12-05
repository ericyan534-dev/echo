"""Server-side transcription of short speech segments, for browsers without
built-in speech recognition (Safari, Firefox, phones).

The page finds the speech itself with its on-device voice detector and sends
each stretch of speech (at most a few seconds, cut at a short pause) as
16 kHz PCM16. The server turns it into words with a multimodal model asked
for a verbatim transcript, which keeps "um" and "uh" the way browser
recognizers do not. Nothing is stored: the audio exists only for the call.
"""
from __future__ import annotations

import io
import re
import wave
from typing import Protocol

from ..schemas import Word

PROMPT = (
    "Transcribe this speech verbatim in lowercase. Keep every filler such as um and uh, "
    "repeated words and cut-off words exactly as spoken. Output only the words, with no "
    "punctuation. If there is no speech, output nothing."
)

SR = 16_000
_TOKEN = re.compile(r"[a-z0-9']+(?:-[a-z0-9']+)*", re.IGNORECASE)


class SegmentTranscriber(Protocol):
    async def transcribe(self, pcm16: bytes, vocabulary: list[str]) -> str: ...


def pcm_to_wav(pcm16: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm16)
    return buf.getvalue()


def words_from_text(text: str, start_ms: int, duration_ms: int, max_words: int = 60) -> list[Word]:
    """Spread the transcript's words across the segment in proportion to
    their length, which is close enough for the pause trigger: the segment
    ends where the speaker paused, and the last word ends there too."""
    tokens = _TOKEN.findall(text or "")[:max_words]
    if not tokens:
        return []
    weights = [len(t) + 2 for t in tokens]
    total = sum(weights)
    out: list[Word] = []
    t = float(start_ms)
    for tok, wt in zip(tokens, weights):
        d = duration_ms * wt / total
        out.append(Word(text=tok, start_ms=int(t), end_ms=int(t + d)))
        t += d
    return out


class GeminiSegmentTranscriber:
    def __init__(self, api_key: str, model: str) -> None:
        from google import genai  # lazy

        self._client = genai.Client(api_key=api_key)
        self.model = model

    async def transcribe(self, pcm16: bytes, vocabulary: list[str]) -> str:
        from google.genai import types

        prompt = PROMPT
        if vocabulary:
            prompt += " Names and words this speaker often uses: " + ", ".join(vocabulary[:40]) + "."
        thinking = (types.ThinkingConfig(thinking_budget=0) if self.model.startswith("gemini-2")
                    else types.ThinkingConfig(thinking_level="minimal"))
        resp = await self._client.aio.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=pcm_to_wav(pcm16), mime_type="audio/wav"), prompt],
            config=types.GenerateContentConfig(temperature=0, max_output_tokens=200,
                                               thinking_config=thinking),
        )
        return (resp.text or "").strip()
