"""Signed session tokens, client addresses, and small in-process limiters.

A token is `base64url(json payload) + "." + base64url(HMAC-SHA256)`. It names
one session (`sid`) and its mode, and expires. The browser gets one from
POST /api/session and presents it on both sockets; that is what pairs the
audio socket with its own UI socket and nobody else's.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections import deque
from typing import Any, Mapping


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_token(payload: Mapping[str, Any], secret: str, ttl_s: float) -> str:
    body = dict(payload)
    body["exp"] = time.time() + ttl_s
    head = _b64(json.dumps(body, separators=(",", ":"), sort_keys=True).encode())
    sig = hmac.new(secret.encode(), head.encode(), hashlib.sha256).digest()
    return head + "." + _b64(sig)


def verify_token(token: str | None, secret: str) -> dict | None:
    """The payload if the signature matches and it has not expired, else None."""
    if not token or "." not in token:
        return None
    head, sig = token.rsplit(".", 1)
    want = hmac.new(secret.encode(), head.encode(), hashlib.sha256).digest()
    try:
        if not hmac.compare_digest(want, _unb64(sig)):
            return None
        body = json.loads(_unb64(head))
    except (ValueError, TypeError):
        return None
    if not isinstance(body, dict) or float(body.get("exp", 0)) < time.time():
        return None
    return body


def client_address(headers: Mapping[str, str], fallback: str | None) -> str:
    """The visitor's address as the edge reports it.

    Behind the edge Worker the request comes from Cloudflare, so the
    visitor's address arrives in a header. Only the first hop counts.
    """
    for name in ("x-client-ip", "cf-connecting-ip", "fly-client-ip"):
        value = headers.get(name)
        if value:
            return value.split(",")[0].strip()
    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return fallback or "unknown"


def secret_matches(given: str | None, expected: str) -> bool:
    return bool(given) and hmac.compare_digest(given.encode(), expected.encode())


class SlidingWindow:
    """At most `limit` events per `window_s` for each key."""

    def __init__(self, limit: int, window_s: float) -> None:
        self.limit = limit
        self.window_s = window_s
        self._events: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        q = self._events.setdefault(key, deque())
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True

    def prune(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        for key in list(self._events):
            q = self._events[key]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if not q:
                del self._events[key]


class TokenBucket:
    """Per-socket message rate: `rate` per second with bursts up to `burst`."""

    def __init__(self, rate: float, burst: float) -> None:
        self.rate = rate
        self.burst = burst
        self.tokens = burst
        self.at = time.monotonic()

    def take(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.at) * self.rate)
        self.at = now
        if self.tokens < 1:
            return False
        self.tokens -= 1
        return True
