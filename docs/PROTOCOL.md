# Echo: protocol reference

The wire format between a page and the Echo server (`backend/app.py`,
`backend/registry.py`, `backend/session.py`, `backend/schemas.py`; the app's
side is `web/src/engine/protocol.ts` and `driver.ts`). For the reasons behind
the triggers and prefetch see [`ARCHITECTURE.md`](ARCHITECTURE.md).

| Endpoint | Transport | Purpose |
|---|---|---|
| `GET /healthz` | JSON | liveness for the host: `{"status":"ok","version":...}` |
| `GET /api/status` | JSON | public: whether live listening is available now |
| `POST /api/session` | JSON | a signed token for one session, or a plain state |
| `GET /api/config` | JSON | detector timing and who owns the transcript |
| `/ws?token=` | WS, JSON text | the session: transcript and acoustic events in, predictions out |
| `/ws/audio?token=` | WS, binary | optional raw PCM16 for server-side detection (acoustic extra only) |

## Sessions

Every visitor gets their own session. `POST /api/session` with
`{"mode":"live"}` (the configured model) or `{"mode":"replay"}` (answers
recorded from the model for the four demonstration clips; costs nothing)
returns either

```json
{"state":"ready","token":"<payload>.<hmac>","mode":"live","session_max_s":600,"idle_s":120}
```

or `{"state": "paused" | "budget_exhausted" | "busy"}` (HTTP 200) or
`{"state":"rate_limited"}` (HTTP 429). The token is HMAC-SHA256 signed with
`SESSION_SECRET`, names one session id and expires 120 s after issue. It opens
`/ws` once; the session is created when `/ws` opens and destroyed, with
everything said in it, when `/ws` closes. `/ws/audio` with the same token pairs
with that open session and no other.

When `EDGE_SECRET` is set, every `/api/*` path except `/api/status`, and both
sockets, require the header `x-edge-secret` (the edge Worker adds it). When
`ALLOWED_ORIGINS` is set, a socket's `Origin` must be in it.

Close codes: `4401` missing, bad, expired or spent token; `4403` edge secret or
origin refused; `4404` `/ws/audio` with no open session to pair with; `4429`
too many messages; `4501` this server has no server-side acoustic detection.

Limits held in the server whatever the edge does: one message is at most
16,384 characters; a word at most 48; `context` at most 12 lines of 200; 40
messages a second with bursts to 120; audio frames at most 16,000 bytes, 30 a
second. A session ends after `SESSION_MAX_S`, or after `SESSION_IDLE_S` without speech
input or a ping, with `{"type":"session_end","reason":"time"|"idle"}` before the close.

## `/ws` messages, page to server

| `type` | Fields | Effect |
|---|---|---|
| `word` | `text`, `start_ms`, `end_ms` (page clock) | one settled word of the transcript |
| `silence` | `at_ms` | a tick every 250 ms while a sentence is open; the pause trigger and the pause-onset prefetch read it |
| `turn_end` | | the sentence is over (2.5 s of quiet, 4 s after a suggestion) |
| `acoustic` | `kind` (`filler` or `prolongation`), `at_ms`, `confidence` | an event from the on-device detector |
| `context` | `lines` | earlier conversation, as turns |
| `reject` | `rejected` (every word rejected for this stall) | asks again, excluding them; recorded as "no" |
| `help` | | asks for a word now for the sentence so far (or the last turn), past the automatic triggers' gap; trigger `request` |
| `accept` | `word` | the speaker said yes: the word completes the stalled sentence in the conversation record, and the search ends |
| `heard` | `word` | the speaker tapped the card to hear it; recorded |
| `ping` | | answered with `pong`; also resets the idle timer, so a paused page sends one every 30 s |

## `/ws` messages, server to page

| `type` | Fields |
|---|---|
| `prediction` | `fragment`, `trigger`, `served` (`live`, `prefetch`, `prefetch-stale`, `reject`), `latency_ms`, `final`, `candidates` (`word`, `confidence`, at most three) |
| `budget_exhausted` | today's model budget (or this session's) is spent; sent once in place of an empty card |
| `session_end` | `reason`: `time` or `idle` |
| `need_words` | a `help` arrived before anything was said |
| `noted` | `action` (`accept` or `heard`), `word` (empty when there was nothing to accept) |
| `pong` | |

A streaming predictor sends the first word early as a prediction with
`final: false`, then the full list for the same fragment with `final: true`.

The sections below describe the engineering console's audio path and its
fields in detail; they predate per-visitor sessions where they say otherwise.

## `GET /api/config` — who owns the transcript

```json
{"asr_provider":"crisper","asr_mode":"verbatim","asr_model":"turbo",
 "predictor":"gemini","stall_pause_ms":1300,"stall_min_gap_ms":4000,
 "wearer_gate":false,"audio_source":null}
```

`wearer_gate` = whether the level-based speaker gate is on (`WEARER_GATE`, default
off). When `asr_provider` is `"crisper"` the browser MUST NOT start
`SpeechRecognition` — the server already transcribes the same PCM, and two
transcript sources feeding one `StallDetector` would put every word on the
timeline twice (only one carrying fillers/cut-offs). It's HTTP, not a WS greeting,
so an unsolicited first frame can't be misread as a reply.

## `/ws` — UI protocol (JSON)

`app.py:82-127`. One connection per UI tab; on connect `sess.attach_ui`, on
disconnect `sess.detach_ui`.

### Client → server

| `type` | Fields | Parsing / defaults | Effect |
|---|---|---|---|
| `word` | `text`, `start_ms`, `end_ms`, `is_final`, `wearer_conf` (float\|null, **optional**) | `text` `""`; `start/end_ms` `0` (via `int()`); `is_final` `True`; `wearer_conf` `None`, non-numeric ignored | Builds a `Word`, feeds `EchoPipeline.handle()` — may fire a trigger |
| `silence` | `at_ms` (int) | `0` | `SilenceTick(at_ms)` — lets the detector notice a mid-utterance pause |
| `turn_end` | — | — | Closes the utterance: the fragment (or last punctuation-completed sentence) becomes context; detector + prefetch cache reset |
| `context` | `lines` (list[str]) | missing/non-list → no-op | Each line appended via `conversation.add_turn(str(line))` — seeds prior turns on connect |
| `reject` | `rejected` (list[str]) | non-list/missing → `[]` (no-op) | Re-predicts for the **current active stall** excluding every word rejected so far; arrives as a `prediction` with `served:"reject"` |
| `ping` | — | — | Liveness; server replies `pong` |

Example — a stalled utterance, then rejecting the served word:

```json
{"type":"word","text":"made","start_ms":400,"end_ms":680,"is_final":true}
{"type":"silence","at_ms":3200}
{"type":"reject","rejected":["toaster"]}
```

The frontend sends the **full accumulated rejected list** each time, but the
pipeline also unions rejections per stall (`_rejected_this_stall`), so a delta or
the full list both work (`tests/test_ws_reject.py`). `reject` is a no-op when
there's no active stall or a reject is already in flight.

**`word.wearer_conf`** — optional speaker-gate evidence, a float `0.0..1.0`: the
sender's confidence that **this word was spoken by the wearer**. Computed in the
browser (`app.js` `wearerConfForWord`) where transcript words and PCM share a
clock: the word's 90th-percentile dBFS (padded 120 ms) vs a rolling 75th-pct
baseline over 12 s (adaptive, so moving the mic doesn't mute the wearer
permanently); `baseline−3 dB`→`1.0`, `baseline−15 dB`→`0.0`, linear between.
**Fail-open — absent/`null` means "unknown" and must never suppress.** The field
is *omitted entirely* (never sent as `0.0`) when the browser can't answer
honestly: no mic stream, <~2 s of voiced audio (cold baseline), no level samples
in the word's span, or Echo's own TTS speaking (those blocks excluded from the
baseline). A receiver must treat a missing field exactly as before the field
existed. **Honest limitation:** this is a level argument, not speaker ID — strong
for a lav ~5 cm from the mouth (wearer 10–20 dB louder), materially weaker for
a laptop mic on a table. Validated on synthetic
two-speaker mixes only (`eval/run_speaker_gate_eval.py`); **unvalidated in real
rooms.**

### Server → client

| `type` | Fields | Sent when |
|---|---|---|
| `prediction` | `fragment`, `trigger`, `served`, `latency_ms` (float, 1 dp), `candidates` (`[{word,confidence}]`, may be `[]`) | a stall fired and the predictor or cache produced a result |
| `acoustic_event` | `kind`, `at_ms` (int), `confidence` (float) | mirrored from `/ws/audio` for every detected event (dual-channel viz) |
| `transcript_word` | `text`, `start_ms`, `end_ms`, `source:"asr"` | **crisper only** — one committed verbatim word (`"[UM]"`, `"f-"`, a repeat) |
| `interim` | `text` | **crisper only** — the uncommitted tail, display only; never fed to the detector (a revised filler would fire a false stall) |
| `pong` | — | reply to `ping` |

**`acoustic_event.kind`**: with FillerNet (v2 default) `"filler"` or
`"prolongation"`; with StutterNet (`STUTTER_MODEL` set, v3 default) one of
`"block"`, `"prolongation"`, `"sound_rep"`, `"word_rep"`, `"filler"` — `"block"`
is the important new one (a silent struggle, the strongest evidence a speaker is
stuck). **`prediction.trigger`**: `"pause"`/`"filler"`/`"hedge"`/
`"filler_acoustic"`/`"prolongation"`. **`prediction.served`** (`schemas.py:25`):

| Value | Meaning |
|---|---|
| `"live"` | a real predictor round-trip (or an empty prefetch/live result) |
| `"prefetch"` | instantly from the prefetch cache (~0 ms) |
| `"prefetch-stale"` | the live call failed/timed out; the (possibly drifted) cache was served rather than crashing the stall |
| `"reject"` | re-predicted after the speaker rejected the previous word(s) |

`candidates` is ranked most-likely-first; may be `[]` (UI renders "no
suggestion"). Example:

```json
{"type":"prediction","fragment":"I made some toast in the","trigger":"pause",
 "served":"prefetch","latency_ms":0.3,
 "candidates":[{"word":"toaster","confidence":0.95},{"word":"oven","confidence":0.8}]}
```

## `/ws/audio` — raw audio (binary)

`app.py:130-145`. No JSON, no handshake: **every binary message is raw audio
appended to that connection's `AcousticStream`** (`session.py:74-84`). The server
sends nothing here — results mirror to `/ws` as `acoustic_event` (and feed the
shared pipeline, so they can also produce a `prediction`).

| Property | Value |
|---|---|
| Format | PCM16, little-endian, 16 kHz, mono |
| Framing | none — any frame size, concatenated into a rolling buffer |
| Odd-length frames | trailing unpaired byte dropped (`features.py pcm16_to_float`), never crashes |
| Streams per connection | each gets its own `AcousticStream` (independent VAD + gating) |

The browser `AudioWorklet` speaks it (`frontend/pcm-worklet.js` + `app.js
flushPCM`, flushing ≥1600 samples / 100 ms as `Int16Array`) whichever host input
is selected — the DJI Mic 2S receiver or the laptop array (`MICROPHONE.md`); any
other client sending the same format is accepted identically. Internally (not
the wire contract): Silero VAD
on 512-sample chunks, prolongation on 800-sample (50 ms) frames, FillerNet on the
trailing 1.0 s every `HOP_MS`=125 ms — all independent of the client's frame size.

**Clock:** `acoustic_event.at_ms` is sample-accurate — ms of audio consumed by
that stream since creation (`AcousticStream.now_ms`), **plus the connection's
offset from the session audio epoch**. The epoch is set by the process's first
`/ws/audio` connection and never resets; every consumer (`AcousticStream` and the
verbatim ASR's `Word`/`SilenceTick` timestamps) is lifted by the same offset,
because the session owns one `Timeline` — otherwise a socket joining 40 s late
would stamp its first word at 100 ms and interleave it 40 s into the past
(observed: fragment `"remember hello the there"`, computed pause 40100 ms).
**Only one connection at a time transcribes** under `crisper` — the first live
connection owns the transcript; later ones run acoustic-only; ownership releases
when the owner drops.

## Cross-references

- Design rationale, trigger definitions, dual-channel thesis: `ARCHITECTURE.md`
- Demo-day operational notes (chip/badge meanings, fallbacks): `DEMO_SCRIPT.md`
- The microphone profiles and the measured DJI Mic 2S behaviour: `MICROPHONE.md`
- Metric definitions and numbers (latency, F1): `EVAL.md`
