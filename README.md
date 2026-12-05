# Echo

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <img src=".github/assets/banner-light.svg" alt="Echo: real-time aphasia word-finding co-pilot" width="1200" height="200">
</picture>
</p>

<p align="center">
  <a href="https://github.com/ericyan534-dev/echo/commits/main"><img src="https://img.shields.io/github/last-commit/ericyan534-dev/echo?style=flat-square&labelColor=17181A&color=A8650F" alt="Last commit" height="20"></a>
  <img src="https://img.shields.io/github/languages/top/ericyan534-dev/echo?style=flat-square&labelColor=17181A&color=A8650F" alt="Top language" height="20">
  <a href="https://github.com/ericyan534-dev/echo/stargazers"><img src="https://img.shields.io/github/stars/ericyan534-dev/echo?style=flat-square&labelColor=17181A&color=A8650F" alt="Stars" height="20"></a>
</p>

Echo is a word-finding aid built for aphasia. It listens while you talk, notices when you get stuck on a word, and shows the word it thinks you mean on a large card you can tap to hear.

**Try it:** [echo.liqianyan.com](https://echo.liqianyan.com). Four recorded examples play first, in any browser. Then Listen works by voice in every browser, or by typing; "Help me find a word" asks at any moment, and a new card can show only the first sound until tapped. My words (names and things you often reach for), History (with print and CSV export for a therapist) and Settings (text size, colours, hand, hint level, microphone, and a pause threshold you can measure by reading aloud) stay on your device.

## How it works

```
microphone ──► speech recognition (the browser's) ──► words ─┐
     │                                                       ├─► stall detector ─► word model ─► card
     └──────► on-device detector: VAD, "um"/"uh", held sounds ┘    (server)        (Gemini)
```

Echo watches for three signs that a word will not come: a pause of more than a second in the middle of a sentence, a filled pause such as "um", and a description in place of the word ("what's it called", "the thing"). Mainstream speech recognizers drop "um" from their transcripts, so Echo hears it separately: a 136,000-parameter classifier (FillerNet) and Silero VAD run in the browser through ONNX Runtime Web, and only the events they notice are sent to the server. When the speaker pauses, the server starts one speculative request to the language model, so the word is usually ready by the time the pause counts as a stall.

## Results

| Measure | Result | Source |
|---|---|---|
| Word prediction, 60 hand-written items, Gemini 3.5 Flash-Lite | 54/60 top-1, 58/60 top-3, 698 ms median | `eval/results/prediction_eval_gemini35flashlite.json` |
| Model calls in a minute of speech, prefetch on pause onset | 8 to 11 (was 22 to 32 with prefetch every three words) | `eval/run_prefetch_rate.py` |
| Live end to end through the public edge | 5/5 cases, 560 to 730 ms model time, about 60 ms of edge overhead | `scripts/e2e_live.py --url` |
| Word prediction on real aphasic speech (APROCSA, six speakers) | 3/51 top-3, the same as a word-frequency baseline | `docs/EVAL.md` §16 |

The last row matters most. On written examples a stalled sentence usually contains enough to guess the word; in real aphasic speech it often does not, and no person with aphasia or speech-language pathologist has used Echo yet. The evaluation report in `docs/EVAL.md` has the detail.

## Run it locally

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # add -r requirements-dev.txt for the tests and the acoustic extra
cp .env.example .env                       # set GEMINI_API_KEY, or PREDICTOR_PROVIDER=mock
(cd web && npm ci && npm run build)
uvicorn backend.app:create_app --factory --port 4530
```

Open http://127.0.0.1:4530. For front-end work, run `npm run dev` in `web/`, which proxies `/api` and `/ws` to port 4530. Tests: `pytest`, `cd web && npm test`, `cd edge && npm test`.

## Privacy

In Chrome and Edge on a computer, live listening uses the browser's own speech recognition, run by the browser's maker. In other browsers the page's on-device voice detector cuts speech into short segments and sends them to Echo's server, which has a cloud model transcribe each one verbatim and keeps nothing. Echo's own filler and held-sound detector runs on the device and sends only the events it notices. To suggest a word the server sends the last few sentences of text, with the visitor's My words as hints, to a cloud language model. A session's conversation lives in server memory only until the page closes or ten minutes pass, the logs carry no speech or text, and history, My words and settings stay in the visitor's browser.

## Layout

| Path | What |
|---|---|
| `backend/` | FastAPI server: sessions and limits, the stall detector, the prediction pipeline, the predictors |
| `web/` | The app (Preact, TypeScript, Vite) and the browser acoustic engine |
| `edge/` | The Cloudflare Worker in front of the server at echo.liqianyan.com |
| `console/` | The engineering console from the hackathon, served at `/console` |
| `eval/`, `scripts/` | Evaluation harness, training, the replay recorder and the ONNX export |
| `extras/hardware/` | The DJI Mic 2S profiles and the GX10 and venue scripts, mounted with `ECHO_HARDWARE=on` |
| `docs/` | Architecture, protocol, evaluation, version history; `docs/hackmit-2026/` holds the hackathon material |

## Status and licence

Version 1.0, a public demonstration. MIT licence.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <img src=".github/assets/divider-light.svg" alt="Decorative wave divider" width="1200" height="40">
</picture>
</p>
