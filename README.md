<p align="center">
<a href="https://echo.liqianyan.com">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
  <img src="docs/media/banner-light.svg" alt="Echo, a word-finding aid built for aphasia. The speaker says “I made some toast in the” and stops; Echo shows the word toaster." width="1200">
</picture>
</a>
</p>

<p align="center">
  <a href="https://echo.liqianyan.com"><img src="https://img.shields.io/badge/open%20the%20app-echo.liqianyan.com-ffd84d?style=flat-square&labelColor=14181d" alt="Open the app at echo.liqianyan.com"></a>
  <a href="https://github.com/ericyan534-dev/echo/actions/workflows/ci.yml"><img src="https://github.com/ericyan534-dev/echo/actions/workflows/ci.yml/badge.svg?branch=v1" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-14181d?style=flat-square" alt="MIT licence"></a>
</p>

Echo listens while you talk, notices when you get stuck on a word, and shows the word it thinks you mean on a large card you can tap to hear. It runs in the browser at **[echo.liqianyan.com](https://echo.liqianyan.com)**, on a phone or a computer, with no account.

<p align="center">
<a href="https://echo.liqianyan.com"><img src="docs/media/stall-to-card.gif" alt="The Family example in Echo: the sentence “I am going to visit Priya in” appears word by word, Echo marks a hesitation, and a card with the word Boston lands." width="800"></a>
<br><sub>One of the four recorded examples in How it works. The voice is synthesized; the word is what the live model answered for this clip.</sub>
</p>

## The moment it's for

Someone is telling you about the holidays. Earlier they mentioned that their daughter Priya moved to Boston. Now they say "I'm going to visit Priya in… uh…" and the name won't come.

Echo hears the "uh" on the device, reads the sentence so far and the conversation before it, and puts **Boston** on a card a second or two later. Tapping the card says the word aloud. "Yes, that's it" closes the search, and "No, try again" brings the next guess.

## Why I built this

People with aphasia often know exactly the word they want and still can't reach it in the middle of a sentence. Most of the help that exists asks them to stop and point at a board or type. I wanted to see whether the computer could notice the stall itself, from the pause, the "um", or a description like "the thing you put bread in", and offer the word fast enough that the sentence carries on. I built the first version at HackMIT 2026 and have kept working on it since, turning a demo console into an app a person can open on their own phone.

## What the app does

Echo opens on **Listen**. Start listening, or type the start of a sentence, and a card appears when you stall; "Help me find a word" asks at any moment. The heading says what is happening ("Listening", "Is this your word?", "Found it"), and on a phone the card with Yes and No always comes first. A new card can show just the first sound ("Pr…") until you tap it, the whole word, or the word spoken aloud. Once you say yes, "Say my sentence" reads the finished sentence out, "Show the other person" fills the whole screen with it (and turns it round for someone sitting opposite), and a wrong Yes can be undone for a few seconds. Your first four phrases and your card sit on Listen too, so nothing means leaving the conversation. On a first visit, a small set-up panel offers to add the names you use, fill in your card and choose the text size; it never stands in the way and doesn't come back.

**Phrases** holds the things you say every day in groups (Quick, Needs, Feelings, People, Out and about, and any you add), each spoken with one tap and kept in the order you choose, with a field to type anything and have it said. "Show my card" fills the screen with your name, what you want people to know, and who to call, for someone you have just met. **My words** keeps the names and things you reach for most, sorted into people, places, food and drink, medicines and other, with search; they go to the word model as hints. Any word or phrase can have a photo, which appears on the card when Echo offers that word, and a recording in a familiar voice that plays when it is tapped. Photos and recordings stay in the browser and in your backup file and are never uploaded. **History** lists every word Echo offered with a Yes or No mark, picks out the words to practise with the sentence, the first sound and the spoken word as cues, records which cue was on screen when you said it, and prints or saves as a CSV for a speech-language pathologist. **Settings** covers text size, colours, which hand the buttons sit under, the voice, the microphone, the pause length, which cues practice offers, a lock so a family member's set-up can't be changed by accident, and one backup file (up to 25 MB, photos and recordings included) that restores on another device. **How it works** has the four recorded examples.

Page visits are counted with Cloudflare Web Analytics, without cookies. Nothing you say or type, and none of your lists, photos or recordings, is part of it.

## How a word gets to the card

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/how-it-works-dark.svg">
  <img src="docs/media/how-it-works-light.svg" alt="How Echo gets from speech to a word card: the microphone feeds speech to text and an on-device stall listener; their words and events, or a Help request, reach the server's stall detector; the word model, started at pause onset with the conversation and My words as hints, returns the word card, and Yes or No goes into the history on the device." width="1000">
</picture>
</p>

Speech recognisers tidy away exactly the sounds Echo needs. Chrome's recogniser drops "um" and "uh", and transcripts shorten a held "theeee" to "the". So Echo listens to the raw audio as well as the words. In the browser, Silero VAD, a 136,000-parameter filler classifier (FillerNet) and a held-sound rule run through ONNX Runtime Web on every 100 ms of audio, and of the audio, only the events they notice leave the device. In Chrome and Edge on a computer the browser's own recogniser supplies the words; everywhere else the voice detector cuts speech into short segments and the server transcribes them verbatim, keeping the fillers.

The server's stall detector (`backend/stall_detector.py`) fires on a pause longer than your threshold, a filler, or a hedge such as "what's it called". When you go quiet for 700 ms mid-sentence it already starts one request to the word model, so by the time the pause counts as a stall the word is usually there. Each visitor gets their own session, created when the page opens its socket and deleted when it closes.

## Numbers

| What was measured | Result | Where it comes from |
|---|---|---|
| Fillers caught in a synthetic conversation with 39 embedded stalls | 36 of 39, a median 540 ms before a transcript-only pause trigger | `docs/EVAL.md` §6 |
| Intended word, 60 hand-written stalled sentences | first guess 54 of 60, top three 58 of 60, 698 ms median | `eval/results/prediction_eval_gemini35flashlite.json` |
| Model calls in a minute of fluent speech | 8 to 11 with the pause-onset request, down from 22 to 32 | `eval/run_prefetch_rate.py` |
| Intended word in top three on recorded aphasic speech (APROCSA, six speakers, n = 51) | 3 of 51, level with a word-frequency baseline | `docs/EVAL.md` §16 |

The last row is the one I'm working on: in conversation the stalled sentence often doesn't contain enough to guess from, which is why My words and the earlier conversation matter so much.

## Run it yourself

You need Python 3 (I use 3.13) and Node 22.

```sh
git clone https://github.com/ericyan534-dev/echo && cd echo
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
(cd web && npm ci && npm run build)
PREDICTOR_PROVIDER=mock uvicorn backend.app:create_app --factory --port 4530
```

Open http://127.0.0.1:4530. The mock predictor answers from a small built-in table, so "I made some toast in the" gives toaster without any key, and the recorded examples play as they do online. For real suggestions, copy `.env.example` to `.env`, set `GEMINI_API_KEY`, and start the server without `PREDICTOR_PROVIDER=mock`.

The tests:

```sh
pip install -r requirements-dev.txt
pytest
(cd web && npm test)
```

The web tests replay the four example clips through the browser detector and check it against the Python one, so they need `ffmpeg` on the path.

## What's in this repository

| Path | What it holds |
|---|---|
| `backend/` | The FastAPI server: sessions and limits, the stall detector, the prediction pipeline, server transcription |
| `web/` | The app (Preact, TypeScript, Vite) and the in-browser detector |
| `edge/` | The Cloudflare Worker that serves the app and guards the API at echo.liqianyan.com |
| `eval/` | The evaluation harness behind `docs/EVAL.md` |
| `scripts/` | Model training, the ONNX export, and the tools that make and record the example clips |
| `console/` | The engineering console from HackMIT, served at `/console/` |
| `extras/hardware/` | The DJI Mic 2S profile and the offline GX10 set-up from the hackathon, mounted with `ECHO_HARDWARE=on` |
| `docs/` | Architecture, the socket protocol, the evaluation report, and `docs/hackmit-2026/` with the original submission |

## What's next

- Trying Echo with a speech-language pathologist and the people they work with, so the next numbers come from real conversations.
- Prediction that uses the topic of the conversation, aimed at the APROCSA result above.

## Licence

MIT. Built at HackMIT 2026 by Liqian (Eric) Yan.
