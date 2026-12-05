import { useEffect, useRef, useState } from "preact/hooks";
import { AcousticEngine } from "../engine/acoustic";
import { listMicrophones, startCapture, type Capture, type MicProblem } from "../engine/capture";
import { Driver } from "../engine/driver";
import { addHistory } from "../engine/history";
import { acousticModels } from "../engine/ort";
import { Connection, requestSession, type Ending } from "../engine/protocol";
import { liveListeningSupported, tokenize, WebSpeechTranscriber } from "../engine/transcriber";
import { Back, Keyboard, Mic, Pause, Play, Search, Stop } from "./icons";
import type { Settings } from "./settings";
import { useCards, type Outcome } from "./useCards";
import { endingText, refusalText } from "./words";
import { WordStage } from "./WordStage";

type Phase = "explain" | "starting" | "live" | "paused" | "ended";
type Mode = "voice" | "type";

const MIC_TEXT: Record<MicProblem, string> = {
  denied:
    "The browser has blocked the microphone for this page. Click the icon at the left of the address bar, allow the microphone, then start again. Typing works too.",
  missing: "Plug in a microphone, then start again. The browser’s list of microphones is empty. Typing works too.",
  unavailable: "Another app may be holding the microphone. Close it, then start again. Typing works too.",
};

const GUIDES: Record<Mode, { lead: string; line: string }[]> = {
  voice: [
    { lead: "Read this aloud, and stop before the last word.", line: "I made some toast in the …" },
    { lead: "Now try a hesitation. Say “um” where the word should be.", line: "We are flying to the biggest city in Japan, um …" },
  ],
  type: [
    { lead: "Type the start of a sentence, then press Help me find a word.", line: "I made some toast in the" },
    { lead: "Try one that describes the word instead.", line: "I need to call the man who fixes pipes" },
  ],
};

interface Live {
  mode: Mode;
  conn: Connection;
  driver: Driver;
  transcriber: WebSpeechTranscriber | null;
  capture: Capture | null;
  timer: number;
  keepalive: number;
  minutes: number;
}

export function Listen({ settings, onSettings, onHome, onHistory }: {
  settings: Settings;
  onSettings(p: Partial<Settings>): void;
  onHome(): void;
  onHistory(): void;
}) {
  const voiceOk = liveListeningSupported();
  const [mode, setMode] = useState<Mode>(voiceOk ? "voice" : "type");
  const [phase, setPhase] = useState<Phase>("explain");
  const [notice, setNotice] = useState("");
  const [said, setSaid] = useState<string[]>([]);
  const [interim, setInterim] = useState<string[]>([]);
  const [showSaid, setShowSaid] = useState(false);
  const [level, setLevel] = useState(0);
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [guide, setGuide] = useState(0);
  const [draft, setDraft] = useState("");
  const [found, setFound] = useState(0);
  const sentWords = useRef<string[]>([]);
  const live = useRef<Live | null>(null);
  const t0 = useRef(0);
  const now = () => performance.now() - t0.current;
  const record = (o: Outcome) => {
    addHistory({ word: o.word, outcome: o.found ? "found" : "none", sentence: o.sentence, at: Date.now() });
    if (o.found) {
      setFound((n) => n + 1);
      // A confirmed word finishes the sentence on the server; typing starts afresh.
      sentWords.current = [];
      setDraft("");
    }
  };
  const c = useCards({ ...settings, now, onOutcome: record });

  useEffect(() => () => teardown("closed"), []);
  useEffect(() => {
    if (c.cards.current && c.cards.current.id > guide) setGuide(c.cards.current.id);
  }, [c.cards.current?.id]);

  function stopInput(l: Live): void {
    l.transcriber?.stop();
    l.capture?.stop();
    l.capture = null;
    if (l.mode === "voice") l.driver.endTurn();
    setInterim([]);
    setLevel(0);
  }

  function teardown(ending: Ending): void {
    const l = live.current;
    if (!l) return;
    live.current = null;
    stopInput(l);
    window.clearInterval(l.timer);
    window.clearInterval(l.keepalive);
    l.conn.close();
    if (ending !== "closed") setNotice(endingText(ending, l.minutes));
    setPhase("ended");
  }

  async function beginVoice(l: Live): Promise<boolean> {
    let engine: AcousticEngine | null = null;
    try {
      engine = new AcousticEngine(await acousticModels());
    } catch {
      engine = null; // the transcript's pause and phrase triggers still work
    }
    let queue = Promise.resolve();
    // The detector counts audio from its first frame; words count from t0.
    let audioOffset = -1;
    const cap = await startCapture({
      deviceId: settings.microphone || undefined,
      onFrame(pcm, peak) {
        setLevel(peak);
        if (audioOffset < 0) audioOffset = Math.max(0, Math.round(now()) - 100);
        if (!engine || c.speaking()) return; // Echo must not hear its own voice
        queue = queue.then(async () => {
          for (const ev of await engine!.feed(pcm)) l.driver.acoustic({ ...ev, at_ms: ev.at_ms + audioOffset });
        });
      },
    });
    if (typeof cap === "string") {
      setNotice(MIC_TEXT[cap]);
      return false;
    }
    l.capture = cap;
    listMicrophones().then(setMics, () => setMics([]));
    l.transcriber = new WebSpeechTranscriber();
    l.transcriber.start(now, {
      onWord(text, start, end) {
        l.driver.word(text, start, end);
        setSaid((s) => [...s, text].slice(-60));
      },
      onInterim: setInterim,
      onProblem(p) {
        if (p === "denied") {
          setNotice(MIC_TEXT.denied);
          teardown("closed");
        } else if (p === "network") {
          setNotice("Speech recognition lost touch with the browser’s speech service. Echo keeps trying, and typing works meanwhile.");
        }
      },
    });
    return true;
  }

  async function start(chosen: Mode): Promise<void> {
    setMode(chosen);
    setNotice("");
    setPhase("starting");
    const ticket = await requestSession("live");
    if (typeof ticket === "string") {
      setNotice(refusalText(ticket, "live"));
      setPhase("explain");
      return;
    }
    t0.current = performance.now();
    c.reset();
    setSaid([]);
    setGuide(0);
    setDraft("");
    sentWords.current = [];
    const conn = Connection.open(ticket.token, {
      onMessage(msg) {
        if (msg.type === "prediction") c.receive(msg);
        else if (msg.type === "budget_exhausted") teardown("budget");
        else if (msg.type === "need_words") setNotice("Say or type a few words of the sentence first, then ask again.");
      },
      onEnd: (e) => teardown(e),
    });
    const driver = new Driver(conn);
    c.driver.current = driver;
    const l: Live = {
      mode: chosen,
      conn,
      driver,
      transcriber: null,
      capture: null,
      // Typed sentences arrive whole, so only speech needs the pause clock.
      timer: chosen === "voice" ? window.setInterval(() => driver.tick(now()), 250) : 0,
      keepalive: 0,
      minutes: Math.round(ticket.session_max_s / 60),
    };
    live.current = l;
    if (chosen === "type" || (await beginVoice(l))) {
      if (chosen === "type") l.keepalive = window.setInterval(() => conn.send({ type: "ping" }), 30_000);
      setPhase("live");
    } else {
      live.current = null;
      window.clearInterval(l.timer);
      conn.close();
      setPhase("explain");
    }
  }

  async function pause(): Promise<void> {
    const l = live.current;
    if (!l) return;
    if (phase === "live") {
      stopInput(l);
      // A paused session stays open: a ping every 30 s resets the server's idle timer.
      l.keepalive = window.setInterval(() => l.conn.send({ type: "ping" }), 30_000);
      setPhase("paused");
    } else if (await beginVoice(l)) {
      window.clearInterval(l.keepalive);
      setPhase("live");
    }
  }

  /** Send what is typed (new words only, or the whole sentence if it was
   * edited), then ask for the word. */
  function helpMe(): void {
    const l = live.current;
    if (!l) return;
    setNotice("");
    const words = tokenize(draft);
    if (l.mode === "type" && words.length) {
      const prev = sentWords.current;
      const extends_ = prev.every((w, i) => words[i] === w);
      if (!extends_) l.driver.endTurn();
      const fresh = extends_ ? words.slice(prev.length) : words;
      l.driver.typed(fresh, now());
      sentWords.current = words;
      setSaid(words);
    }
    l.driver.help();
  }

  if (phase === "explain" || phase === "starting" || (phase === "ended" && !live.current && !c.cards.current)) {
    return (
      <main class="page listen" id="main">
        <BackLink onHome={onHome} />
        <h1>Before Echo listens</h1>
        <div class="explain">
          {voiceOk ? (
            <p>
              With your voice, the browser turns speech into text with its own speech service: Chrome sends the audio
              to Google, and Edge sends it to Microsoft. Echo listens for “um”, “uh” and held sounds with a small model
              that runs on this computer, and only what it notices leaves the computer.
            </p>
          ) : (
            <p>
              Speaking to Echo needs Chrome or Edge on a computer for now. In this browser you can type the start of a
              sentence instead, and Echo finds the word the same way.
            </p>
          )}
          <p>
            To suggest a word, Echo’s server sends the last few sentences of text to Google’s Gemini model. The
            conversation lasts only as long as the session: it is deleted when you close the page, and a session lasts
            at most ten minutes. The words you look for are kept on this device, in “Words I looked for”.
          </p>
        </div>
        {notice ? (
          <p class="notice" role="alert">
            {notice}
          </p>
        ) : null}
        <div class="actions">
          {voiceOk ? (
            <button type="button" class="btn btn-primary btn-big" onClick={() => void start("voice")} disabled={phase === "starting"}>
              <Mic /> <span>{phase === "starting" && mode === "voice" ? "Asking for the microphone" : "Start listening"}</span>
            </button>
          ) : null}
          <button
            type="button"
            class={`btn btn-big ${voiceOk ? "btn-quiet" : "btn-primary"}`}
            onClick={() => void start("type")}
            disabled={phase === "starting"}
          >
            <Keyboard /> <span>{phase === "starting" && mode === "type" ? "Starting" : "Type instead"}</span>
          </button>
          <button type="button" class="btn btn-quiet" onClick={onHome}>
            <Back /> <span>Back to the examples</span>
          </button>
        </div>
        {voiceOk ? (
          <p class="fine">The browser will ask for the microphone next. Echo uses it only while this page is open and listening.</p>
        ) : null}
      </main>
    );
  }

  const g = GUIDES[mode][guide];
  const ended = phase === "ended";
  const typing = mode === "type";
  return (
    <main class="page listening" id="main">
      <div class="status-bar">
        <h1 class={`status status-${phase}`} aria-live="polite">
          <span class="status-dot" aria-hidden="true" style={{ "--level": Math.min(1, level * 4).toFixed(2) }} />
          {ended ? "Stopped" : typing ? "Ready for your sentence" : phase === "live" ? "Listening" : "Paused"}
        </h1>
        {!typing ? (
          <label class="toggle">
            <input type="checkbox" checked={showSaid} onChange={(e) => setShowSaid((e.target as HTMLInputElement).checked)} />
            <span>Show what I said</span>
          </label>
        ) : null}
      </div>

      {g && !ended ? (
        <div class="guide">
          <p class="guide-lead">{g.lead}</p>
          <p class="guide-line">{g.line}</p>
        </div>
      ) : null}

      {notice ? (
        <p class="notice" role="alert">
          {notice}
        </p>
      ) : null}

      {typing && !ended ? (
        <form
          class="typed"
          onSubmit={(e) => {
            e.preventDefault();
            helpMe();
          }}
        >
          <label class="field">
            <span>Your sentence so far</span>
            <input
              type="text"
              value={draft}
              autoComplete="off"
              maxLength={300}
              placeholder="I made some toast in the"
              onInput={(e) => setDraft((e.target as HTMLInputElement).value)}
            />
          </label>
        </form>
      ) : null}

      {showSaid && !typing ? (
        <p class="transcript">
          {said.length || interim.length ? (
            <>
              {said.join(" ")} <span class="interim">{interim.join(" ")}</span>
            </>
          ) : (
            <span class="interim">Your words will appear here as Echo hears them.</span>
          )}
        </p>
      ) : null}

      <WordStage
        cards={c.cards}
        waitingLabel={
          ended
            ? "Echo has stopped listening."
            : typing
              ? "The word will appear here when you ask for it."
              : phase === "paused"
                ? "Paused. Press Listen again to carry on."
                : "The word will appear here when you get stuck."
        }
        onHear={c.hear}
        onYes={c.yes}
        onNo={c.no}
        onChoose={c.choose}
      />

      <div class="thumb-bar">
        {ended ? (
          <>
            <button type="button" class="btn btn-primary btn-big" onClick={() => void start(mode)}>
              {typing ? <Keyboard /> : <Mic />} <span>Start again</span>
            </button>
            <button type="button" class="btn btn-quiet" onClick={onHome}>
              <Back /> <span>Back to the examples</span>
            </button>
          </>
        ) : (
          <>
            <button type="button" class="btn btn-primary btn-big" onClick={helpMe} disabled={phase === "paused"}>
              <Search /> <span>Help me find a word</span>
            </button>
            {!typing ? (
              <button type="button" class="btn btn-quiet btn-big" onClick={() => void pause()}>
                {phase === "live" ? <Pause /> : <Play />} <span>{phase === "live" ? "Pause" : "Listen again"}</span>
              </button>
            ) : null}
            <button type="button" class="btn btn-quiet btn-big" onClick={() => teardown("closed")}>
              <Stop /> <span>Stop</span>
            </button>
          </>
        )}
      </div>

      {found > 0 ? (
        <p class="fine">
          {found === 1 ? "One word" : `${found} words`} saved to{" "}
          <a
            href="/history"
            onClick={(e) => {
              e.preventDefault();
              onHistory();
            }}
          >
            Words I looked for
          </a>
          .
        </p>
      ) : null}

      {mics.length > 1 && !typing ? (
        <label class="field">
          <span>Microphone</span>
          <select
            value={settings.microphone}
            onChange={(e) => onSettings({ microphone: (e.target as HTMLSelectElement).value })}
          >
            <option value="">The computer’s default</option>
            {mics.map((m, i) => (
              <option key={m.deviceId} value={m.deviceId}>
                {m.label || `Microphone ${i + 1}`}
              </option>
            ))}
          </select>
          <span class="fine">A new choice takes effect after Pause and Listen again.</span>
        </label>
      ) : null}
    </main>
  );
}

function BackLink({ onHome }: { onHome(): void }) {
  return (
    <a
      href="/"
      class="back"
      onClick={(e) => {
        e.preventDefault();
        onHome();
      }}
    >
      <Back size={20} /> <span>Echo</span>
    </a>
  );
}
