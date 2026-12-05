import { useEffect, useRef, useState } from "preact/hooks";
import { AcousticEngine } from "../engine/acoustic";
import { listMicrophones, startCapture, type Capture, type MicProblem } from "../engine/capture";
import { Driver } from "../engine/driver";
import { acousticModels } from "../engine/ort";
import { Connection, requestSession, type Ending } from "../engine/protocol";
import { liveListeningSupported, WebSpeechTranscriber } from "../engine/transcriber";
import { Back, Mic, Pause, Play, Stop } from "./icons";
import type { Settings } from "./settings";
import { useCards } from "./useCards";
import { endingText, refusalText } from "./words";
import { WordStage } from "./WordStage";

type Phase = "explain" | "starting" | "live" | "paused" | "ended";

const MIC_TEXT: Record<MicProblem, string> = {
  denied:
    "The browser has blocked the microphone for this page. Click the icon at the left of the address bar, allow the microphone, then start again.",
  missing: "Plug in a microphone, then start again. The browser's list of microphones is empty.",
  unavailable: "Another app may be holding the microphone. Close it, then start again.",
};

const GUIDES = [
  { lead: "Read this aloud, and stop before the last word.", line: "I made some toast in the …" },
  { lead: "Now try a hesitation. Say “um” where the word should be.", line: "We are flying to the biggest city in Japan, um …" },
];

interface Live {
  conn: Connection;
  driver: Driver;
  transcriber: WebSpeechTranscriber;
  capture: Capture | null;
  timer: number;
  keepalive: number;
  minutes: number;
}

export function Listen({ settings, onSettings, onHome }: {
  settings: Settings;
  onSettings(p: Partial<Settings>): void;
  onHome(): void;
}) {
  const supported = liveListeningSupported();
  const [phase, setPhase] = useState<Phase>("explain");
  const [notice, setNotice] = useState("");
  const [said, setSaid] = useState<string[]>([]);
  const [interim, setInterim] = useState<string[]>([]);
  const [showSaid, setShowSaid] = useState(false);
  const [level, setLevel] = useState(0);
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [guide, setGuide] = useState(0);
  const live = useRef<Live | null>(null);
  const t0 = useRef(0);
  const now = () => performance.now() - t0.current;
  const c = useCards({ ...settings, now });

  useEffect(() => () => teardown("closed"), []);
  useEffect(() => {
    if (c.cards.current && guide < GUIDES.length + 1 && c.cards.current.id > guide) setGuide(c.cards.current.id);
  }, [c.cards.current?.id]);

  function stopInput(l: Live): void {
    l.transcriber.stop();
    l.capture?.stop();
    l.capture = null;
    l.driver.endTurn();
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

  async function beginInput(l: Live): Promise<boolean> {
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
          setNotice("Speech recognition lost touch with the browser's speech service. Echo keeps trying.");
        }
      },
    });
    return true;
  }

  async function start(): Promise<void> {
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
    const conn = Connection.open(ticket.token, {
      onMessage(msg) {
        if (msg.type === "prediction") c.receive(msg);
        else if (msg.type === "budget_exhausted") teardown("budget");
      },
      onEnd: (e) => teardown(e),
    });
    const driver = new Driver(conn);
    c.driver.current = driver;
    const l: Live = {
      conn,
      driver,
      transcriber: new WebSpeechTranscriber(),
      capture: null,
      timer: window.setInterval(() => driver.tick(now()), 250),
      keepalive: 0,
      minutes: Math.round(ticket.session_max_s / 60),
    };
    live.current = l;
    if (await beginInput(l)) setPhase("live");
    else {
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
    } else if (await beginInput(l)) {
      window.clearInterval(l.keepalive);
      setPhase("live");
    }
  }

  if (!supported) {
    return (
      <main class="page listen" id="main">
        <BackLink onHome={onHome} />
        <h1>Live listening needs Chrome or Edge on a computer for now.</h1>
        <p class="lede">
          Echo turns speech into text with the speech recognition built into Chrome and Edge. The four recorded examples
          work in this browser, and they run the same detector and the same word model.
        </p>
        <div class="actions">
          <button type="button" class="btn btn-primary btn-big" onClick={onHome}>
            <Play /> <span>Watch the recorded examples</span>
          </button>
        </div>
      </main>
    );
  }

  if (phase === "explain" || phase === "starting" || (phase === "ended" && !live.current && !c.cards.current)) {
    return (
      <main class="page listen" id="main">
        <BackLink onHome={onHome} />
        <h1>Before Echo listens</h1>
        <div class="explain">
          <p>
            Your browser turns your speech into text with its own speech service: Chrome sends the audio to Google, and
            Edge sends it to Microsoft.
          </p>
          <p>
            Echo listens for “um”, “uh” and held sounds with a small model that runs on this computer. Only what it
            notices leaves the computer.
          </p>
          <p>
            To suggest a word, Echo’s server sends the last few sentences of text to Google’s Gemini model. The
            conversation lasts only as long as the session: it is deleted when you close the page, and a session lasts
            at most ten minutes.
          </p>
        </div>
        {notice ? (
          <p class="notice" role="alert">
            {notice}
          </p>
        ) : null}
        <div class="actions">
          <button type="button" class="btn btn-primary btn-big" onClick={() => void start()} disabled={phase === "starting"}>
            <Mic /> <span>{phase === "starting" ? "Asking for the microphone" : "Start listening"}</span>
          </button>
          <button type="button" class="btn btn-quiet" onClick={onHome}>
            <Back /> <span>Back to the examples</span>
          </button>
        </div>
        <p class="fine">The browser will ask for the microphone next. Echo uses it only while this page is open and listening.</p>
      </main>
    );
  }

  const g = GUIDES[guide];
  const ended = phase === "ended";
  return (
    <main class="page listening" id="main">
      <div class="status-bar">
        <h1 class={`status status-${phase}`} aria-live="polite">
          <span class="status-dot" aria-hidden="true" style={{ "--level": Math.min(1, level * 4).toFixed(2) }} />
          {phase === "live" ? "Listening" : phase === "paused" ? "Paused" : "Stopped"}
        </h1>
        <label class="toggle">
          <input type="checkbox" checked={showSaid} onChange={(e) => setShowSaid((e.target as HTMLInputElement).checked)} />
          <span>Show what I said</span>
        </label>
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

      {showSaid ? (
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
          ended ? "Echo has stopped listening." : phase === "paused" ? "Paused. Press Listen again to carry on." : "The word will appear here when you get stuck."
        }
        onHear={c.hear}
        onYes={c.yes}
        onNo={c.no}
        onChoose={c.choose}
      />

      <div class="thumb-bar">
        {ended ? (
          <>
            <button type="button" class="btn btn-primary btn-big" onClick={() => void start()}>
              <Mic /> <span>Start again</span>
            </button>
            <button type="button" class="btn btn-quiet" onClick={onHome}>
              <Back /> <span>Back to the examples</span>
            </button>
          </>
        ) : (
          <>
            <button type="button" class="btn btn-quiet btn-big" onClick={() => void pause()}>
              {phase === "live" ? <Pause /> : <Play />} <span>{phase === "live" ? "Pause" : "Listen again"}</span>
            </button>
            <button type="button" class="btn btn-quiet btn-big" onClick={() => teardown("closed")}>
              <Stop /> <span>Stop</span>
            </button>
          </>
        )}
      </div>

      {mics.length > 1 ? (
        <label class="field">
          <span>Microphone</span>
          <select
            value={settings.microphone}
            onChange={(e) => onSettings({ microphone: (e.target as HTMLSelectElement).value })}
          >
            <option value="">The computer's default</option>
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
