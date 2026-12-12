import { useEffect, useRef, useState } from "preact/hooks";
import { AcousticEngine } from "../engine/acoustic";
import { listMicrophones, startCapture, type Capture, type MicProblem } from "../engine/capture";
import { Driver } from "../engine/driver";
import { addHistory, readHistory } from "../engine/history";
import { addMyWord, hasMyWord, hintsOf, readMyWords, saveMyWords } from "../engine/mywords";
import { acousticModels } from "../engine/ort";
import { Connection, fetchStatus, requestSession, type Ending } from "../engine/protocol";
import { liveListeningSupported, ServerTranscriber, tokenize, WebSpeechTranscriber } from "../engine/transcriber";
import type { Route } from "../app";
import { micChoices } from "../engine/devices";
import { keptSentence, listenHeading } from "../engine/listenstatus";
import { Eye, IdCard, Keyboard, Mic, Pause, Play, Plus, Search, Speaker, Stop, Undo } from "./icons";
import { cardShown, readCard } from "../engine/phrases";
import { QuickPhrases } from "./QuickPhrases";
import { offerSetup } from "../engine/setup";
import { Setup } from "./Setup";
import { showFullScreen } from "./showStore";
import { tint } from "./WordStage";
import type { Settings } from "./settings";
import { useCards, type Outcome } from "./useCards";
import { endingText, refusalText } from "./words";
import { speak } from "./speak";
import { WordStage } from "./WordStage";

type Phase = "explain" | "starting" | "live" | "paused" | "ended";
type Mode = "voice" | "type";

const MIC_TEXT: Record<MicProblem, string> = {
  denied:
    "The browser has blocked the microphone for this page. Allow the microphone in the browser’s settings for this site, then start again. Typing works too.",
  missing: "Plug in a microphone, then start again. The browser’s list of microphones is empty. Typing works too.",
  unavailable: "Another app may be holding the microphone. Close it, then start again. Typing works too.",
};


/** Which recognizer turns speech into text in this browser. */
type Recognizer = "browser" | "server" | "none";

interface Live {
  mode: Mode;
  conn: Connection;
  driver: Driver;
  transcriber: WebSpeechTranscriber | ServerTranscriber | null;
  wake: WakeLockSentinel | null;
  capture: Capture | null;
  timer: number;
  keepalive: number;
  minutes: number;
}

export function Listen({ settings, onSettings, onGo }: {
  settings: Settings;
  onSettings(p: Partial<Settings>): void;
  onGo(r: Route): void;
}) {
  const [recognizer, setRecognizer] = useState<Recognizer>(liveListeningSupported() ? "browser" : "none");
  const voiceOk = recognizer !== "none";
  const [mode, setMode] = useState<Mode>("voice");
  const [phase, setPhase] = useState<Phase>("explain");
  const [ending, setEnding] = useState<Ending | null>(null);
  const [notice, setNotice] = useState("");
  const [said, setSaid] = useState<string[]>([]);
  const [interim, setInterim] = useState<string[]>([]);
  const [showSaid, setShowSaid] = useState(false);
  const [level, setLevel] = useState(0);
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [draft, setDraft] = useState("");
  const [found, setFound] = useState(0);
  const sentWords = useRef<string[]>([]);
  const live = useRef<Live | null>(null);
  const mounted = useRef(true);
  const t0 = useRef(0);
  const now = () => performance.now() - t0.current;
  const [finished, setFinished] = useState("");
  const [lastWord, setLastWord] = useState("");
  const [mine, setMine] = useState(readMyWords);
  // Offered once, to someone with nothing set up yet; never in the way of Listen.
  const [setup, setSetup] = useState(() => !settings.locked && offerSetup());
  // A Yes can be taken back for a few seconds.
  const [canUndo, setCanUndo] = useState(false);
  // After a Yes the found word comes first: the quick row waits until the
  // person has said or shown the sentence.
  const [dealt, setDealt] = useState(true);
  const undoTimer = useRef(0);
  // The last few words the person confirmed, to hear again from the start screen.
  const recent = [...new Set(readHistory().filter((e) => e.outcome === "found").map((e) => e.word))].slice(0, 8);
  const record = (o: Outcome) => {
    addHistory({ word: o.word, outcome: o.outcome, sentence: o.sentence, at: Date.now() });
    if (o.outcome === "found") {
      // The sentence as the person meant it, ready to be said aloud.
      setFinished(`${o.sentence} ${o.word}`.trim());
      setLastWord(o.word);
      setFound((n) => n + 1);
      setCanUndo(true);
      setDealt(false);
      clearTimeout(undoTimer.current);
      undoTimer.current = window.setTimeout(() => setCanUndo(false), 8000);
      // A confirmed word finishes the sentence on the server; typing starts afresh.
      sentWords.current = [];
      setDraft("");
    }
  };
  const c = useCards({ ...settings, now, onOutcome: record });

  function undoYes(): void {
    const card = c.cards.current;
    if (!card || card.status !== "yes") return;
    clearTimeout(undoTimer.current);
    setCanUndo(false);
    c.undo();
    setDealt(true);
    setFinished("");
    setLastWord("");
    setFound((n) => Math.max(0, n - 1));
    // The sentence is unfinished again, as it was before the Yes.
    if (mode === "type") {
      setDraft(card.fragment);
      sentWords.current = tokenize(card.fragment);
    }
  }

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; teardown("closed"); };
  }, []);
  // A new card is the thing to answer: if its Yes and No are not both in
  // view above the tab bar, bring the heading to the top of the screen.
  const cardId = c.cards.current?.status === "open" ? c.cards.current.id : null;
  useEffect(() => {
    if (cardId === null) return;
    // A new question: the last sentence's actions (and its Undo) are done with.
    setFinished("");
    setLastWord("");
    setCanUndo(false);
    setDealt(true);
    clearTimeout(undoTimer.current);
    const answer = document.querySelector(".answer");
    const head = document.querySelector<HTMLElement>(".status-bar");
    if (!answer || !head) return;
    const nav = document.querySelector(".app-nav");
    const navTop = nav && getComputedStyle(nav).position === "fixed" ? nav.getBoundingClientRect().top : innerHeight;
    const r = answer.getBoundingClientRect();
    if (head.getBoundingClientRect().top < 0 || r.bottom > navTop) {
      const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
      scrollTo({ top: scrollY + head.getBoundingClientRect().top - 12, behavior: smooth ? "smooth" : "auto" });
    }
  }, [cardId]);
  useEffect(() => {
    // Browsers without speech recognition listen through the server when it offers transcription.
    if (recognizer !== "none") return;
    void fetchStatus().then((st) => {
      if (st?.transcription) setRecognizer("server");
      else setMode("type");
    });
  }, []);

  function stopInput(l: Live): void {
    l.transcriber?.stop();
    l.transcriber = null;
    l.capture?.stop();
    l.capture = null;
    void l.wake?.release().catch(() => {});
    l.wake = null;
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
    setEnding(ending);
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
    const server = recognizer === "server" && engine
      ? new ServerTranscriber((start, pcm) => l.driver.segment(start, pcm))
      : null;
    const cap = await startCapture({
      deviceId: settings.microphone || undefined,
      onFrame(pcm, peak) {
        setLevel(peak);
        if (audioOffset < 0) audioOffset = Math.max(0, Math.round(now()) - 100);
        if (!engine || c.speaking()) return; // Echo must not hear its own voice
        const endMs = Math.round(now());
        queue = queue.then(async () => {
          for (const ev of await engine!.feed(pcm)) l.driver.acoustic({ ...ev, at_ms: ev.at_ms + audioOffset });
          server?.feed(pcm, engine!.speechProb, endMs);
        });
      },
    });
    if (typeof cap === "string") {
      setNotice(MIC_TEXT[cap]);
      return false;
    }
    if (!mounted.current || live.current !== l) { cap.stop(); return false; }
    l.capture = cap;
    listMicrophones().then(setMics, () => setMics([]));
    try {
      l.wake = (await navigator.wakeLock?.request("screen")) ?? null; // keep the screen on while listening
    } catch {
      l.wake = null;
    }
    if (recognizer === "server" && !server) {
      setNotice("The voice detector failed to load, so listening is off in this browser. Typing works.");
      return false;
    }
    l.transcriber = server ?? new WebSpeechTranscriber();
    l.transcriber.start(now, {
      onWord(text, start, end) {
        // The server already has the words it transcribed; only the browser's own recognizer sends them.
        if (!(l.transcriber instanceof ServerTranscriber)) l.driver.word(text, start, end);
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

  /** Start a session. `resume` is a sentence kept from a session that ended
   * without the person asking; the new session receives it first. */
  async function start(chosen: Mode, resume = ""): Promise<void> {
    setMode(chosen);
    setEnding(null);
    setNotice("");
    setPhase("starting");
    if (chosen === "voice") {
      // Ask for the microphone first, so a refusal is said at once and no session is spent.
      const probe = await startCapture({ deviceId: settings.microphone || undefined, onFrame() {} });
      if (typeof probe === "string") {
        setNotice(MIC_TEXT[probe]);
        setPhase("explain");
        return;
      }
      probe.stop();
      if (!mounted.current) return;
    }
    const ticket = await requestSession("live");
    if (!mounted.current) return;
    if (typeof ticket === "string") {
      setNotice(refusalText(ticket, "live"));
      setPhase("explain");
      return;
    }
    t0.current = performance.now();
    c.reset();
    const carried = tokenize(resume);
    setSaid(carried);
    setDraft(chosen === "type" ? resume : "");
    sentWords.current = chosen === "type" ? carried : [];
    const conn = Connection.open(ticket.token, {
      onMessage(msg) {
        if (msg.type === "prediction") c.receive(msg);
        else if (msg.type === "transcript") {
          const l = live.current;
          if (l?.transcriber instanceof ServerTranscriber && msg.words.length) {
            l.transcriber.receive(msg.words, now());
            l.driver.serverWords(Math.round(l.transcriber.lastSpeechMs ?? now()));
          }
        } else if (msg.type === "transcript_limit")
          setNotice("This session has used its listening time. Stop and start again to carry on, or type.");
        else if (msg.type === "budget_exhausted") teardown("budget");
        else if (msg.type === "need_words") setNotice("Say or type a few words of the sentence first, then ask again.");
      },
      onEnd: (e) => teardown(e),
    });
    const driver = new Driver(conn);
    c.driver.current = driver;
    // My words go to this session as hints, and the pause threshold from Settings.
    driver.hints(hintsOf(readMyWords()).slice(0, 50));
    driver.tuning(settings.pauseMs);
    // The kept sentence goes to the new session before anything else.
    if (carried.length) driver.typed(carried, carried.length * 300);
    const l: Live = {
      mode: chosen,
      conn,
      driver,
      transcriber: null,
      wake: null,
      capture: null,
      // Typed sentences arrive whole, so only speech needs the pause clock.
      timer:
        chosen === "voice"
          ? window.setInterval(() => {
              const t = l.transcriber;
              driver.tick(now(), t instanceof ServerTranscriber ? t.lastSpeechMs : null);
            }, 250)
          : 0,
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

  const kept = phase === "ended" ? keptSentence(ending, mode === "type", draft, said) : "";
  if (phase === "explain" || phase === "starting" || (phase === "ended" && !live.current && !c.cards.current && !kept)) {
    const boardFirst = document.documentElement.dataset.journey === "explore";
    const phrases = <QuickPhrases rate={settings.voiceRate} onMore={() => onGo("/phrases")} showCard={false} />;
    return (
      <main class="page listen" id="main">
        {boardFirst && phrases}
        <header class="word-opening">
          <h1>{({
            foundry: "Find the word.", parallel: "Finish a sentence.", atlas: "Start with context.",
            studio: "Try a sentence.", letter: "What would you like to say?",
          } as Record<string, string>)[document.documentElement.dataset.edition || ""] || "Find a word."}</h1>
          {document.documentElement.dataset.edition === "letter" && <p>Type the part you remember. Echo suggests a word you can use or change.</p>}
        </header>
        {notice ? (
          <p class="notice" role="alert">
            {notice}
          </p>
        ) : null}
        <form class="typed first-sentence" onSubmit={async (event) => {
          event.preventDefault();
          if (!tokenize(draft).length) {
            setNotice("Type a few words of your sentence first.");
            return;
          }
          await start("type", draft);
          live.current?.driver.help();
        }}>
          <label class="field">
            <span>Type what you remember</span>
            <input type="text" value={draft} placeholder="I made toast in the…" maxLength={300}
              autoComplete="off" disabled={phase === "starting"}
              onInput={(event) => setDraft(event.currentTarget.value)} />
          </label>
        {["", "atlas", "studio"].includes(document.documentElement.dataset.edition || "") && (
          <div class="inline-example">
            <button type="button" class="example-link" onClick={() => {
              setDraft("I made some toast in the");
              setNotice("");
              document.querySelector<HTMLInputElement>(".first-sentence input")?.focus();
            }}>Try an example</button>
          </div>
        )}
          <div class="actions">
            <button class="btn btn-primary btn-big" type="submit" disabled={phase === "starting"}>
              <Search /><span>{phase === "starting" && mode === "type" ? "Connecting…" : "Find a word"}</span>
            </button>
            {voiceOk && <button type="button" class="btn btn-quiet" disabled={phase === "starting"}
              onClick={() => void start("voice")}>
              <Mic /><span>{phase === "starting" && mode === "voice" ? "Asking for the microphone…" : "Speak instead"}</span>
            </button>}
          </div>
        </form>
        {document.documentElement.dataset.edition === "parallel" && <aside class="sentence-example">
          <a href="/phrases" onClick={event => { event.preventDefault(); onGo("/phrases"); }}>Choose a ready-made phrase →</a>
        </aside>}
        {recent.length ? (
          <div class="recent recent-start">
            <h2 class="recent-title">Recent words</h2>
            <ul>
              {recent.map((w) => (
                <li key={w}>
                  <button type="button" class="recent-word" onClick={() => speak(w, settings.voiceRate)}>
                    <Speaker size={18} /> <span>{w}</span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <p class="fine privacy-line">
          {recognizer === "server"
            ? "Echo’s server transcribes your speech and sends your sentence to a word model."
            : recognizer === "browser"
              ? "Your browser transcribes speech. A model receives your sentence."
              : "Your sentence goes to a word model."}{" "}History stays on this device.{" "}
          <a
            href="/how"
            onClick={(e) => {
              e.preventDefault();
              onGo("/how");
            }}
          >
            How it works
          </a>
        </p>
        {!boardFirst && phrases}
        <div class="listen-tools">
          <button type="button" class="btn btn-quiet" onClick={() => showFullScreen(cardShown(readCard()))}>
            <IdCard /><span>Show my communication card</span>
          </button>
          {setup && <details><summary>Personalize Echo</summary>
            <Setup settings={settings} patch={onSettings} onEnd={() => setSetup(false)} />
          </details>}
        </div>
      </main>
    );
  }

  const ended = phase === "ended";
  const typing = mode === "type";
  const waiting = c.cards.current?.status === "open";
  return (
    <main class={`page listening${waiting ? " has-card" : ""}`} id="main">
      <div class="status-bar">
        <h1 class={`status status-${phase}`} aria-live="polite">
          <span class="status-dot" aria-hidden="true" style={{ "--level": Math.min(1, level * 4).toFixed(2) }} />
          {listenHeading(ended ? "ended" : phase === "paused" ? "paused" : "live", typing, c.cards.current, c.cards.asking)}
        </h1>
        {!typing ? (
          <label class="toggle">
            <input type="checkbox" checked={showSaid} onChange={(e) => setShowSaid((e.target as HTMLInputElement).checked)} />
            <span>Show what I said</span>
          </label>
        ) : null}
      </div>


      {notice ? (
        <p class="notice" role="alert">
          {notice}
        </p>
      ) : null}

      {typing && !ended && !finished ? (
        <form
          class="typed"
          onSubmit={(e) => {
            e.preventDefault();
            helpMe();
          }}
        >
          <label class="field">
            <span>Type what you remember</span>
            <input
              type="text"
              value={draft}
              autoComplete="off"
              maxLength={300}
              onInput={(e) => setDraft((e.target as HTMLInputElement).value)}
            />
          </label>
        </form>
      ) : null}

      {ended && kept ? (
        <div class="kept">
          <p class="recent-title" id="kept-title">Your sentence</p>
          <p class="transcript" aria-labelledby="kept-title">{kept}</p>
        </div>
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
        hint={settings.hint}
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

      {finished && !ended ? (
        <div class="sentence-done">
          <p class="sentence-text">{finished}</p>
          <div class="actions">
            <button type="button" class="btn btn-primary" onClick={() => { speak(finished, settings.voiceRate); setDealt(true); }}>
              <Speaker /> <span>Say my sentence</span>
            </button>
            <button
              type="button"
              class="btn btn-quiet"
              onClick={() => {
                setDealt(true);
                showFullScreen({ text: finished, lead: "", tint: lastWord ? tint(lastWord) : "thing" });
              }}
            >
              <Eye /> <span>Show the other person</span>
            </button>
            {lastWord && !settings.locked && !hasMyWord(mine, lastWord) ? (
              <button type="button" class="btn btn-quiet" onClick={() => {
                const next = addMyWord(mine, lastWord, "", /^[A-Z]/.test(lastWord) ? "person" : "other");
                setMine(next);
                saveMyWords(next);
              }}>
                <Plus /> <span>Add “{lastWord}” to My words</span>
              </button>
            ) : null}
            {canUndo ? (
              <button type="button" class="btn btn-quiet" onClick={undoYes}>
                <Undo /> <span>Undo Yes</span>
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {!ended && !waiting && (typing ? !finished : dealt || !finished) ? <QuickPhrases rate={settings.voiceRate} onMore={() => onGo("/phrases")} /> : null}

      <div class="thumb-bar">
        {ended ? (
          <>
            <button type="button" class="btn btn-primary btn-big" onClick={() => void start(mode, kept)}>
              {typing ? <Keyboard /> : <Mic />} <span>Start again</span>
            </button>
          </>
        ) : (
          <>
            {finished && typing ?
              <button type="button" class="btn btn-quiet" onClick={() => {
                c.reset();
                setSaid([]);
                setLastWord("");
                setFinished("");
                setDealt(true);
                setCanUndo(false);
                requestAnimationFrame(() => document.querySelector<HTMLInputElement>(".typed input")?.focus());
              }}>Next sentence</button>
            : !waiting && <button type="button" class="btn btn-primary btn-big" onClick={helpMe} disabled={phase === "paused"}>
              <Search /> <span>Help me find a word</span>
            </button>}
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
              onGo("/history");
            }}
          >
            History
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
            {micChoices(mics).choices.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
          <span class="fine">A new choice takes effect after Pause and Listen again.</span>
        </label>
      ) : null}
    </main>
  );
}
