import { useEffect, useRef, useState } from "preact/hooks";
import { AcousticEngine } from "../engine/acoustic";
import { gapsFrom, pauseFromGaps } from "../engine/calibrate";
import { listMicrophones, startCapture, type Capture } from "../engine/capture";
import { eraseEverything } from "../engine/history";
import { acousticModels } from "../engine/ort";
import { SpokenOutput } from "../engine/output";
import { Mic, Speaker, Stop, Trash } from "./icons";
import { defaults, type Settings } from "./settings";

const voice = new SpokenOutput();
const PASSAGE =
  "On Saturday we drove to the coast to see my brother. We had fish for lunch by the harbour, walked along the beach for an hour, and drove home before it got dark.";

export function SettingsPage({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  const [mics, setMics] = useState<MediaDeviceInfo[]>([]);
  const [micNote, setMicNote] = useState("");
  const [erasing, setErasing] = useState(false);
  const [erased, setErased] = useState(false);

  useEffect(() => {
    listMicrophones().then(setMics, () => setMics([]));
  }, []);

  async function findMicrophones(): Promise<void> {
    // Device names appear only after the browser has allowed the microphone once.
    const cap = await startCapture({ onFrame() {} });
    if (typeof cap === "string") {
      setMicNote("The browser kept the microphone list private. Allow the microphone, then try again.");
      return;
    }
    cap.stop();
    setMics(await listMicrophones());
    setMicNote("");
  }

  return (
    <main class="page listen" id="main">
      <h1>Settings</h1>
      <p class="lede">These stay in this browser on this device, and Echo uses them every time you come back.</p>

      <div class="settings-grid settings-page">
        <fieldset>
          <legend>Text size</legend>
          {(["standard", "large", "largest"] as const).map((t) => (
            <label key={t} class="choice">
              <input type="radio" name="text" checked={settings.textSize === t} onChange={() => patch({ textSize: t })} />
              <span>{t === "standard" ? "Standard" : t === "large" ? "Large" : "Largest"}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Colours</legend>
          {(["system", "light", "dark"] as const).map((t) => (
            <label key={t} class="choice">
              <input type="radio" name="theme" checked={settings.theme === t} onChange={() => patch({ theme: t })} />
              <span>{t === "system" ? "Match this device" : t === "light" ? "Light" : "Dark"}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>The hand I use</legend>
          {(["right", "left"] as const).map((h) => (
            <label key={h} class="choice">
              <input type="radio" name="hand" checked={settings.hand === h} onChange={() => patch({ hand: h })} />
              <span>{h === "right" ? "My right hand" : "My left hand"}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>A new card shows</legend>
          {(
            [
              ["first-sound", "The first sound, then the word when I tap"],
              ["word", "The word"],
              ["spoken", "The word, spoken aloud"],
            ] as const
          ).map(([h, label]) => (
            <label key={h} class="choice">
              <input type="radio" name="hint" checked={settings.hint === h} onChange={() => patch({ hint: h })} />
              <span>{label}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>The spoken word</legend>
          <label class="field">
            <span>Voice speed</span>
            <select value={String(settings.voiceRate)}
              onChange={(e) => patch({ voiceRate: Number((e.target as HTMLSelectElement).value) })}>
              <option value="0.7">Slow</option>
              <option value="0.9">Steady</option>
              <option value="1.05">Brisk</option>
            </select>
          </label>
          <button type="button" class="btn btn-quiet btn-small" onClick={() => { voice.setRate(settings.voiceRate); voice.present("toaster"); }}>
            <Speaker size={20} /> <span>Hear an example</span>
          </button>
        </fieldset>
        <fieldset>
          <legend>Microphone</legend>
          <label class="field">
            <span>Listen with</span>
            <select value={settings.microphone} onChange={(e) => patch({ microphone: (e.target as HTMLSelectElement).value })}>
              <option value="">The device’s default</option>
              {mics.filter((m) => m.deviceId && m.deviceId !== "default").map((m, i) => (
                <option key={m.deviceId} value={m.deviceId}>
                  {m.label || `Microphone ${i + 1}`}
                </option>
              ))}
            </select>
          </label>
          <button type="button" class="btn btn-quiet btn-small" onClick={() => void findMicrophones()}>
            <Mic size={20} /> <span>Show the microphones’ names</span>
          </button>
          {micNote ? <p class="fine">{micNote}</p> : null}
        </fieldset>
      </div>

      <Calibration settings={settings} patch={patch} />

      <section class="erase" aria-labelledby="erase-title">
        <h2 id="erase-title">Erase everything</h2>
        <p class="band-note">This removes your history, My words and these settings from this browser.</p>
        <div class="actions">
          {erasing ? (
            <>
              <button type="button" class="btn btn-primary" onClick={() => {
                eraseEverything();
                patch(defaults);
                setErasing(false);
                setErased(true);
              }}>
                <Trash /> <span>Yes, erase everything</span>
              </button>
              <button type="button" class="btn btn-quiet" onClick={() => setErasing(false)}>
                <span>Keep everything</span>
              </button>
            </>
          ) : (
            <button type="button" class="btn btn-quiet" onClick={() => { setErasing(true); setErased(false); }}>
              <Trash /> <span>Erase everything</span>
            </button>
          )}
        </div>
        {erased ? <p class="notice" role="status">Everything Echo kept in this browser has been erased.</p> : null}
      </section>
    </main>
  );
}

function Calibration({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  const [state, setState] = useState<"idle" | "starting" | "reading" | "done">("idle");
  const [note, setNote] = useState("");
  const verdicts = useRef<boolean[]>([]);
  const cap = useRef<Capture | null>(null);
  const timer = useRef(0);

  useEffect(() => () => stop(false), []);

  async function start(): Promise<void> {
    setNote("");
    setState("starting");
    verdicts.current = [];
    let engine: AcousticEngine;
    try {
      engine = new AcousticEngine(await acousticModels());
    } catch {
      setNote("The voice detector failed to load. Check the connection and try again.");
      setState("idle");
      return;
    }
    let queue = Promise.resolve();
    const c = await startCapture({
      deviceId: settings.microphone || undefined,
      onFrame(pcm) {
        queue = queue.then(async () => {
          await engine.feed(pcm);
          verdicts.current.push(engine.speechProb >= 0.5);
        });
      },
    });
    if (typeof c === "string") {
      setNote("Echo needs the microphone to measure your pace. Allow it, then try again.");
      setState("idle");
      return;
    }
    cap.current = c;
    setState("reading");
    timer.current = window.setTimeout(() => stop(true), 25_000);
  }

  function stop(measure: boolean): void {
    window.clearTimeout(timer.current);
    cap.current?.stop();
    cap.current = null;
    if (!measure) return;
    const pause = pauseFromGaps(gapsFrom(verdicts.current));
    if (pause === null) {
      setNote("Echo heard too little to tell. Read the whole passage at your usual pace, then press Done.");
      setState("idle");
      return;
    }
    patch({ pauseMs: pause });
    setNote(`Echo will now wait ${(pause / 1000).toFixed(1)} seconds before it treats a pause as being stuck.`);
    setState("done");
  }

  return (
    <section class="calibrate" aria-labelledby="pause-title">
      <h2 id="pause-title">How long a pause means you are stuck</h2>
      <label class="field">
        <span>Echo waits {(settings.pauseMs / 1000).toFixed(1)} seconds</span>
        <input type="range" min={800} max={4000} step={100} value={settings.pauseMs}
          onInput={(e) => patch({ pauseMs: Number((e.target as HTMLInputElement).value) })} />
      </label>
      <p class="band-note">
        Or let Echo measure your pace: press Measure my pace, read the passage aloud the way you usually talk, then
        press Done.
      </p>
      {state === "reading" ? <p class="guide-line passage">{PASSAGE}</p> : null}
      <div class="actions">
        {state === "reading" ? (
          <button type="button" class="btn btn-primary btn-big" onClick={() => stop(true)}>
            <Stop /> <span>Done</span>
          </button>
        ) : (
          <button type="button" class="btn btn-quiet btn-big" onClick={() => void start()} disabled={state === "starting"}>
            <Mic /> <span>{state === "starting" ? "Asking for the microphone" : "Measure my pace"}</span>
          </button>
        )}
      </div>
      {note ? <p class="notice" role="status">{note}</p> : null}
    </section>
  );
}
