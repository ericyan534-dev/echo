import { useEffect, useRef, useState } from "preact/hooks";
import { AcousticEngine } from "../engine/acoustic";
import { gapsFrom, pauseFromGaps } from "../engine/calibrate";
import { listMicrophones, startCapture, type Capture } from "../engine/capture";
import { eraseEverything } from "../engine/history";
import { acousticModels } from "../engine/ort";
import { SpokenOutput } from "../engine/output";
import { backupStatus, makeBackup, markBackedUp, restoreBackup } from "../engine/backup";
import { micChoices } from "../engine/devices";
import { backupTooLarge, decodeMedia, encodeMedia, exportMedia, importMedia, MAX_BACKUP_BYTES } from "../engine/media";
import { eraseMedia, loadMedia, mediaStore } from "./media";
import { Download, Lock, Mic, Speaker, Stop, Trash, Upload } from "./icons";
import { Unlocker } from "./Lock";
import { STEPS } from "../engine/practice";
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
      setMicNote("The browser did not allow the microphone, so other microphones stay hidden. Allow it in the browser’s settings for this site, then try again.");
      return;
    }
    cap.stop();
    setMics(await listMicrophones());
    setMicNote("");
  }

  return (
    <main class="page listen" id="main">
      <h1>Settings</h1>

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
          <p class="fine">
            On a tablet or computer, “Yes, that’s it” and the buttons under Listen and on a full-screen message sit on
            this side. On a phone those buttons fill the width, so both hands look the same.
          </p>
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
          <legend>Practice offers</legend>
          {STEPS.map((c) => {
            const on = settings.practiceCues.includes(c);
            const only = on && settings.practiceCues.length === 1;
            return (
              <label key={c} class="choice">
                <input
                  type="checkbox"
                  checked={on}
                  disabled={only}
                  onChange={() =>
                    patch({ practiceCues: on ? settings.practiceCues.filter((x) => x !== c) : STEPS.filter((x) => x === c || settings.practiceCues.includes(x)) })
                  }
                />
                <span>{c === "sentence" ? "The sentence with a gap" : c === "sound" ? "The first sound" : "The whole word, spoken"}</span>
              </label>
            );
          })}
        </fieldset>
        <fieldset>
          <legend>Practice starts with</legend>
          {(
            [
              ["least", "The least help"],
              ["most", "The most help"],
            ] as const
          ).map(([o, label]) => (
            <label key={o} class="choice">
              <input type="radio" name="practice-order" checked={settings.practiceOrder === o} onChange={() => patch({ practiceOrder: o })} />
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
          <legend>Listen with</legend>
          {micChoices(mics).choices.map((m) => (
            <label key={m.id} class="choice">
              <input type="radio" name="mic" checked={settings.microphone === m.id} onChange={() => patch({ microphone: m.id })} />
              <span>{m.label}</span>
            </label>
          ))}
          {micChoices(mics).namesHidden ? (
            <button type="button" class="btn btn-quiet btn-small" onClick={() => void findMicrophones()}>
              <Mic size={20} /> <span>Find other microphones</span>
            </button>
          ) : null}
          {micNote ? <p class="fine">{micNote}</p> : null}
        </fieldset>
      </div>

      <Calibration settings={settings} patch={patch} />

      <section class="lock-settings" aria-labelledby="lock-title">
        <h2 id="lock-title">Lock my lists</h2>
        <p class="fine">
          {settings.locked
            ? "Phrases, My words and the card are locked. Hold the button, then confirm, to change them."
            : "Stops phrases, My words and the card being changed by accident. Unlocking takes a long press and a confirm."}
        </p>
        <div class="actions">
          {settings.locked ? (
            <Unlocker onUnlock={() => patch({ locked: false })} />
          ) : (
            <button type="button" class="btn btn-quiet" onClick={() => patch({ locked: true })}>
              <Lock /> <span>Lock my lists</span>
            </button>
          )}
        </div>
      </section>

      <Backup />

      <section class="erase" aria-labelledby="erase-title">
        <h2 id="erase-title">Erase everything</h2>
        <p class="fine">Removes your history, My words, phrases, photos, recordings, card and settings from this browser.</p>
        <div class="actions">
          {erasing ? (
            <>
              <button type="button" class="btn btn-primary" onClick={() => {
                eraseEverything();
                void eraseMedia();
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
      <p class="fine">Measure my pace: read a short passage aloud the way you usually talk.</p>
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

const savedOn = new Intl.DateTimeFormat(undefined, { dateStyle: "long" });

function Backup() {
  const [note, setNote] = useState("");
  const [status, setStatus] = useState(backupStatus);
  const fileRef = useRef<HTMLInputElement>(null);

  async function save(): Promise<void> {
    setNote("");
    await loadMedia();
    const file = { ...makeBackup(), media: encodeMedia(await exportMedia(mediaStore)) };
    const text = JSON.stringify(file);
    const tooLarge = backupTooLarge(new Blob([text]).size);
    if (tooLarge) {
      setNote(tooLarge);
      return;
    }
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `echo-backup-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    markBackedUp();
    setStatus(backupStatus());
    setNote("The backup file is in your downloads.");
  }

  async function restore(file: File): Promise<void> {
    const tooLarge = backupTooLarge(file.size);
    if (tooLarge) {
      setNote(`This file is ${(file.size / (1024 * 1024)).toFixed(1)} MB, more than the ${MAX_BACKUP_BYTES / (1024 * 1024)} MB a backup can hold, so it was not read.`);
      return;
    }
    try {
      const text = await file.text();
      const r = restoreBackup(text);
      // The file's photos and recordings replace the ones on this device.
      const media = decodeMedia((JSON.parse(text) as { media?: unknown }).media);
      await eraseMedia();
      const kept = await importMedia(mediaStore, media).catch(() => -1);
      markBackedUp();
      if (kept < 0) {
        setNote("The lists were restored, but this device had no room for the photos and recordings. Reloading…");
        window.setTimeout(() => location.reload(), 2500);
        return;
      }
      setNote(
        `Restored ${[
          `${r.myWords} of My words`,
          r.phrases ? `${r.phrases} phrases` : "",
          r.history ? `${r.history} history entries` : "",
          r.card ? "your card" : "",
          kept ? `${kept} photos and recordings` : "",
        ]
          .filter(Boolean)
          .join(", ")}. Reloading…`,
      );
      window.setTimeout(() => location.reload(), 1200);
    } catch (err) {
      setNote(err instanceof Error ? err.message : "This file could not be read.");
    }
  }

  return (
    <section class="backup" aria-labelledby="backup-title">
      <h2 id="backup-title">Backup</h2>
      <p class="fine">One file with My words, phrases, photos and recordings, your card, history and settings, for another device or a family member.</p>
      <p class={status.due ? "notice backup-due" : "backup-last"}>
        {status.last ? `Last saved ${savedOn.format(new Date(status.last))}.` : "No backup saved on this device yet."}
        {status.due
          ? status.last
            ? " My words, phrases or your card have changed since then; save a new file to keep them."
            : " Save one to keep My words, phrases and your card."
          : ""}
      </p>
      <div class="actions">
        <button type="button" class="btn btn-quiet" onClick={() => void save()}>
          <Download /> <span>Save a backup file</span>
        </button>
        <button type="button" class="btn btn-quiet" onClick={() => fileRef.current?.click()}>
          <Upload /> <span>Restore from a file</span>
        </button>
        <input ref={fileRef} type="file" accept=".json,application/json" class="sr-only" tabIndex={-1} aria-hidden="true"
          onChange={(e) => {
            const f = (e.target as HTMLInputElement).files?.[0];
            if (f) void restore(f);
          }} />
      </div>
      {note ? <p class="notice" role="status">{note}</p> : null}
    </section>
  );
}
