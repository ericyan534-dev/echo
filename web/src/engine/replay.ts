/**
 * A recorded demonstration, run through the real pipeline.
 *
 * The clip plays aloud. As the playback position passes each moment, the
 * on-device detector hears the same samples, the clip's words go to the
 * server at their times, and silence ticks go every 250 ms, exactly as live
 * listening sends them. The server answers from what the live model said
 * when the clip was recorded, so a replay costs nothing.
 */
import { AcousticEngine, SR, type AcousticEvent } from "./acoustic";
import { Driver } from "./driver";
import { acousticModels } from "./ort";
import { Connection, requestSession, type ConnectionHandlers, type Refusal } from "./protocol";

export interface ClipWord {
  text: string;
  start_ms: number;
  end_ms: number;
}

export interface Clip {
  id: string;
  title: string;
  cue: string;
  context: string[];
  audio: string;
  duration_ms: number;
  words: ClipWord[];
  transcript: string;
  /** The word the recorded run ended on, for the resting card. */
  found?: string;
}

export interface ReplayEvents extends ConnectionHandlers {
  onProgress(wordsHeard: number, positionMs: number): void;
  onAcoustic(ev: AcousticEvent): void;
  onDone(): void;
}

let clipsPromise: Promise<Clip[]> | null = null;

export function loadClips(): Promise<Clip[]> {
  clipsPromise ??= fetch("/replay/clips.json")
    .then((r) => {
      if (!r.ok) throw new Error(`clips ${r.status}`);
      return r.json() as Promise<{ clips: Clip[] }>;
    })
    .then((d) => d.clips);
  clipsPromise.catch(() => {
    clipsPromise = null;
  });
  return clipsPromise;
}

const decoded = new Map<string, Promise<AudioBuffer>>();

/** The clip's samples at 16 kHz, decoded without resampling. */
function decodeClip(clip: Clip): Promise<AudioBuffer> {
  let p = decoded.get(clip.id);
  if (!p) {
    p = fetch(clip.audio)
      .then((r) => r.arrayBuffer())
      .then((buf) => {
        const frames = Math.ceil((clip.duration_ms / 1000) * SR) + SR;
        return new OfflineAudioContext(1, frames, SR).decodeAudioData(buf);
      });
    decoded.set(clip.id, p);
    p.catch(() => decoded.delete(clip.id));
  }
  return p;
}

export interface ReplayHandle {
  conn: Connection;
  driver: Driver;
  setMuted(muted: boolean): void;
  stop(): void;
}

export async function startReplay(
  clip: Clip,
  events: ReplayEvents,
  opts: { muted: boolean },
): Promise<ReplayHandle | Refusal | "failed"> {
  let buffer: AudioBuffer;
  let engine: AcousticEngine;
  try {
    const [buf, models] = await Promise.all([decodeClip(clip), acousticModels()]);
    buffer = buf;
    engine = new AcousticEngine(models);
  } catch {
    return "failed";
  }
  const ticket = await requestSession("replay");
  if (typeof ticket === "string") return ticket;

  let stopped = false;
  const conn = Connection.open(ticket.token, events);
  const driver = new Driver(conn);
  driver.context(clip.context);

  const ctx = new AudioContext();
  const gain = ctx.createGain();
  gain.gain.value = opts.muted ? 0 : 1;
  gain.connect(ctx.destination);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(gain);
  await ctx.resume();
  const t0 = ctx.currentTime + 0.05;
  src.start(t0);

  const pcm = buffer.getChannelData(0);
  const endSample = Math.min(pcm.length, Math.round((clip.duration_ms / 1000) * SR));
  let fed = 0;
  let nextWord = 0;
  let nextTick = 250;
  let busy = false;

  const step = async (): Promise<void> => {
    if (stopped || busy) return;
    busy = true;
    try {
      const pos = Math.max(0, (ctx.currentTime - t0) * 1000);
      const target = Math.min(endSample, Math.floor((pos / 1000) * SR));
      while (fed + 1600 <= target && !stopped) {
        for (const ev of await engine.feed(pcm.subarray(fed, fed + 1600))) {
          driver.acoustic(ev);
          events.onAcoustic(ev);
        }
        fed += 1600;
      }
      while (nextWord < clip.words.length && clip.words[nextWord].end_ms <= pos) {
        const w = clip.words[nextWord++];
        driver.word(w.text, w.start_ms, w.end_ms);
      }
      while (nextTick <= pos) {
        driver.tick(nextTick);
        nextTick += 250;
      }
      events.onProgress(nextWord, pos);
      if (pos >= clip.duration_ms && fed + 1600 > endSample) {
        finish();
      }
    } finally {
      busy = false;
    }
  };

  const timer = window.setInterval(() => void step(), 50);
  const finish = (): void => {
    if (stopped) return;
    stopped = true;
    window.clearInterval(timer);
    events.onDone();
  };

  return {
    conn,
    driver,
    setMuted(muted: boolean) {
      gain.gain.value = muted ? 0 : 1;
    },
    stop() {
      finish();
      try {
        src.stop();
      } catch {
        /* already stopped */
      }
      void ctx.close();
      conn.close();
    },
  };
}
