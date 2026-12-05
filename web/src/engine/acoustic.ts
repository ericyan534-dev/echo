/**
 * On-device acoustic detection: the browser port of backend/acoustic/stream.py
 * (FillerNet path) and backend/acoustic/prolongation.py.
 *
 * Silero VAD gates everything; FillerNet reads the last second every 125 ms
 * and reports an "um" or "uh"; a rule watches 50 ms frames for a sound held
 * unchanged for 600 ms. Only the resulting events leave the device.
 *
 * The constants and the gating order follow the Python exactly, and the tests
 * replay the shipped clips against events the Python produced
 * (scripts/export_onnx.py writes them).
 */

export const SR = 16000;
const VAD_CHUNK = 512; // 32 ms, Silero's chunk at 16 kHz
const VAD_CONTEXT = 64; // samples of the previous chunk Silero v5 expects in front
const FRAME = 800; // 50 ms prolongation frames
const WINDOW = SR; // one second for FillerNet
const HOP = 2000; // 125 ms
const BUF_KEEP = WINDOW * 2;
const CLASSES = ["uh", "um", "speech", "other"] as const;
type F32 = Float32Array<ArrayBufferLike>;

export type AcousticKind = "filler" | "prolongation";
export interface AcousticEvent {
  kind: AcousticKind;
  at_ms: number;
  confidence: number;
}

/** The three models, behind a seam so tests can run them in Node. */
export interface AcousticModels {
  /** Silero VAD: `input` is 64 context samples then a 512-sample chunk. */
  vad(input: Float32Array, state: Float32Array): Promise<{ prob: number; state: Float32Array }>;
  /** FillerNet: one second of PCM in, four logits out. */
  filler(window: Float32Array): Promise<Float32Array>;
  /** The 64-bin log-mel envelope of one 50 ms frame. */
  envelope(frame: Float32Array): Promise<Float32Array>;
}

export interface AcousticSettings {
  confThresh: number;
  minVoicedMs: number;
  refractoryMs: number;
}

/** The live server's settings (backend/config.py). */
export const LIVE_SETTINGS: AcousticSettings = { confThresh: 0.75, minVoicedMs: 400, refractoryMs: 1200 };

function concat(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

const SIM_THRESH = 0.94;
const ENERGY_FLOOR = 0.005;

/** Rule-based held-sound detector ("theeee..."); see prolongation.py. */
export class ProlongationTracker {
  private prev: Float32Array | null = null;
  private streakMs = 0;
  private firedAt: number | null = null;

  constructor(
    private readonly envelope: (frame: Float32Array) => Promise<Float32Array>,
    private readonly minMs = 600,
    private readonly refractoryMs = 1500,
  ) {}

  async observe(frame: Float32Array, nowMs: number): Promise<boolean> {
    let sq = 0;
    for (let i = 0; i < frame.length; i++) sq += frame[i] * frame[i];
    if (Math.sqrt(sq / frame.length) < ENERGY_FLOOR) {
      this.reset();
      return false;
    }
    const env = await this.envelope(frame);
    let fired = false;
    if (this.prev !== null) {
      if (cosine(env, this.prev) >= SIM_THRESH) {
        this.streakMs += 50;
        const inRefractory = this.firedAt !== null && nowMs - this.firedAt < this.refractoryMs;
        if (this.streakMs >= this.minMs && !inRefractory) {
          this.firedAt = nowMs;
          fired = true;
        }
      } else {
        this.reset();
      }
    }
    this.prev = env;
    return fired;
  }

  private reset(): void {
    this.streakMs = 0;
    this.prev = null;
  }
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  // torch.cosine_similarity clamps each norm at 1e-8
  return dot / (Math.max(Math.sqrt(na), 1e-8) * Math.max(Math.sqrt(nb), 1e-8));
}

export class AcousticEngine {
  private buf: F32 = new Float32Array(0);
  private consumed = 0;
  private sinceHop = 0;
  private vadPending: F32 = new Float32Array(0);
  private vadContext: F32 = new Float32Array(VAD_CONTEXT);
  private vadState: F32 = new Float32Array(2 * 128);
  private voicedMs = 0;
  private silenceMs = 0;
  private framePending: F32 = new Float32Array(0);
  private lastEmit = new Map<string, number>();
  private readonly prolong: ProlongationTracker;
  speechProb = 0;

  constructor(
    private readonly models: AcousticModels,
    private readonly settings: AcousticSettings = LIVE_SETTINGS,
  ) {
    this.prolong = new ProlongationTracker((f) => models.envelope(f));
  }

  /** Milliseconds of audio consumed so far. */
  get nowMs(): number {
    return Math.floor((this.consumed * 1000) / SR);
  }

  /** Feed float PCM at 16 kHz in [-1, 1]; returns the events it produced. */
  async feed(x: Float32Array): Promise<AcousticEvent[]> {
    if (x.length === 0) return [];
    this.consumed += x.length;
    this.sinceHop += x.length;
    const joined = concat(this.buf, x);
    this.buf = joined.length > BUF_KEEP ? joined.slice(joined.length - BUF_KEEP) : joined;

    const events: AcousticEvent[] = [];
    await this.runVad(x);
    events.push(...(await this.runProlongation(x)));
    const nHops = Math.floor(this.sinceHop / HOP);
    if (nHops) {
      this.sinceHop -= nHops * HOP;
      const maxOff = Math.max(0, this.buf.length - Math.floor(WINDOW / 2));
      for (let k = 0; k < nHops; k++) {
        const endOff = (nHops - 1 - k) * HOP;
        if (endOff > maxOff) continue;
        const ev = await this.runFiller(endOff);
        if (ev) events.push(ev);
      }
    }
    return events;
  }

  private async runVad(x: Float32Array): Promise<void> {
    this.vadPending = concat(this.vadPending, x);
    while (this.vadPending.length >= VAD_CHUNK) {
      const chunk = this.vadPending.slice(0, VAD_CHUNK);
      this.vadPending = this.vadPending.slice(VAD_CHUNK);
      const { prob, state } = await this.models.vad(concat(this.vadContext, chunk), this.vadState);
      this.vadState = state;
      this.vadContext = chunk.slice(VAD_CHUNK - VAD_CONTEXT);
      this.speechProb = prob;
      const chunkMs = Math.floor((VAD_CHUNK * 1000) / SR);
      if (prob >= 0.5) {
        this.voicedMs += chunkMs;
        this.silenceMs = 0;
      } else {
        this.silenceMs += chunkMs;
        if (this.silenceMs >= 1000) this.voicedMs = 0;
      }
    }
  }

  private async runProlongation(x: Float32Array): Promise<AcousticEvent[]> {
    const events: AcousticEvent[] = [];
    this.framePending = concat(this.framePending, x);
    while (this.framePending.length >= FRAME) {
      const frame = this.framePending.slice(0, FRAME);
      this.framePending = this.framePending.slice(FRAME);
      const now = this.nowMs;
      if ((await this.prolong.observe(frame, now)) && this.gate("prolongation", now)) {
        events.push({ kind: "prolongation", at_ms: now, confidence: 1 });
      }
    }
    return events;
  }

  private async runFiller(endOff: number): Promise<AcousticEvent | null> {
    if (this.buf.length - endOff < WINDOW / 2) return null;
    const end = Math.max(0, this.buf.length - endOff);
    const window = new Float32Array(WINDOW);
    const start = Math.max(0, end - WINDOW);
    window.set(this.buf.subarray(start, end), WINDOW - (end - start));
    const logits = await this.models.filler(window);
    const m = Math.max(...logits);
    const e = Array.from(logits, (v) => Math.exp(v - m));
    const z = e.reduce((a, b) => a + b, 0);
    const p = e.map((v) => v / z);
    const fillerP = p[0] + p[1];
    let top = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[top]) top = i;
    const at = this.nowMs - Math.floor((endOff * 1000) / SR);
    const topName = CLASSES[top];
    if ((topName === "uh" || topName === "um") && fillerP >= this.settings.confThresh && this.gate("filler", at)) {
      return { kind: "filler", at_ms: at, confidence: Math.round(fillerP * 1000) / 1000 };
    }
    return null;
  }

  private gate(kind: AcousticKind, atMs: number): boolean {
    if (this.voicedMs < this.settings.minVoicedMs) return false;
    const last = this.lastEmit.get(kind);
    if (last !== undefined && atMs - last < this.settings.refractoryMs) return false;
    this.lastEmit.set(kind, atMs);
    return true;
  }
}
