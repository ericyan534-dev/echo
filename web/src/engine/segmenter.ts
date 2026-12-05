/**
 * Cuts microphone audio into stretches of speech for server transcription,
 * using the on-device voice detector's probability for each 100 ms frame.
 * A stretch starts on speech (with 300 ms kept from before it, so the first
 * sound is whole), ends after 500 ms of quiet or at 8 s, and is dropped if
 * it held less than 300 ms of speech.
 */

export interface Segment {
  /** Page-clock time of the segment's first sample. */
  startMs: number;
  pcm: Int16Array;
}

const FRAME_MS = 100;
const PRE_ROLL = 3;
const END_QUIET_MS = 500;
const MAX_MS = 8000;
const MIN_VOICED_MS = 300;

export class Segmenter {
  private pre: Float32Array[] = [];
  private frames: Float32Array[] = [];
  private startMs = 0;
  private voicedMs = 0;
  private quietMs = 0;
  /** Page-clock time the speaker was last heard, for the pause trigger. */
  lastSpeechMs: number | null = null;

  constructor(private readonly emit: (s: Segment) => void) {}

  /** One 100 ms frame of 16 kHz float PCM ending at `endMs` on the page clock. */
  push(frame: Float32Array, speechProb: number, endMs: number): void {
    const speech = speechProb >= 0.5;
    if (speech) this.lastSpeechMs = endMs;
    if (!this.frames.length) {
      if (!speech) {
        this.pre.push(frame);
        if (this.pre.length > PRE_ROLL) this.pre.shift();
        return;
      }
      this.frames = [...this.pre, frame];
      this.startMs = endMs - this.frames.length * FRAME_MS;
      this.pre = [];
      this.voicedMs = FRAME_MS;
      this.quietMs = 0;
      return;
    }
    this.frames.push(frame);
    if (speech) {
      this.voicedMs += FRAME_MS;
      this.quietMs = 0;
    } else {
      this.quietMs += FRAME_MS;
    }
    if (this.quietMs >= END_QUIET_MS || this.frames.length * FRAME_MS >= MAX_MS) this.flush();
  }

  flush(): void {
    const frames = this.frames;
    this.frames = [];
    if (!frames.length || this.voicedMs < MIN_VOICED_MS) return;
    const n = frames.reduce((a, f) => a + f.length, 0);
    const pcm = new Int16Array(n);
    let o = 0;
    for (const f of frames) {
      for (let i = 0; i < f.length; i++) pcm[o++] = Math.max(-32768, Math.min(32767, Math.round(f[i] * 32767)));
    }
    this.emit({ startMs: this.startMs, pcm });
  }
}
