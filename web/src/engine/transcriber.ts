import { Segmenter } from "./segmenter";

/**
 * The Transcriber seam: anything that turns the speaker's voice into timed
 * words. Chrome and Edge on a computer use the browser's own speech
 * recognition (WebSpeechTranscriber); every other browser sends speech to the
 * server (ServerTranscriber); a replay uses the clip's script.
 */

export interface TranscriberEvents {
  onWord(text: string, startMs: number, endMs: number): void;
  onInterim(words: string[]): void;
  onProblem(problem: "denied" | "network" | "stopped"): void;
}

export interface Transcriber {
  start(now: () => number, events: TranscriberEvents): void;
  stop(): void;
}

interface SpeechResultLike {
  isFinal: boolean;
  0: { transcript: string };
}
interface RecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((ev: { results: ArrayLike<SpeechResultLike> }) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

function recognitionClass(): (new () => RecognitionLike) | null {
  const w = window as unknown as Record<string, unknown>;
  return (w.SpeechRecognition ?? w.webkitSpeechRecognition ?? null) as (new () => RecognitionLike) | null;
}

/** Live listening needs Chrome or Edge on a computer for now. */
export function liveListeningSupported(nav: Navigator = navigator): boolean {
  if (!recognitionClass()) return false;
  const uaData = (nav as Navigator & { userAgentData?: { mobile: boolean; brands: { brand: string }[] } })
    .userAgentData;
  if (!uaData) return false; // Safari and Firefox do not expose it
  if (uaData.mobile) return false;
  return uaData.brands.some((b) => /Chrome|Edge|Chromium/.test(b.brand));
}

export const tokenize = (text: string): string[] => text.trim().split(/\s+/).filter(Boolean);

/** Browser speech recognition. Words are stamped when they settle. */
export class WebSpeechTranscriber implements Transcriber {
  private rec: RecognitionLike | null = null;
  private running = false;
  private committed = 0;

  start(now: () => number, events: TranscriberEvents): void {
    const Rec = recognitionClass();
    if (!Rec) {
      events.onProblem("stopped");
      return;
    }
    const rec = new Rec();
    rec.continuous = true;
    rec.interimResults = true;
    rec.lang = "en-US";
    rec.onresult = (ev) => {
      let finalText = "";
      let interimText = "";
      for (let i = 0; i < ev.results.length; i++) {
        const r = ev.results[i];
        if (r.isFinal) finalText += r[0].transcript + " ";
        else interimText += r[0].transcript + " ";
      }
      const finals = tokenize(finalText);
      const all = finals.concat(tokenize(interimText));
      // Every word but the last interim one has stopped changing.
      const stable = Math.max(finals.length, all.length - 1);
      for (let i = this.committed; i < stable; i++) {
        const end = now();
        events.onWord(all[i], Math.max(0, end - 250), end);
      }
      this.committed = Math.max(this.committed, stable);
      events.onInterim(all.slice(this.committed));
    };
    rec.onerror = (ev) => {
      if (ev.error === "not-allowed" || ev.error === "service-not-allowed") {
        this.running = false;
        events.onProblem("denied");
      } else if (ev.error === "network") {
        events.onProblem("network");
      }
    };
    rec.onend = () => {
      // Chrome ends recognition after a stretch of silence; keep listening.
      if (!this.running) return;
      this.committed = 0;
      try {
        rec.start();
      } catch {
        events.onProblem("stopped");
      }
    };
    this.rec = rec;
    this.running = true;
    this.committed = 0;
    rec.start();
  }

  stop(): void {
    this.running = false;
    try {
      this.rec?.stop();
    } catch {
      /* already stopped */
    }
    this.rec = null;
  }
}

/**
 * Server transcription, for every browser without built-in speech
 * recognition. The on-device voice detector finds the stretches of speech;
 * each goes to the visitor's session, where the server turns it into words
 * (fillers kept) and feeds them to the detector itself. The page only shows
 * them and keeps the sentence clock.
 */
export class ServerTranscriber implements Transcriber {
  private events: TranscriberEvents | null = null;
  private readonly segmenter: Segmenter;

  constructor(private readonly sendSegment: (startMs: number, pcm: Int16Array) => void) {
    this.segmenter = new Segmenter((s) => this.sendSegment(s.startMs, s.pcm));
  }

  start(_now: () => number, events: TranscriberEvents): void {
    this.events = events;
  }

  stop(): void {
    this.segmenter.flush();
    this.events = null;
  }

  /** One 100 ms frame with the voice detector's verdict on it. */
  feed(frame: Float32Array, speechProb: number, endMs: number): void {
    if (this.events) this.segmenter.push(frame, speechProb, endMs);
  }

  /** When the speaker was last heard, for the pause trigger. */
  get lastSpeechMs(): number | null {
    return this.segmenter.lastSpeechMs;
  }

  /** The server's words for a segment. */
  receive(words: string[], endMs: number): void {
    words.forEach((w) => this.events?.onWord(w, endMs, endMs));
  }
}
