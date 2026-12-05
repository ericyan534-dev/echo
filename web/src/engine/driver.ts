import type { AcousticEvent } from "./acoustic";
import type { ClientMsg } from "./protocol";

export interface Sender {
  send(msg: ClientMsg): void;
}

/**
 * Turns words, acoustic events and the passage of time into protocol
 * messages, the same way for live listening and for a replay. The clock is
 * whatever the caller says it is: wall time when live, the playback
 * position in a replay.
 */
export class Driver {
  private turnOpen = false;
  private lastWordEnd = 0;
  private lastSuggestionAt = -Infinity;

  constructor(private readonly out: Sender) {}

  word(text: string, startMs: number, endMs: number): void {
    const clean = text.trim();
    if (!clean) return;
    this.out.send({ type: "word", text: clean, start_ms: Math.round(startMs), end_ms: Math.round(endMs) });
    this.lastWordEnd = endMs;
    this.turnOpen = true;
  }

  acoustic(ev: AcousticEvent): void {
    this.out.send({ type: "acoustic", kind: ev.kind, at_ms: ev.at_ms, confidence: ev.confidence });
  }

  suggestionShown(nowMs: number): void {
    this.lastSuggestionAt = nowMs;
  }

  /** Call every 250 ms. Sends a silence tick while a sentence is open, and
   * closes the sentence after 2.5 s of quiet (4 s after a suggestion, so
   * there is time to read the card and finish). */
  tick(nowMs: number): void {
    if (!this.turnOpen) return;
    this.out.send({ type: "silence", at_ms: Math.round(nowMs) });
    const windowMs = nowMs - this.lastSuggestionAt < 6000 ? 4000 : 2500;
    if (nowMs - this.lastWordEnd > windowMs) this.endTurn();
  }

  endTurn(): void {
    if (!this.turnOpen) return;
    this.out.send({ type: "turn_end" });
    this.turnOpen = false;
  }

  context(lines: string[]): void {
    if (lines.length) this.out.send({ type: "context", lines });
  }

  reject(words: string[]): void {
    if (words.length) this.out.send({ type: "reject", rejected: words });
  }

  /** Ask for a word now, without waiting for a pause. */
  help(): void {
    this.out.send({ type: "help" });
  }

  /** The speaker confirmed the word: it completes their sentence on the server. */
  accept(word: string): void {
    this.out.send({ type: "accept", word });
    this.turnOpen = false;
  }

  heard(word: string): void {
    this.out.send({ type: "heard", word });
  }

  /** Typed input: the words of one sentence at once, spaced as if spoken. */
  typed(words: string[], nowMs: number): void {
    words.forEach((w, i) => {
      const end = nowMs - (words.length - 1 - i) * 300;
      this.word(w, end - 250, end);
    });
  }
}
