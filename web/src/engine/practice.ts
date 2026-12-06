import { firstSound } from "./cue";
import type { HistoryEntry } from "./history";

/** A word the person keeps reaching for: how often Echo offered it, and the
 * last sentence it finished. */
export interface StuckWord {
  word: string;
  times: number;
  found: number;
  sentence: string;
  last: number;
}

/** Words offered more than once, or confirmed at least once, most frequent first. */
export function stuckWords(entries: HistoryEntry[], limit = 12): StuckWord[] {
  const by = new Map<string, StuckWord>();
  for (const e of entries) {
    const key = e.word.toLowerCase();
    const s = by.get(key) ?? { word: e.word, times: 0, found: 0, sentence: "", last: 0 };
    s.times += 1;
    if (e.outcome === "found") s.found += 1;
    if (e.at >= s.last) {
      s.last = e.at;
      if (e.sentence) s.sentence = e.sentence;
    }
    by.set(key, s);
  }
  return [...by.values()]
    .filter((s) => s.found > 0 || s.times > 1)
    .sort((a, b) => b.times - a.times || b.last - a.last)
    .slice(0, limit);
}

/** The cue ladder for practising one word: the sentence with a gap, then the
 * first sound, then the whole word (spoken). */
export type Step = "sentence" | "sound" | "word";
export const STEPS: Step[] = ["sentence", "sound", "word"];

export function cueFor(word: string, sentence: string, step: Step): string {
  if (step === "sentence") return sentence ? `${sentence} …` : "Say the word you were looking for.";
  if (step === "sound") return `${firstSound(word)}…`;
  return word;
}
