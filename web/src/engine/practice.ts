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

/** What each cue is called wherever it is shown or printed. */
export const CUE_NAMES: Record<Step, string> = {
  sentence: "the sentence",
  sound: "the first sound",
  word: "hearing the word",
};

/** The cues practice offers, in the order chosen in Settings: from the least
 * help (the sentence) or from the most (the whole word). Never empty. */
export function practiceSteps(cues: readonly Step[], order: "least" | "most"): Step[] {
  const on = STEPS.filter((s) => cues.includes(s));
  const steps = on.length ? on : (["word"] as Step[]);
  return order === "most" ? [...steps].reverse() : steps;
}

export function normalizeCues(v: unknown): Step[] {
  const list = Array.isArray(v) ? STEPS.filter((s) => v.includes(s)) : [];
  return list.length ? list : [...STEPS];
}

/** One time a word was practised: the cue on screen when the person said it,
 * or null when they stopped before saying it. */
export interface PracticeEntry {
  word: string;
  cue: Step | null;
  at: number;
}

const PRACTICE_KEY = "echo.practice.v1";
const PRACTICE_LIMIT = 300;

export function normalizePractice(v: unknown): PracticeEntry[] {
  if (!Array.isArray(v)) return [];
  return v
    .filter(
      (e) =>
        e &&
        typeof e.word === "string" &&
        e.word.trim() &&
        typeof e.at === "number" &&
        (e.cue === null || STEPS.includes(e.cue)),
    )
    .map((e) => ({ word: String(e.word).slice(0, 60), cue: e.cue as Step | null, at: e.at as number }))
    .slice(0, PRACTICE_LIMIT);
}

export function readPractice(store: Storage = localStorage): PracticeEntry[] {
  try {
    return normalizePractice(JSON.parse(store.getItem(PRACTICE_KEY) ?? "[]"));
  } catch {
    return [];
  }
}

export function addPractice(entry: PracticeEntry, store: Storage = localStorage): PracticeEntry[] {
  const next = [entry, ...readPractice(store)].slice(0, PRACTICE_LIMIT);
  try {
    store.setItem(PRACTICE_KEY, JSON.stringify(next));
  } catch {
    /* storage full or private mode */
  }
  return next;
}

export function clearPractice(store: Storage = localStorage): void {
  try {
    store.removeItem(PRACTICE_KEY);
  } catch {
    /* nothing to clear */
  }
}

/** For one word: how many times it was practised and, the last time the
 * person said it, which cue was on screen. */
export function practiceOf(log: PracticeEntry[], word: string): { times: number; cue: Step | null } {
  const mine = log.filter((e) => e.word.toLowerCase() === word.toLowerCase());
  const said = mine.find((e) => e.cue !== null);
  return { times: mine.length, cue: said?.cue ?? null };
}

export function cueFor(word: string, sentence: string, step: Step): string {
  if (step === "sentence") return sentence ? `${sentence} …` : "Say the word you were looking for.";
  if (step === "sound") return `${firstSound(word)}…`;
  return word;
}
