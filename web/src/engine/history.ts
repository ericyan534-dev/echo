/** "Words I looked for": kept on this device only, cleared with one button. */
import { CUE_NAMES, type PracticeEntry } from "./practice";

export interface HistoryEntry {
  word: string;
  /** "found": the person said yes or chose it; "no": they said no to it;
   * "none": Echo ran out of guesses. */
  outcome: "found" | "no" | "none";
  sentence: string;
  at: number;
}

const KEY = "echo.history.v1";
const LIMIT = 200;

export function readHistory(store: Storage = localStorage): HistoryEntry[] {
  try {
    const raw = store.getItem(KEY);
    const list = raw ? (JSON.parse(raw) as HistoryEntry[]) : [];
    return Array.isArray(list) ? list : [];
  } catch {
    return [];
  }
}

export function addHistory(entry: HistoryEntry, store: Storage = localStorage): HistoryEntry[] {
  const next = [entry, ...readHistory(store)].slice(0, LIMIT);
  try {
    store.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage full or private mode: the entry lasts for this visit */
  }
  return next;
}

/** Remove the newest entry for this word and outcome (an undone Yes). */
export function removeLatest(word: string, outcome: HistoryEntry["outcome"], store: Storage = localStorage): HistoryEntry[] {
  const list = readHistory(store);
  const i = list.findIndex((e) => e.word === word && e.outcome === outcome);
  if (i < 0) return list;
  const next = [...list.slice(0, i), ...list.slice(i + 1)];
  try {
    store.setItem(KEY, JSON.stringify(next));
  } catch {
    /* storage full or private mode */
  }
  return next;
}

export function clearHistory(store: Storage = localStorage): void {
  try {
    store.removeItem(KEY);
  } catch {
    /* nothing to clear */
  }
}

const OUTCOME_WORDS: Record<HistoryEntry["outcome"], string> = {
  found: "Yes, that was the word",
  no: "No, a different word",
  none: "Echo ran out of guesses",
};
export const outcomeText = (o: HistoryEntry["outcome"]): string => OUTCOME_WORDS[o];

/** Short marks for the screen: a check or a cross with a word beside it. */
const MARKS: Record<HistoryEntry["outcome"], string> = { found: "Yes", no: "No", none: "No more guesses" };
export const outcomeMark = (o: HistoryEntry["outcome"]): string => MARKS[o];

export const practiceText = (cue: PracticeEntry["cue"]): string =>
  cue ? "Practised and said it" : "Practised, stopped before saying it";

/** A CSV a therapist can open in any spreadsheet: one row per word offered and
 * per practice, oldest first. The last column names the cue on screen when the
 * person said a practised word. */
export function historyCsv(entries: HistoryEntry[], practice: PracticeEntry[] = []): string {
  const cell = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const rows: [number, string[]][] = [
    ...entries.map((e): [number, string[]] => [e.at, [e.word, outcomeText(e.outcome), e.sentence, ""]]),
    ...practice.map((p): [number, string[]] => [p.at, [p.word, practiceText(p.cue), "", p.cue ? CUE_NAMES[p.cue] : ""]]),
  ];
  const lines = rows
    .sort((a, b) => a[0] - b[0])
    .map(([at, r]) => [new Date(at).toISOString(), ...r].map(cell).join(","));
  return ["time,word,what happened,sentence,cue", ...lines].join("\n") + "\n";
}

/** Everything Echo keeps in this browser: history, My words and settings. */
export function eraseEverything(store: Storage = localStorage): void {
  for (const key of Object.keys(store)) if (key.startsWith("echo.")) store.removeItem(key);
}
