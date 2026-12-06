/** "Words I looked for": kept on this device only, cleared with one button. */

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

/** A CSV a therapist can open in any spreadsheet: one row per word, oldest first. */
export function historyCsv(entries: HistoryEntry[]): string {
  const cell = (v: string) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const rows = [...entries]
    .sort((a, b) => a.at - b.at)
    .map((e) => [new Date(e.at).toISOString(), e.word, outcomeText(e.outcome), e.sentence].map(cell).join(","));
  return ["time,word,outcome,sentence", ...rows].join("\n") + "\n";
}

/** Everything Echo keeps in this browser: history, My words and settings. */
export function eraseEverything(store: Storage = localStorage): void {
  for (const key of Object.keys(store)) if (key.startsWith("echo.")) store.removeItem(key);
}
