/** "Words I looked for": kept on this device only, cleared with one button. */

export interface HistoryEntry {
  word: string;
  /** "found": the person said yes or chose it; "none": nothing fitted. */
  outcome: "found" | "none";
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

export function clearHistory(store: Storage = localStorage): void {
  try {
    store.removeItem(KEY);
  } catch {
    /* nothing to clear */
  }
}
