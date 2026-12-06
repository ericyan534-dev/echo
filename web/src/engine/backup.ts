/** One file holding everything Echo keeps on this device, so a family member
 * can set up a second phone or keep a copy. */
import { normalizeMyWords } from "./mywords";
import { normalizeCard, normalizePhrases } from "./phrases";
import { normalizePractice } from "./practice";

export const BACKUP_FORMAT = "echo-backup";
const KEYS = {
  settings: "echo.settings.v1",
  myWords: "echo.mywords.v1",
  phrases: "echo.phrases.v1",
  card: "echo.card.v1",
  history: "echo.history.v1",
  practice: "echo.practice.v1",
} as const;

export interface Backup {
  format: typeof BACKUP_FORMAT;
  version: 1;
  savedAt: string;
  settings: unknown;
  myWords: unknown;
  phrases: unknown;
  card: unknown;
  history: unknown;
  practice?: unknown;
}

function parse(store: Storage, key: string): unknown {
  try {
    const raw = store.getItem(key);
    return raw === null ? null : JSON.parse(raw);
  } catch {
    return null;
  }
}

export function makeBackup(store: Storage = localStorage, now = new Date()): Backup {
  return {
    format: BACKUP_FORMAT,
    version: 1,
    savedAt: now.toISOString(),
    settings: parse(store, KEYS.settings),
    myWords: parse(store, KEYS.myWords),
    phrases: parse(store, KEYS.phrases),
    card: parse(store, KEYS.card),
    history: parse(store, KEYS.history),
    practice: parse(store, KEYS.practice),
  };
}

export interface Restored {
  myWords: number;
  phrases: number;
  history: number;
  practice: number;
  card: boolean;
  settings: boolean;
}

/** Restore from a backup file's text. Throws with a plain message when the
 * file is something else. Only Echo's own keys are written. */
export function restoreBackup(text: string, store: Storage = localStorage): Restored {
  let data: Partial<Backup>;
  try {
    data = JSON.parse(text) as Partial<Backup>;
  } catch {
    throw new Error("This file is something other than an Echo backup.");
  }
  if (!data || data.format !== BACKUP_FORMAT) throw new Error("This file is something other than an Echo backup.");
  const words = normalizeMyWords(data.myWords);
  const phrases = data.phrases === null || data.phrases === undefined ? null : normalizePhrases(data.phrases);
  const history = Array.isArray(data.history)
    ? data.history.filter(
        (e) => e && typeof e.word === "string" && typeof e.at === "number" && ["found", "no", "none"].includes(e.outcome),
      )
    : [];
  store.setItem(KEYS.myWords, JSON.stringify(words));
  if (phrases) store.setItem(KEYS.phrases, JSON.stringify(phrases));
  store.setItem(KEYS.history, JSON.stringify(history.slice(0, 200)));
  const practice = normalizePractice(data.practice);
  store.setItem(KEYS.practice, JSON.stringify(practice));
  const hasCard = !!data.card && typeof data.card === "object";
  if (hasCard) store.setItem(KEYS.card, JSON.stringify(normalizeCard(data.card)));
  const hasSettings = !!data.settings && typeof data.settings === "object";
  if (hasSettings) store.setItem(KEYS.settings, JSON.stringify(data.settings));
  return { myWords: words.length, phrases: phrases?.length ?? 0, history: history.length, practice: practice.length, card: hasCard, settings: hasSettings };
}
