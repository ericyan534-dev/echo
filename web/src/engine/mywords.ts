/** "My words": names and things the person often reaches for, kept on this
 * device, sorted by kind, and sent to their own session only as hints. */

export type Kind = "person" | "place" | "food" | "medicine" | "other";
export const KINDS: { kind: Kind; label: string }[] = [
  { kind: "person", label: "People" },
  { kind: "place", label: "Places" },
  { kind: "food", label: "Food and drink" },
  { kind: "medicine", label: "Medicines" },
  { kind: "other", label: "Other" },
];

export interface MyWord {
  word: string;
  /** Optional: who or what it is ("my daughter", "the dog"). */
  note: string;
  kind: Kind;
}

const KEY = "echo.mywords.v1";
export const MAX_WORDS = 200;
const isKind = (k: unknown): k is Kind => KINDS.some((x) => x.kind === k);

export function normalizeMyWords(raw: unknown): MyWord[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((w): w is Record<string, unknown> => !!w && typeof (w as { word?: unknown }).word === "string")
    .map((w) => ({
      word: String(w.word).trim().slice(0, 40),
      note: typeof w.note === "string" ? w.note.slice(0, 60) : "",
      kind: isKind(w.kind) ? w.kind : "other",
    }))
    .filter((w) => w.word)
    .slice(0, MAX_WORDS);
}

export function readMyWords(store: Storage = localStorage): MyWord[] {
  try {
    return normalizeMyWords(JSON.parse(store.getItem(KEY) ?? "[]"));
  } catch {
    return [];
  }
}

export function saveMyWords(list: MyWord[], store: Storage = localStorage): void {
  try {
    store.setItem(KEY, JSON.stringify(list.slice(0, MAX_WORDS)));
  } catch {
    /* storage full or private mode */
  }
}

export const hasMyWord = (list: MyWord[], word: string): boolean =>
  list.some((x) => x.word.toLowerCase() === word.trim().toLowerCase());

export function addMyWord(list: MyWord[], word: string, note: string, kind: Kind = "other"): MyWord[] {
  const w = word.trim().slice(0, 40);
  if (!w || hasMyWord(list, w)) return list;
  return [{ word: w, note: note.trim().slice(0, 60), kind }, ...list].slice(0, MAX_WORDS);
}

/** Words of one kind (or all), matching a search on the word or its note. */
export function filterMyWords(list: MyWord[], kind: Kind | "all", query: string): MyWord[] {
  const q = query.trim().toLowerCase();
  return list.filter(
    (w) => (kind === "all" || w.kind === kind) && (!q || w.word.toLowerCase().includes(q) || w.note.toLowerCase().includes(q)),
  );
}

/** What goes to the server: the words alone. */
export const hintsOf = (list: MyWord[]): string[] => list.map((w) => w.word);
