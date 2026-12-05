/** "My words": names and things the person often reaches for, kept on this
 * device and sent to their own session only as hints. */

export interface MyWord {
  word: string;
  /** Optional: who or what it is ("my daughter", "the dog"). */
  note: string;
}

const KEY = "echo.mywords.v1";
export const MAX_WORDS = 50;

export function readMyWords(store: Storage = localStorage): MyWord[] {
  try {
    const list = JSON.parse(store.getItem(KEY) ?? "[]") as MyWord[];
    return Array.isArray(list) ? list.filter((w) => w && typeof w.word === "string") : [];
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

export function addMyWord(list: MyWord[], word: string, note: string): MyWord[] {
  const w = word.trim().slice(0, 40);
  if (!w || list.some((x) => x.word.toLowerCase() === w.toLowerCase())) return list;
  return [{ word: w, note: note.trim().slice(0, 60) }, ...list].slice(0, MAX_WORDS);
}

/** What goes to the server: the words alone. */
export const hintsOf = (list: MyWord[]): string[] => list.map((w) => w.word);
