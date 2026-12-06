/** Phrases in named groups, the person's order kept. Quick comes first; its
 * first four are the row on Listen. Built-in groups stay (they can be
 * emptied); groups the person makes can be removed. Kept on this device. */
import { DEFAULT_PHRASES, MAX_PHRASES, normalizePhrases } from "./phrases";

export interface Group {
  id: string;
  name: string;
  phrases: string[];
  own: boolean;
}
export type Book = Group[];

const KEY = "echo.phrasebook.v1";
const OLD_KEY = "echo.phrases.v1";
export const MAX_GROUPS = 12;

export const DEFAULT_BOOK: Book = [
  { id: "quick", name: "Quick", own: false, phrases: [...DEFAULT_PHRASES] },
  {
    id: "needs",
    name: "Needs",
    own: false,
    phrases: [
      "I need the bathroom.",
      "I’m thirsty.",
      "I’m hungry.",
      "I need my medicine.",
      "I’m cold.",
      "I’m tired. I need a rest.",
      "Please help me with this.",
    ],
  },
  {
    id: "feelings",
    name: "Feelings",
    own: false,
    phrases: ["I’m fine.", "I’m worried.", "I’m frustrated.", "I’m in pain.", "I’m not feeling well.", "I’m happy to see you."],
  },
  {
    id: "people",
    name: "People",
    own: false,
    phrases: ["Can you call my family?", "Who is that?", "Please talk to me, not about me.", "Tell them I said hello."],
  },
  {
    id: "out",
    name: "Out and about",
    own: false,
    phrases: ["A coffee, please.", "How much is it?", "Can I pay by card?", "Where is the bathroom?", "Can you show me on a map?"],
  },
];

const fresh = (): Book => DEFAULT_BOOK.map((g) => ({ ...g, phrases: [...g.phrases] }));

/** Any stored shape to a valid book: unknown groups dropped, built-ins restored
 * if missing, phrases trimmed and de-duplicated within a group. */
export function normalizeBook(raw: unknown): Book {
  if (!Array.isArray(raw)) return fresh();
  const out: Book = [];
  for (const g of raw) {
    if (!g || typeof g !== "object") continue;
    const r = g as Record<string, unknown>;
    const builtIn = DEFAULT_BOOK.find((d) => d.id === r.id);
    const name = builtIn ? builtIn.name : typeof r.name === "string" ? r.name.trim().slice(0, 30) : "";
    const id = typeof r.id === "string" ? r.id.slice(0, 40) : "";
    if (!id || !name || out.some((x) => x.id === id)) continue;
    out.push({ id, name, own: !builtIn, phrases: normalizePhrases(r.phrases) });
  }
  for (const d of DEFAULT_BOOK) if (!out.some((g) => g.id === d.id)) out.push({ ...d, phrases: [...d.phrases] });
  // Quick always leads: it feeds the row on Listen.
  out.sort((a, b) => (a.id === "quick" ? -1 : b.id === "quick" ? 1 : 0));
  return out.slice(0, MAX_GROUPS);
}

/** The old single list becomes Quick; the other groups arrive with their starters. */
export function migrateFlat(list: unknown): Book {
  const book = fresh();
  book[0].phrases = normalizePhrases(list);
  return book;
}

export function readBook(store: Storage = localStorage): Book {
  try {
    const raw = store.getItem(KEY);
    if (raw !== null) return normalizeBook(JSON.parse(raw));
    const old = store.getItem(OLD_KEY);
    if (old !== null) return migrateFlat(JSON.parse(old));
  } catch {
    /* unreadable: start from the defaults */
  }
  return fresh();
}

export function saveBook(book: Book, store: Storage = localStorage): void {
  try {
    store.setItem(KEY, JSON.stringify(normalizeBook(book)));
  } catch {
    /* storage full or private mode */
  }
}

export const quickOf = (book: Book): string[] => book.find((g) => g.id === "quick")?.phrases ?? [];

const mapGroup = (book: Book, id: string, f: (g: Group) => Group): Book => book.map((g) => (g.id === id ? f(g) : g));

export function addTo(book: Book, id: string, phrase: string): Book {
  const t = phrase.trim().slice(0, 200);
  if (!t) return book;
  return mapGroup(book, id, (g) => (g.phrases.includes(t) ? g : { ...g, phrases: [...g.phrases, t].slice(0, MAX_PHRASES) }));
}

export function removeFrom(book: Book, id: string, phrase: string): Book {
  return mapGroup(book, id, (g) => ({ ...g, phrases: g.phrases.filter((p) => p !== phrase) }));
}

function shift<T>(list: T[], i: number, delta: number): T[] {
  const j = i + delta;
  if (i < 0 || j < 0 || j >= list.length) return list;
  const next = [...list];
  [next[i], next[j]] = [next[j], next[i]];
  return next;
}

/** Move a phrase one place earlier (-1) or later (+1) in its group. */
export function movePhrase(book: Book, id: string, phrase: string, delta: -1 | 1): Book {
  return mapGroup(book, id, (g) => ({ ...g, phrases: shift(g.phrases, g.phrases.indexOf(phrase), delta) }));
}

/** Move a group one place earlier or later; Quick stays first. */
export function moveGroup(book: Book, id: string, delta: -1 | 1): Book {
  const i = book.findIndex((g) => g.id === id);
  if (i <= 0 || i + delta <= 0) return book;
  return shift(book, i, delta);
}

export function addGroup(book: Book, name: string, now = Date.now()): Book {
  const n = name.trim().slice(0, 30);
  if (!n || book.length >= MAX_GROUPS || book.some((g) => g.name.toLowerCase() === n.toLowerCase())) return book;
  return [...book, { id: `own-${now.toString(36)}`, name: n, own: true, phrases: [] }];
}

export function removeGroup(book: Book, id: string): Book {
  return book.filter((g) => !(g.id === id && g.own));
}

/** Phrases the person wrote themselves, for the backup reminder. */
export function ownPhraseCount(book: Book): number {
  return book.reduce(
    (n, g) => n + g.phrases.filter((p) => !DEFAULT_BOOK.some((d) => d.phrases.includes(p))).length,
    0,
  ) + book.filter((g) => g.own).length;
}
