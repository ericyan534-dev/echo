/** Quick phrases the person can tap to have spoken, and their own card for
 * people they meet. Both stay on this device. */

const PHRASES_KEY = "echo.phrases.v1";
const CARD_KEY = "echo.card.v1";
export const MAX_PHRASES = 60;

export const DEFAULT_PHRASES = [
  "Please give me a moment.",
  "I have aphasia. I know what I want to say.",
  "Can you say that again, slowly?",
  "Yes.",
  "No.",
  "I don't know.",
  "Can you write it down?",
  "Thank you.",
];

export function readPhrases(store: Storage = localStorage): string[] {
  try {
    const raw = store.getItem(PHRASES_KEY);
    if (raw === null) return [...DEFAULT_PHRASES];
    return normalizePhrases(JSON.parse(raw));
  } catch {
    return [...DEFAULT_PHRASES];
  }
}

export function normalizePhrases(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const p of raw) {
    const t = typeof p === "string" ? p.trim().slice(0, 200) : "";
    if (t && !out.includes(t)) out.push(t);
  }
  return out.slice(0, MAX_PHRASES);
}

export function savePhrases(list: string[], store: Storage = localStorage): void {
  try {
    store.setItem(PHRASES_KEY, JSON.stringify(normalizePhrases(list)));
  } catch {
    /* storage full or private mode */
  }
}

/** The phrases shown on Listen: the first few, which the person orders. */
export const quickPhrases = (list: string[], n = 4): string[] => list.slice(0, n);

export function addPhrase(list: string[], phrase: string): string[] {
  const t = phrase.trim().slice(0, 200);
  if (!t || list.includes(t)) return list;
  return [...list, t].slice(0, MAX_PHRASES);
}

export interface MyCard {
  name: string;
  message: string;
  contactName: string;
  contactPhone: string;
}

export const DEFAULT_CARD: MyCard = {
  name: "",
  message:
    "I have aphasia. I know what I want to say, but finding words is hard. Please give me time, ask questions I can answer with yes or no, and let me point or write.",
  contactName: "",
  contactPhone: "",
};

export function normalizeCard(raw: unknown): MyCard {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const s = (v: unknown, n: number, fallback = "") => (typeof v === "string" ? v.slice(0, n) : fallback);
  return {
    name: s(r.name, 60),
    message: s(r.message, 400, DEFAULT_CARD.message) || DEFAULT_CARD.message,
    contactName: s(r.contactName, 60),
    contactPhone: s(r.contactPhone, 30).replace(/[^0-9+()\-\s]/g, ""),
  };
}

export function readCard(store: Storage = localStorage): MyCard {
  try {
    return normalizeCard(JSON.parse(store.getItem(CARD_KEY) ?? "{}"));
  } catch {
    return { ...DEFAULT_CARD };
  }
}

export function saveCard(card: MyCard, store: Storage = localStorage): void {
  try {
    store.setItem(CARD_KEY, JSON.stringify(normalizeCard(card)));
  } catch {
    /* storage full or private mode */
  }
}

/** What the card says aloud, in order. */
export function cardSpeech(card: MyCard): string {
  const parts = [card.name ? `My name is ${card.name}.` : "", card.message];
  if (card.contactName || card.contactPhone)
    parts.push(`If I need help, please call ${card.contactName || "this number"}${card.contactPhone ? `, ${card.contactPhone}` : ""}.`);
  return parts.filter(Boolean).join(" ");
}

/** The card as the full-screen message for someone the person has just met. */
export function cardShown(card: MyCard): {
  lead: string;
  text: string;
  speech: string;
  contact?: { label: string; phone: string };
  tint: "name";
} {
  const contact =
    card.contactName || card.contactPhone
      ? { label: `If I need help, please call ${card.contactName || "this number"}${card.contactPhone ? ":" : "."}`, phone: card.contactPhone }
      : undefined;
  return { lead: card.name ? `My name is ${card.name}.` : "Hello.", text: card.message, speech: cardSpeech(card), contact, tint: "name" };
}
