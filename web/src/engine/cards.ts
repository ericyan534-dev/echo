import type { PredictionMsg } from "./protocol";

export interface Card {
  id: number;
  word: string;
  alternates: string[];
  fragment: string;
  /** "open" until answered; "yes" when it was the word; "no" when the
   * person said no and nothing else was offered. */
  status: "open" | "yes" | "no";
  /** True while a streamed answer has delivered only its first word. */
  partial: boolean;
}

export interface CardState {
  current: Card | null;
  /** Earlier cards, newest first, at most three. Nothing here expires. */
  recent: Card[];
  rejected: string[];
  /** A "No" is waiting for the server's next guess. */
  asking: boolean;
  nextId: number;
}

export const emptyCards: CardState = { current: null, recent: [], rejected: [], asking: false, nextId: 1 };

function retire(state: CardState): Card[] {
  return state.current ? [state.current, ...state.recent].slice(0, 3) : state.recent;
}

export function onPrediction(state: CardState, msg: PredictionMsg): CardState {
  const words = msg.candidates.map((c) => c.word).filter(Boolean);
  const cur = state.current;
  if (msg.served === "reject") {
    if (!cur) return state;
    const fresh = words.filter((w) => !state.rejected.includes(w));
    if (!fresh.length) return { ...state, asking: false, current: { ...cur, status: "no", alternates: [] } };
    return { ...state, asking: false, current: { ...cur, word: fresh[0], alternates: fresh.slice(1, 3), status: "open" } };
  }
  if (cur && cur.partial && cur.fragment === msg.fragment) {
    // The rest of a streamed answer: keep the word on screen, fill in the alternates.
    const rest = words.filter((w) => w !== cur.word).slice(0, 2);
    return { ...state, current: { ...cur, alternates: rest, partial: !msg.final } };
  }
  if (!words.length) return state;
  const card: Card = {
    id: state.nextId,
    word: words[0],
    alternates: words.slice(1, 3),
    fragment: msg.fragment,
    status: "open",
    partial: !msg.final,
  };
  return { current: card, recent: retire(state), rejected: [], asking: false, nextId: state.nextId + 1 };
}

export function sayYes(state: CardState): CardState {
  if (!state.current) return state;
  return { ...state, current: { ...state.current, status: "yes" } };
}

/** Choose one of the smaller cards: it becomes the answer. */
export function choose(state: CardState, word: string): CardState {
  const cur = state.current;
  if (!cur) return state;
  const alternates = [cur.word, ...cur.alternates.filter((w) => w !== word)].slice(0, 2);
  return { ...state, current: { ...cur, word, alternates, status: "yes" } };
}

/** "No, try again". Returns the new state and every word rejected so far,
 * which the page sends so the next guess excludes all of them. The next
 * alternate moves up at once while the server thinks. */
export function sayNo(state: CardState): { state: CardState; rejected: string[] } {
  const cur = state.current;
  if (!cur || cur.status !== "open" || state.asking) return { state, rejected: [] };
  const rejected = [...state.rejected, cur.word];
  const [next, ...rest] = cur.alternates;
  const current: Card = next
    ? { ...cur, word: next, alternates: rest, status: "open" }
    : { ...cur, status: "open", alternates: [] };
  return { state: { ...state, current, rejected, asking: !next }, rejected };
}

export function dismiss(state: CardState): CardState {
  return { ...state, current: null, recent: retire(state), rejected: [], asking: false };
}

/** Take back a Yes: the card is open again, so No can ask for another word. */
export function undoYes(state: CardState): CardState {
  const cur = state.current;
  if (!cur || cur.status !== "yes") return state;
  return { ...state, current: { ...cur, status: "open" } };
}
