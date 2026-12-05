import { useCallback, useRef, useState } from "preact/hooks";
import { choose, dismiss, emptyCards, onPrediction, sayNo, sayYes, type CardState } from "../engine/cards";
import type { Driver } from "../engine/driver";
import type { PredictionMsg } from "../engine/protocol";
import { SpokenOutput } from "../engine/output";

const voice = new SpokenOutput();

export interface Outcome {
  word: string;
  found: boolean;
  sentence: string;
}

/** Card state plus the actions every screen shares. Each action also tells
 * the server, so the visitor's own session knows what was said about it. */
export function useCards(opts: {
  speakAutomatically: boolean;
  voiceRate: number;
  now(): number;
  onOutcome?(o: Outcome): void;
}) {
  const [cards, setCards] = useState<CardState>(emptyCards);
  const ref = useRef(cards);
  ref.current = cards;
  const driver = useRef<Driver | null>(null);
  voice.setRate(opts.voiceRate);

  const update = (next: CardState) => {
    ref.current = next;
    setCards(next);
  };

  const receive = useCallback(
    (msg: PredictionMsg) => {
      const before = ref.current.current;
      const next = onPrediction(ref.current, msg);
      update(next);
      const after = next.current;
      if (after?.status === "no" && before?.status !== "no") {
        opts.onOutcome?.({ word: before?.word ?? after.word, found: false, sentence: after.fragment });
      }
      if (after && after !== before && (!before || after.id !== before.id || after.word !== before.word)) {
        driver.current?.suggestionShown(opts.now());
        if (opts.speakAutomatically && after.status === "open") voice.present(after.word);
      }
    },
    [opts.speakAutomatically, opts.now, opts.onOutcome],
  );

  const confirm = (next: CardState) => {
    update(next);
    const card = next.current;
    if (!card) return;
    driver.current?.accept(card.word);
    opts.onOutcome?.({ word: card.word, found: true, sentence: card.fragment });
  };

  return {
    cards,
    driver,
    receive,
    reset: () => update(emptyCards),
    hear: (word: string) => {
      voice.present(word);
      driver.current?.heard(word);
    },
    speaking: () => voice.speaking,
    yes: () => confirm(sayYes(ref.current)),
    choose: (w: string) => confirm(choose(ref.current, w)),
    no: () => {
      const { state, rejected } = sayNo(ref.current);
      update(state);
      if (rejected.length) driver.current?.reject(rejected);
    },
    dismiss: () => update(dismiss(ref.current)),
  };
}
