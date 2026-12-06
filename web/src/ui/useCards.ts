import { useCallback, useRef, useState } from "preact/hooks";
import { choose, dismiss, emptyCards, onPrediction, sayNo, sayYes, undoYes, type CardState } from "../engine/cards";
import { removeLatest } from "../engine/history";
import type { Driver } from "../engine/driver";
import type { PredictionMsg } from "../engine/protocol";
import { SpokenOutput } from "../engine/output";
import { speak } from "./speak";

const voice = new SpokenOutput();

export interface Outcome {
  word: string;
  outcome: "found" | "no" | "none";
  sentence: string;
}

/** Card state plus the actions every screen shares. Each action also tells
 * the server, so the visitor's own session knows what was said about it. */
export function useCards(opts: {
  hint: "first-sound" | "word" | "spoken";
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
        opts.onOutcome?.({ word: before?.word ?? after.word, outcome: "none", sentence: after.fragment });
      }
      if (after && after !== before && (!before || after.id !== before.id || after.word !== before.word)) {
        driver.current?.suggestionShown(opts.now());
        if (opts.hint === "spoken" && after.status === "open") speak(after.word, opts.voiceRate);
      }
    },
    [opts.hint, opts.now, opts.onOutcome],
  );

  const confirm = (next: CardState) => {
    update(next);
    const card = next.current;
    if (!card) return;
    driver.current?.accept(card.word);
    opts.onOutcome?.({ word: card.word, outcome: "found", sentence: card.fragment });
  };

  return {
    cards,
    driver,
    receive,
    reset: () => update(emptyCards),
    hear: (word: string) => {
      speak(word, opts.voiceRate);
      driver.current?.heard(word);
    },
    speaking: () => voice.speaking,
    yes: () => confirm(sayYes(ref.current)),
    choose: (w: string) => confirm(choose(ref.current, w)),
    no: () => {
      const said = ref.current.current;
      const { state, rejected } = sayNo(ref.current);
      update(state);
      if (rejected.length) {
        driver.current?.reject(rejected);
        if (said) opts.onOutcome?.({ word: said.word, outcome: "no", sentence: said.fragment });
      }
    },
    dismiss: () => update(dismiss(ref.current)),
    /** Take back a Yes: the card reopens, the server forgets the sentence, and History drops it. */
    undo: () => {
      const card = ref.current.current;
      if (!card || card.status !== "yes") return;
      update(undoYes(ref.current));
      driver.current?.unaccept(card.word);
      removeLatest(card.word, "found");
    },
  };
}
