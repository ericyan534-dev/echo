import { useState } from "preact/hooks";
import { photoFor, useMedia } from "./media";
import type { Card, CardState } from "../engine/cards";
import { firstSound } from "../engine/cue";
import { Check, Cross, Speaker } from "./icons";

/** Colour a card the way a communication board colours a cell: names and
 * places in yellow, other words in orange. */
export function tint(word: string): "name" | "thing" {
  return /^[A-Z]/.test(word) ? "name" : "thing";
}

interface Props {
  cards: CardState;
  /** A word to show at rest, before anything has played. */
  preview?: string;
  /** "first-sound" shows only the start of each new word until it is tapped. */
  hint?: "first-sound" | "word" | "spoken";
  waitingLabel: string;
  onHear(word: string): void;
  onYes(): void;
  onNo(): void;
  onChoose(word: string): void;
}

export function WordStage({ cards, preview, hint = "word", waitingLabel, onHear, onYes, onNo, onChoose }: Props) {
  const card = cards.current;
  return (
    <div class="stage">
      <div class="stage-main" aria-live="polite" aria-atomic="true">
        {card ? (
          <MainCard key={card.id} card={card} asking={cards.asking} onHear={onHear} cueFirst={hint === "first-sound"} />
        ) : preview ? (
          <button
            type="button"
            class={`card card-preview tint-${tint(preview)}`}
            onClick={() => onHear(preview)}
            aria-label={`${preview}. Tap to hear it.`}
          >
            <span class="card-label">The word Echo found in this example</span>
            <span class="card-word" style={{ "--len": Math.max(5, preview.length) }}>
              {preview}
            </span>
            <span class="card-hear">
              <Speaker /> Tap to hear it
            </span>
          </button>
        ) : (
          <div class="card card-empty">
            <p class="card-wait">{waitingLabel}</p>
          </div>
        )}
      </div>
      {card && card.alternates.length > 0 && card.status === "open" ? (
        <div class="alternates" role="group" aria-label="Other guesses">
          {card.alternates.map((w) => (
            <button key={w} type="button" class={`cell cell-small tint-${tint(w)}`} onClick={() => onChoose(w)}>
              <span class="cell-word">{w}</span>
              <span class="cell-hint">This one</span>
            </button>
          ))}
        </div>
      ) : null}
      {card && card.status === "open" ? (
        <div class="answer" role="group" aria-label="Is this the word?">
          <button type="button" class="btn btn-yes" onClick={onYes}>
            <Check /> <span>Yes, that’s it</span>
          </button>
          <button type="button" class="btn btn-no" onClick={onNo} disabled={cards.asking}>
            <Cross /> <span>{cards.asking ? "Thinking again" : "No, try again"}</span>
          </button>
        </div>
      ) : null}
      {cards.recent.length > 0 ? (
        <div class="recent">
          <h3 class="recent-title">Earlier words</h3>
          <ul>
            {cards.recent.map((c) => (
              <li key={c.id}>
                <button type="button" class="recent-word" onClick={() => onHear(c.word)}>
                  <Speaker size={18} /> <span>{c.word}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

function MainCard({ card, asking, onHear, cueFirst }: {
  card: Card;
  asking: boolean;
  onHear(w: string): void;
  cueFirst: boolean;
}) {
  useMedia();
  // The cueing ladder: the first sound, then the whole word, then the word aloud.
  const [shown, setShown] = useState(!cueFirst || card.status !== "open");
  if (!shown) {
    const cue = firstSound(card.word);
    return (
      <button
        type="button"
        class={`card tint-${tint(card.word)}`}
        onClick={() => setShown(true)}
        aria-label={`It starts with ${cue}. Tap to see the whole word.`}
      >
        <span class="card-label">It starts with</span>
        <span class="card-word" style={{ "--len": 5 }}>
          {cue}…
        </span>
        <span class="card-hear">Tap to see the whole word</span>
      </button>
    );
  }
  const label =
    card.status === "yes" ? "The word" : card.status === "no" ? "Echo has run out of guesses for this one" : "Echo’s guess";
  return (
    <button
      type="button"
      key={card.id}
      class={`card tint-${tint(card.word)} is-${card.status}${asking ? " is-asking" : ""}`}
      onClick={() => onHear(card.word)}
      aria-label={`${card.word}. Tap to hear it.`}
    >
      {photoFor(card.word) ? <img class="card-photo" src={photoFor(card.word)} alt="" /> : null}
      <span class="card-label">{label}</span>
      <span class="card-word" style={{ "--len": Math.max(5, card.word.length) }}>
        {card.word}
      </span>
      <span class="card-hear">
        <Speaker /> Tap to hear it
      </span>
    </button>
  );
}
