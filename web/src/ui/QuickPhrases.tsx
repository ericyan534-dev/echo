import { useState } from "preact/hooks";
import { quickOf, readBook } from "../engine/phrasebook";
import { cardShown, quickPhrases, readCard } from "../engine/phrases";
import { showFullScreen } from "./showStore";
import { IdCard, Mic, Speaker } from "./icons";
import { photoFor, useMedia, voiceFor } from "./media";
import { speak } from "./speak";

/** The person's first few phrases, one tap each, and their card: on Listen,
 * so nothing means leaving the conversation. */
export function QuickPhrases({ rate, onMore, showCard = true }: { rate: number; onMore(): void; showCard?: boolean }) {
  const [said, setSaid] = useState("");
  const phrases = quickPhrases(quickOf(readBook()));
  useMedia();
  return (
    <section class="quick" aria-labelledby="quick-title">
      <div class="quick-head">
        <h2 id="quick-title" class="recent-title">Quick phrases</h2>
        <a
          href="/phrases"
          class="quick-more"
          onClick={(e) => {
            e.preventDefault();
            onMore();
          }}
        >
          All phrases
        </a>
      </div>
      <ul class="quick-grid">
        {phrases.map((p) => (
          <li key={p}>
            <button type="button" class={`phrase phrase-small${said === p ? " is-said" : ""}`} onClick={() => { setSaid(p); speak(p, rate); }}>
              {photoFor(p) ? <img class="thumb" src={photoFor(p)} alt="" /> : voiceFor(p) ? <Mic size={20} /> : <Speaker size={20} />}
              <span>{p}</span>
            </button>
          </li>
        ))}
        {showCard && <li>
          <button type="button" class="phrase phrase-small phrase-card" onClick={() => showFullScreen(cardShown(readCard()))}>
            <IdCard size={20} />
            <span>Show my card</span>
          </button>
        </li>}
      </ul>
    </section>
  );
}
