import { useState } from "preact/hooks";
import { clearHistory, readHistory, type HistoryEntry } from "../engine/history";
import { SpokenOutput } from "../engine/output";
import { Back, Speaker, Trash } from "./icons";
import type { Settings } from "./settings";
import { tint } from "./WordStage";

const voice = new SpokenOutput();
const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function History({ settings, onHome, onListen }: { settings: Settings; onHome(): void; onListen(): void }) {
  const [entries, setEntries] = useState<HistoryEntry[]>(readHistory);
  const [confirming, setConfirming] = useState(false);
  voice.setRate(settings.voiceRate);

  return (
    <main class="page listen" id="main">
      <a
        href="/"
        class="back"
        onClick={(e) => {
          e.preventDefault();
          onHome();
        }}
      >
        <Back size={20} /> <span>Echo</span>
      </a>
      <h1>Words I looked for</h1>
      <p class="lede">
        The words you looked for while Echo listened, newest first. They are kept in this browser on this device only, so a
        therapist or family member can look through them with you.
      </p>
      {entries.length ? (
        <>
          <ol class="history">
            {entries.map((e) => (
              <li key={`${e.at}-${e.word}`} class="history-row">
                <button
                  type="button"
                  class={`cell history-word tint-${e.outcome === "found" ? tint(e.word) : "none"}`}
                  onClick={() => voice.present(e.word)}
                  aria-label={`${e.word}. Tap to hear it.`}
                >
                  <span class="cell-word">{e.word}</span>
                  <span class="cell-hint">
                    <Speaker size={18} /> Tap to hear it
                  </span>
                </button>
                <div class="history-detail">
                  <p class="history-sentence">{e.sentence ? `${e.sentence} …` : ""}</p>
                  <p class="fine history-when">
                    {e.outcome === "found" ? "Found" : "Still looking"} · {when.format(new Date(e.at))}
                  </p>
                </div>
              </li>
            ))}
          </ol>
          <div class="actions">
            {confirming ? (
              <>
                <button
                  type="button"
                  class="btn btn-primary"
                  onClick={() => {
                    clearHistory();
                    setEntries([]);
                    setConfirming(false);
                  }}
                >
                  <Trash /> <span>Yes, clear all {entries.length} words</span>
                </button>
                <button type="button" class="btn btn-quiet" onClick={() => setConfirming(false)}>
                  <Back /> <span>Keep them</span>
                </button>
              </>
            ) : (
              <button type="button" class="btn btn-quiet" onClick={() => setConfirming(true)}>
                <Trash /> <span>Clear this list</span>
              </button>
            )}
          </div>
        </>
      ) : (
        <div class="actions">
          <p class="notice">The list is empty so far. Words appear here once you say Yes to one while Echo listens.</p>
          <button type="button" class="btn btn-primary btn-big" onClick={onListen}>
            <span>Start listening</span>
          </button>
        </div>
      )}
    </main>
  );
}
