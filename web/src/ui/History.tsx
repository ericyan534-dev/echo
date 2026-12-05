import { useState } from "preact/hooks";
import { clearHistory, historyCsv, outcomeText, readHistory, type HistoryEntry } from "../engine/history";
import { SpokenOutput } from "../engine/output";
import { Back, Download, Mic, Printer, Speaker, Trash } from "./icons";
import type { Settings } from "./settings";
import { tint } from "./WordStage";

const voice = new SpokenOutput();
const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function downloadCsv(entries: HistoryEntry[]): void {
  const blob = new Blob([historyCsv(entries)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `echo-words-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function History({ settings, onListen, onErased }: {
  settings: Settings;
  onListen(): void;
  onErased(): void;
}) {
  const [entries, setEntries] = useState<HistoryEntry[]>(readHistory);
  const [confirming, setConfirming] = useState(false);
  voice.setRate(settings.voiceRate);
  const found = entries.filter((e) => e.outcome === "found").length;

  return (
    <main class="page listen" id="main">
      <h1>History</h1>
      <p class="lede">
        Every word Echo offered while you listened, with what you said to it, newest first. It stays in this browser on
        this device; print it or save it as a spreadsheet to share with a therapist.
      </p>
      {entries.length ? (
        <>
          <p class="history-summary">
            {found} found · {entries.length - found} not the word
          </p>
          <div class="actions no-print">
            <button type="button" class="btn btn-quiet" onClick={() => window.print()}>
              <Printer /> <span>Print or save as PDF</span>
            </button>
            <button type="button" class="btn btn-quiet" onClick={() => downloadCsv(entries)}>
              <Download /> <span>Save as a spreadsheet (CSV)</span>
            </button>
          </div>
          <ol class="history">
            {entries.map((e) => (
              <li key={`${e.at}-${e.word}-${e.outcome}`} class="history-row">
                <button
                  type="button"
                  class={`cell history-word tint-${e.outcome === "found" ? tint(e.word) : "none"}`}
                  onClick={() => voice.present(e.word)}
                  aria-label={`${e.word}. Tap to hear it.`}
                >
                  <span class="cell-word">{e.word}</span>
                  <span class="cell-hint no-print">
                    <Speaker size={18} /> Tap to hear it
                  </span>
                </button>
                <div class="history-detail">
                  <p class="history-sentence">{e.sentence ? `${e.sentence} …` : ""}</p>
                  <p class="fine history-when">
                    {outcomeText(e.outcome)} · {when.format(new Date(e.at))}
                  </p>
                </div>
              </li>
            ))}
          </ol>
          <div class="actions no-print">
            {confirming ? (
              <>
                <button
                  type="button"
                  class="btn btn-primary"
                  onClick={() => {
                    clearHistory();
                    setEntries([]);
                    setConfirming(false);
                    onErased();
                  }}
                >
                  <Trash /> <span>Yes, clear all {entries.length} entries</span>
                </button>
                <button type="button" class="btn btn-quiet" onClick={() => setConfirming(false)}>
                  <Back /> <span>Keep them</span>
                </button>
              </>
            ) : (
              <button type="button" class="btn btn-quiet" onClick={() => setConfirming(true)}>
                <Trash /> <span>Clear the history</span>
              </button>
            )}
          </div>
        </>
      ) : (
        <div class="actions">
          <p class="notice">The history is empty so far. Words appear here once Echo offers one while you listen.</p>
          <button type="button" class="btn btn-primary btn-big" onClick={onListen}>
            <Mic /> <span>Go to Listen</span>
          </button>
        </div>
      )}
    </main>
  );
}
