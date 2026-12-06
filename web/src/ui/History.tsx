import { useState } from "preact/hooks";
import type { Route } from "../app";
import { clearHistory, historyCsv, outcomeText, readHistory, type HistoryEntry } from "../engine/history";
import { addMyWord, hasMyWord, readMyWords, saveMyWords } from "../engine/mywords";
import { cueFor, STEPS, stuckWords, type StuckWord } from "../engine/practice";
import { Back, Check, Download, Mic, Plus, Printer, Speaker, Trash } from "./icons";
import type { Settings } from "./settings";
import { speak } from "./speak";
import { tint } from "./WordStage";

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

export function History({ settings, onGo }: { settings: Settings; onGo(r: Route): void }) {
  const [entries, setEntries] = useState<HistoryEntry[]>(readHistory);
  const [mine, setMine] = useState(readMyWords);
  const [confirming, setConfirming] = useState(false);
  const [practising, setPractising] = useState<StuckWord | null>(null);
  const found = entries.filter((e) => e.outcome === "found").length;
  const stuck = stuckWords(entries);

  const keep = (s: StuckWord) => {
    const next = addMyWord(mine, s.word, "", /^[A-Z]/.test(s.word) ? "person" : "other");
    setMine(next);
    saveMyWords(next);
  };

  if (practising) return <Practice word={practising} rate={settings.voiceRate} onClose={() => setPractising(null)} />;

  return (
    <main class="page listen" id="main">
      <h1>History</h1>
      {entries.length ? (
        <>
          <p class="history-summary no-print">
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

          {stuck.length ? (
            <section class="stuck no-print" aria-labelledby="stuck-title">
              <h2 id="stuck-title">Words to practise</h2>
              <ul class="stuck-list">
                {stuck.map((s) => (
                  <li key={s.word} class="stuck-row">
                    <span class={`stuck-word tint-${tint(s.word)}`}>{s.word}</span>
                    <span class="stuck-times">
                      {s.times === 1 ? "once" : `${s.times} times`}
                    </span>
                    <button type="button" class="btn btn-primary btn-small" onClick={() => setPractising(s)}>
                      <Mic size={20} /> <span>Practise</span>
                    </button>
                    {hasMyWord(mine, s.word) ? (
                      <span class="stuck-kept">
                        <Check size={20} /> In My words
                      </span>
                    ) : (
                      <button type="button" class="btn btn-quiet btn-small" onClick={() => keep(s)}>
                        <Plus size={20} /> <span>Add to My words</span>
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          <table class="print-only print-table">
            <caption>
              Words looked for with Echo, printed {when.format(new Date())}. {found} found, {entries.length - found} not
              the word.
            </caption>
            <thead>
              <tr>
                <th scope="col">When</th>
                <th scope="col">Word Echo offered</th>
                <th scope="col">What the speaker said</th>
                <th scope="col">The sentence so far</th>
              </tr>
            </thead>
            <tbody>
              {[...entries].reverse().map((e) => (
                <tr key={`p-${e.at}-${e.word}-${e.outcome}`}>
                  <td>{when.format(new Date(e.at))}</td>
                  <td>{e.word}</td>
                  <td>{outcomeText(e.outcome)}</td>
                  <td>{e.sentence ? `${e.sentence} …` : ""}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <h2 class="no-print">Every word</h2>
          <ol class="history no-print">
            {entries.map((e) => (
              <li key={`${e.at}-${e.word}-${e.outcome}`} class="history-row">
                <button
                  type="button"
                  class={`cell history-word tint-${e.outcome === "found" ? tint(e.word) : "none"}`}
                  onClick={() => speak(e.word, settings.voiceRate)}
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
                    {outcomeText(e.outcome)} · {when.format(new Date(e.at))}
                  </p>
                </div>
              </li>
            ))}
          </ol>
          <div class="actions no-print">
            {confirming ? (
              <>
                <button type="button" class="btn btn-primary" onClick={() => {
                  clearHistory();
                  setEntries([]);
                  setConfirming(false);
                }}>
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
          <p class="empty-state">Your history is empty for now. Each word Echo offers while you listen appears here.</p>
          <button type="button" class="btn btn-primary btn-big" onClick={() => onGo("/listen")}>
            <Mic /> <span>Go to Listen</span>
          </button>
        </div>
      )}
    </main>
  );
}

/** Practise one word: the sentence with a gap, then its first sound, then the word, spoken. */
function Practice({ word, rate, onClose }: { word: StuckWord; rate: number; onClose(): void }) {
  const [step, setStep] = useState(0);
  const current = STEPS[step];
  const last = step === STEPS.length - 1;
  const label = current === "sentence" ? "Finish the sentence" : current === "sound" ? "It starts with" : "The word";
  return (
    <main class="page listen practice" id="main">
      <h1>Practise</h1>
      <div class={`card tint-${tint(word.word)} practice-card`} aria-live="polite">
        <span class="card-label">{label}</span>
        <span class={current === "sentence" ? "practice-sentence" : "card-word"}
          style={current === "sentence" ? undefined : { "--len": Math.max(5, word.word.length) }}>
          {cueFor(word.word, word.sentence, current)}
        </span>
      </div>
      <div class="answer practice-answer">
        <button type="button" class="btn btn-yes" onClick={() => { speak(word.word, rate); onClose(); }}>
          <Check /> <span>I said it</span>
        </button>
        {last ? (
          <button type="button" class="btn btn-no" onClick={() => speak(word.word, rate)}>
            <Speaker /> <span>Say it again</span>
          </button>
        ) : (
          <button type="button" class="btn btn-no" onClick={() => {
            const next = step + 1;
            setStep(next);
            if (STEPS[next] === "word") speak(word.word, rate);
          }}>
            <Plus /> <span>{step === 0 ? "Give me the first sound" : "Show me the word"}</span>
          </button>
        )}
      </div>
      <div class="actions">
        <button type="button" class="btn btn-quiet" onClick={onClose}>
          <Back /> <span>Back to History</span>
        </button>
      </div>
    </main>
  );
}
