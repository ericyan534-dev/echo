import { useEffect, useState } from "preact/hooks";
import type { Route } from "../app";
import { clearHistory, historyCsv, outcomeMark, outcomeText, practiceText, readHistory, type HistoryEntry } from "../engine/history";
import { addMyWord, hasMyWord, readMyWords, saveMyWords } from "../engine/mywords";
import {
  addPractice,
  clearPractice,
  CUE_NAMES,
  cueFor,
  practiceOf,
  practiceSteps,
  readPractice,
  stuckWords,
  type PracticeEntry,
  type Step,
  type StuckWord,
} from "../engine/practice";
import { Back, Check, Cross, Download, Mic, Plus, Printer, Speaker, Trash } from "./icons";
import type { Settings } from "./settings";
import { speak } from "./speak";
import { tint } from "./WordStage";

const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function downloadCsv(entries: HistoryEntry[], practice: PracticeEntry[]): void {
  const blob = new Blob([historyCsv(entries, practice)], { type: "text/csv;charset=utf-8" });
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
  const [practice, setPractice] = useState<PracticeEntry[]>(readPractice);
  const found = entries.filter((e) => e.outcome === "found").length;
  const stuck = stuckWords(entries);
  const empty = entries.length === 0 && practice.length === 0;

  const keep = (s: StuckWord) => {
    const next = addMyWord(mine, s.word, "", /^[A-Z]/.test(s.word) ? "person" : "other");
    setMine(next);
    saveMyWords(next);
  };

  if (practising)
    return (
      <Practice
        word={practising}
        settings={settings}
        onClose={(cue) => {
          setPractice(addPractice({ word: practising.word, cue, at: Date.now() }));
          setPractising(null);
        }}
      />
    );

  return (
    <main class="page listen" id="main">
      <h1>History</h1>
      {entries.length ? (
        <p class="history-summary no-print">
          {found} found · {entries.length - found} not the word
        </p>
      ) : null}
      <div class="actions no-print">
        <button type="button" class="btn btn-quiet" onClick={() => window.print()} disabled={empty}
          aria-describedby={empty ? "export-why" : undefined}>
          <Printer /> <span>Print or save as PDF</span>
        </button>
        <button type="button" class="btn btn-quiet" onClick={() => downloadCsv(entries, practice)} disabled={empty}
          aria-describedby={empty ? "export-why" : undefined}>
          <Download /> <span>Save as a spreadsheet (CSV)</span>
        </button>
      </div>
      {empty ? (
        <p class="fine no-print" id="export-why">
          Nothing to print or save yet: words appear here after Echo offers them on Listen.
        </p>
      ) : null}
      {entries.length ? (
        <>

          {stuck.length ? (
            <section class="stuck no-print" aria-labelledby="stuck-title">
              <h2 id="stuck-title">Words to practise</h2>
              <ul class="stuck-list">
                {stuck.map((s) => {
                  const p = practiceOf(practice, s.word);
                  return (
                  <li key={s.word} class="stuck-row">
                    <span class={`stuck-word tint-${tint(s.word)}`}>{s.word}</span>
                    <span class="stuck-times">
                      Offered {s.times === 1 ? "once" : `${s.times} times`}
                      {p.times ? ` · practised ${p.times === 1 ? "once" : `${p.times} times`}` : ""}
                      {p.cue ? (
                        <>
                          <br />
                          Which cue helped: {CUE_NAMES[p.cue]}
                        </>
                      ) : null}
                    </span>
                    <button type="button" class="btn btn-primary btn-small" onClick={() => setPractising(s)}>
                      <Mic size={20} /> <span>Practise this word</span>
                    </button>
                    {settings.locked && !hasMyWord(mine, s.word) ? null : hasMyWord(mine, s.word) ? (
                      <span class="stuck-kept">
                        <Check size={20} /> In My words
                      </span>
                    ) : (
                      <button type="button" class="btn btn-quiet btn-small" onClick={() => keep(s)}>
                        <Plus size={20} /> <span>Add to My words</span>
                      </button>
                    )}
                  </li>
                  );
                })}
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

          {practice.length ? (
            <table class="print-only print-table">
              <caption>Practice: the cue on screen when the speaker said the word.</caption>
              <thead>
                <tr>
                  <th scope="col">When</th>
                  <th scope="col">Word</th>
                  <th scope="col">What happened</th>
                  <th scope="col">Which cue helped</th>
                </tr>
              </thead>
              <tbody>
                {[...practice].reverse().map((p) => (
                  <tr key={`pr-${p.at}-${p.word}`}>
                    <td>{when.format(new Date(p.at))}</td>
                    <td>{p.word}</td>
                    <td>{practiceText(p.cue)}</td>
                    <td>{p.cue ? CUE_NAMES[p.cue] : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}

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
                  <p class="history-when">
                    <span class={`mark mark-${e.outcome === "found" ? "yes" : "no"}`}>
                      {e.outcome === "found" ? <Check size={20} /> : <Cross size={20} />} {outcomeMark(e.outcome)}
                    </span>{" "}
                    <span class="fine">{when.format(new Date(e.at))}</span>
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
                  clearPractice();
                  setEntries([]);
                  setPractice([]);
                  setConfirming(false);
                }}>
                  <Trash /> <span>Yes, clear all {entries.length + practice.length} entries</span>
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

const CUE_LABEL: Record<Step, string> = { sentence: "Finish the sentence", sound: "It starts with", word: "The word" };
const NEXT_LABEL: Record<Step, string> = {
  sentence: "Give me the sentence",
  sound: "Give me the first sound",
  word: "Show me the word",
};

/** Practise one word with the cues chosen in Settings, in their order. When
 * the person says it, the cue on screen is recorded; leaving records a
 * practice without a cue. */
function Practice({ word, settings, onClose }: { word: StuckWord; settings: Settings; onClose(cue: Step | null): void }) {
  const steps = practiceSteps(settings.practiceCues, settings.practiceOrder);
  const [step, setStep] = useState(0);
  const current = steps[step];
  const last = step === steps.length - 1;
  const rate = settings.voiceRate;
  useEffect(() => {
    if (current === "word") speak(word.word, rate);
  }, [step]);
  return (
    <main class="page listen practice" id="main">
      <h1>Practise this word</h1>
      <div class={`card tint-${tint(word.word)} practice-card`} aria-live="polite">
        <span class="card-label">{CUE_LABEL[current]}</span>
        <span class={current === "sentence" ? "practice-sentence" : "card-word"}
          style={current === "sentence" ? undefined : { "--len": Math.max(5, word.word.length) }}>
          {cueFor(word.word, word.sentence, current)}
        </span>
      </div>
      <div class="answer practice-answer">
        <button type="button" class="btn btn-yes" onClick={() => { speak(word.word, rate); onClose(current); }}>
          <Check /> <span>I said it</span>
        </button>
        {last ? (
          <button type="button" class="btn btn-no" onClick={() => speak(word.word, rate)}>
            <Speaker /> <span>Say it again</span>
          </button>
        ) : (
          <button type="button" class="btn btn-no" onClick={() => setStep(step + 1)}>
            <Plus /> <span>{NEXT_LABEL[steps[step + 1]]}</span>
          </button>
        )}
      </div>
      <div class="actions">
        <button type="button" class="btn btn-quiet" onClick={() => onClose(null)}>
          <Back /> <span>Back to History</span>
        </button>
      </div>
    </main>
  );
}
