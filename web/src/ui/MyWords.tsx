import { useState } from "preact/hooks";
import {
  addMyWord,
  filterMyWords,
  KINDS,
  MAX_WORDS,
  readMyWords,
  saveMyWords,
  type Kind,
  type MyWord,
} from "../engine/mywords";
import { Camera, Mic, Pencil, Plus, Search, Speaker, Trash } from "./icons";
import { speak } from "./speak";
import { LockBar } from "./Lock";
import { forgetItem, photoFor, useMedia, voiceFor } from "./media";
import { MediaEditor } from "./MediaEditor";
import type { Settings } from "./settings";

/** The board colour of each kind: people yellow, places green, things orange. */
const KIND_TINT: Record<Kind, string> = { person: "name", place: "doing", food: "thing", medicine: "thing", other: "none" };

export function MyWords({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  const locked = settings.locked;
  const [words, setWords] = useState<MyWord[]>(readMyWords);
  const [word, setWord] = useState("");
  const [note, setNote] = useState("");
  const [kind, setKind] = useState<Kind>("person");
  const [show, setShow] = useState<Kind | "all">("all");
  const [query, setQuery] = useState("");
  const [media, setMedia] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  useMedia();

  const update = (next: MyWord[]) => {
    setWords(next);
    saveMyWords(next);
  };
  const shown = filterMyWords(words, show, query);
  const count = (k: Kind | "all") => (k === "all" ? words.length : words.filter((w) => w.kind === k).length);

  return (
    <main class="page listen" id="main">
      <h1>My words</h1>
      <LockBar settings={settings} patch={patch} />

      {!locked ? (
      <form
        class="add-word"
        onSubmit={(e) => {
          e.preventDefault();
          update(addMyWord(words, word, note, kind));
          setWord("");
          setNote("");
          setShow("all");
          setQuery("");
        }}
      >
        <label class="field">
          <span>Word or name</span>
          <input type="text" value={word} maxLength={40} required autoComplete="off"
            onInput={(e) => setWord((e.target as HTMLInputElement).value)} />
        </label>
        <label class="field">
          <span>Who or what it is (optional)</span>
          <input type="text" value={note} maxLength={60} autoComplete="off"
            onInput={(e) => setNote((e.target as HTMLInputElement).value)} />
        </label>
        <label class="field">
          <span>Kind</span>
          <select value={kind} onChange={(e) => setKind((e.target as HTMLSelectElement).value as Kind)}>
            {KINDS.map((k) => (
              <option key={k.kind} value={k.kind}>
                {k.label}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" class="btn btn-primary btn-big" disabled={!word.trim() || words.length >= MAX_WORDS}>
          <Plus /> <span>Add</span>
        </button>
      </form>
      ) : null}

      {words.length ? (
        <>
          <div class="word-filters">
            <div class="kind-tabs" role="group" aria-label="Show">
              {([{ kind: "all", label: "All" }, ...KINDS] as { kind: Kind | "all"; label: string }[]).map((k) => (
                <button key={k.kind} type="button" class="kind-tab" aria-pressed={show === k.kind}
                  onClick={() => setShow(k.kind)}>
                  {k.label} <span class="kind-count">{count(k.kind)}</span>
                </button>
              ))}
            </div>
            <div class="list-tools">
              <label class="field search-field">
                <span class="sr-only">Find a word</span>
                <span class="search-wrap">
                  <Search size={20} />
                  <input type="search" placeholder="Find a word" value={query}
                    onInput={(e) => setQuery((e.target as HTMLInputElement).value)} />
                </span>
              </label>
              {!locked ? (
                <button type="button" class="btn btn-quiet btn-small" aria-pressed={editing} onClick={() => {
                  setEditing(!editing);
                  setMedia(null);
                }}>
                  <Pencil size={20} /> <span>{editing ? "Done" : "Edit"}</span>
                </button>
              ) : null}
            </div>
          </div>
          {media && editing && !locked ? <MediaEditor item={media} rate={settings.voiceRate} onClose={() => setMedia(null)} /> : null}
          {shown.length ? (
            <ul class="my-words">
              {shown.map((w) => (
                <li key={w.word} class={`cell my-word tint-${KIND_TINT[w.kind]}`}>
                  <button type="button" class="my-word-say" onClick={() => speak(w.word, settings.voiceRate)}
                    aria-label={`${w.word}. Tap to hear it.`}>
                    {photoFor(w.word) ? <img class="thumb" src={photoFor(w.word)} alt="" /> : null}
                    <span class="my-word-text">
                      <span class="cell-word">{w.word}</span>
                      <span class="cell-hint">
                        {voiceFor(w.word) ? <Mic size={18} /> : <Speaker size={18} />} {w.note || KINDS.find((k) => k.kind === w.kind)?.label}
                      </span>
                    </span>
                  </button>
                  {editing && !locked ? (
                    <span class="my-word-edit">
                      <button type="button" class="btn btn-quiet btn-small" aria-label={`Photo and voice for ${w.word}`}
                        aria-expanded={media === w.word} onClick={() => setMedia(media === w.word ? null : w.word)}>
                        <Camera size={20} /> <span>Photo, voice</span>
                      </button>
                      <button type="button" class="btn btn-quiet btn-small" aria-label={`Remove ${w.word}`} onClick={() => {
                        update(words.filter((x) => x.word !== w.word));
                        void forgetItem(w.word);
                        if (media === w.word) setMedia(null);
                      }}>
                        <Trash size={20} /> <span>Remove</span>
                      </button>
                    </span>
                  ) : null}
                </li>
              ))}
            </ul>
          ) : (
            <p class="empty-state">Nothing here matches. Try another kind or a shorter search.</p>
          )}
        </>
      ) : (
        <p class="empty-state">
          Your list is empty for now. Start with the people you live with, the places you go, and the medicines you take.
        </p>
      )}
    </main>
  );
}
