import { useState } from "preact/hooks";
import { addMyWord, MAX_WORDS, readMyWords, saveMyWords, type MyWord } from "../engine/mywords";
import { Mic, Plus, Trash } from "./icons";
import { tint } from "./WordStage";

export function MyWords({ onListen }: { onListen(): void }) {
  const [words, setWords] = useState<MyWord[]>(readMyWords);
  const [word, setWord] = useState("");
  const [note, setNote] = useState("");

  const update = (next: MyWord[]) => {
    setWords(next);
    saveMyWords(next);
  };

  return (
    <main class="page listen" id="main">
      <h1>My words</h1>
      <p class="lede">
        Add the names and words you often reach for: family, friends, places, pets, foods, medicines. Echo keeps them on
        this device and gives them to its word model as hints each time you listen, so a name from this list can be the
        word it offers.
      </p>
      <form
        class="add-word"
        onSubmit={(e) => {
          e.preventDefault();
          update(addMyWord(words, word, note));
          setWord("");
          setNote("");
        }}
      >
        <label class="field">
          <span>Word or name</span>
          <input type="text" value={word} maxLength={40} required placeholder="Priya"
            onInput={(e) => setWord((e.target as HTMLInputElement).value)} />
        </label>
        <label class="field">
          <span>Who or what it is, if you like</span>
          <input type="text" value={note} maxLength={60} placeholder="my daughter"
            onInput={(e) => setNote((e.target as HTMLInputElement).value)} />
        </label>
        <button type="submit" class="btn btn-primary btn-big" disabled={!word.trim() || words.length >= MAX_WORDS}>
          <Plus /> <span>Add to my words</span>
        </button>
      </form>
      {words.length ? (
        <ul class="my-words">
          {words.map((w) => (
            <li key={w.word} class={`cell my-word tint-${tint(w.word)}`}>
              <span class="cell-word">{w.word}</span>
              {w.note ? <span class="cell-hint">{w.note}</span> : null}
              <button type="button" class="btn btn-quiet btn-small" onClick={() => update(words.filter((x) => x.word !== w.word))}
                aria-label={`Remove ${w.word}`}>
                <Trash size={20} /> <span>Remove</span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p class="empty-state">
          Your list is empty for now. Start with the names you reach for most, such as the people you live with, and
          the place you were born.
        </p>
      )}
      <div class="actions">
        <button type="button" class="btn btn-quiet btn-big" onClick={onListen}>
          <Mic /> <span>Go to Listen</span>
        </button>
      </div>
    </main>
  );
}
