import { useState } from "preact/hooks";
import {
  addPhrase,
  cardShown,
  cardSpeech,
  readCard,
  readPhrases,
  saveCard,
  savePhrases,
  type MyCard,
} from "../engine/phrases";
import { showFullScreen } from "./showStore";
import { IdCard, Pencil, Plus, Speaker, Trash } from "./icons";
import type { Settings } from "./settings";
import { LockBar } from "./Lock";
import { speak } from "./speak";

export function Phrases({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  const locked = settings.locked;
  const [phrases, setPhrases] = useState<string[]>(readPhrases);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [said, setSaid] = useState("");
  const [editCard, setEditCard] = useState(false);
  const [card, setCard] = useState<MyCard>(readCard);

  const update = (next: string[]) => {
    setPhrases(next);
    savePhrases(next);
  };
  const say = (text: string) => {
    setSaid(text);
    speak(text, settings.voiceRate);
  };

  return (
    <main class="page listen" id="main">
      <h1>Phrases</h1>
      <LockBar settings={settings} patch={patch} />

      <div class="actions phrase-top">
        <button type="button" class="btn btn-primary btn-big" onClick={() => showFullScreen(cardShown(card))}>
          <IdCard /> <span>Show my card</span>
        </button>
      </div>

      <form
        class="type-say"
        onSubmit={(e) => {
          e.preventDefault();
          if (draft.trim()) say(draft.trim());
        }}
      >
        <label class="field">
          <span>Type something to say</span>
          <input type="text" value={draft} maxLength={200} autoComplete="off"
            onInput={(e) => setDraft((e.target as HTMLInputElement).value)} />
        </label>
        <div class="type-say-actions">
          <button type="submit" class="btn btn-primary" disabled={!draft.trim()}>
            <Speaker /> <span>Say it</span>
          </button>
          {!locked && draft.trim() && said === draft.trim() && !phrases.includes(draft.trim()) ? (
            <button type="button" class="btn btn-quiet" onClick={() => update(addPhrase(phrases, draft))}>
              <Plus /> <span>Keep as a phrase</span>
            </button>
          ) : null}
        </div>
      </form>

      <div class="section-head">
        <h2>My phrases</h2>
        {!locked ? (
          <button type="button" class="btn btn-quiet btn-small" aria-pressed={editing} onClick={() => setEditing(!editing)}>
            <Pencil size={20} /> <span>{editing ? "Done" : "Edit"}</span>
          </button>
        ) : null}
      </div>

      {phrases.length ? (
        <ul class="phrase-grid">
          {phrases.map((p) => (
            <li key={p}>
              <button type="button" class={`phrase${said === p ? " is-said" : ""}`} onClick={() => say(p)}>
                <Speaker size={22} />
                <span>{p}</span>
              </button>
              {editing && !locked ? (
                <button type="button" class="btn btn-quiet btn-small phrase-remove" aria-label={`Remove “${p}”`}
                  onClick={() => update(phrases.filter((x) => x !== p))}>
                  <Trash size={20} /> <span>Remove</span>
                </button>
              ) : null}
            </li>
          ))}
        </ul>
      ) : (
        <p class="empty-state">Your phrases are empty for now. Type one above, say it, then keep it.</p>
      )}

      <div class="section-head">
        <h2>My card</h2>
        {!locked ? (
          <button type="button" class="btn btn-quiet btn-small" aria-expanded={editCard} onClick={() => setEditCard(!editCard)}>
            <Pencil size={20} /> <span>{editCard ? "Close" : "Edit my card"}</span>
          </button>
        ) : null}
      </div>
      {editCard && !locked ? (
        <CardForm
          card={card}
          onSave={(c) => {
            setCard(c);
            saveCard(c);
            setEditCard(false);
          }}
        />
      ) : (
        <p class="card-preview-line">{cardSpeech(card)}</p>
      )}
    </main>
  );
}

export function CardForm({ card, onSave }: { card: MyCard; onSave(c: MyCard): void }) {
  const [c, setC] = useState<MyCard>(card);
  const field = (key: keyof MyCard, label: string, phone = false, max = 60) => (
    <label class="field">
      <span>{label}</span>
      <input type="text" inputMode={phone ? "tel" : "text"} value={c[key]} maxLength={max} autoComplete="off"
        onInput={(e) => setC({ ...c, [key]: (e.target as HTMLInputElement).value })} />
    </label>
  );
  return (
    <form
      class="card-form"
      onSubmit={(e) => {
        e.preventDefault();
        onSave(c);
      }}
    >
      {field("name", "My name")}
      <label class="field">
        <span>What I want people to know</span>
        <textarea rows={4} maxLength={400} value={c.message}
          onInput={(e) => setC({ ...c, message: (e.target as HTMLTextAreaElement).value })} />
      </label>
      {field("contactName", "Who to call if I need help")}
      {field("contactPhone", "Their phone number", true, 30)}
      <div class="actions">
        <button type="submit" class="btn btn-primary">
          <span>Save my card</span>
        </button>
      </div>
    </form>
  );
}
