import { useState } from "preact/hooks";
import {
  addGroup,
  addTo,
  MAX_GROUPS,
  moveGroup,
  movePhrase,
  readBook,
  removeFrom,
  removeGroup,
  saveBook,
  type Book,
} from "../engine/phrasebook";
import { cardShown, cardSpeech, readCard, saveCard, type MyCard } from "../engine/phrases";
import { showFullScreen } from "./showStore";
import { Camera, Earlier, IdCard, Later, Mic, Pencil, Plus, Speaker, Trash } from "./icons";
import { forgetItem, photoFor, useMedia, voiceFor } from "./media";
import { MediaEditor } from "./MediaEditor";
import type { Settings } from "./settings";
import { LockBar } from "./Lock";
import { speak } from "./speak";

export function Phrases({ settings, patch }: { settings: Settings; patch(p: Partial<Settings>): void }) {
  const locked = settings.locked;
  const [book, setBook] = useState<Book>(readBook);
  const [groupId, setGroupId] = useState("quick");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [said, setSaid] = useState("");
  const [newGroup, setNewGroup] = useState("");
  const [media, setMedia] = useState<string | null>(null);
  useMedia();
  const [editCard, setEditCard] = useState(false);
  const [card, setCard] = useState<MyCard>(readCard);

  const group = book.find((g) => g.id === groupId) ?? book[0];
  const index = book.indexOf(group);
  const update = (next: Book) => {
    setBook(next);
    saveBook(next);
  };
  const say = (text: string) => {
    setSaid(text);
    speak(text, settings.voiceRate);
  };
  const typed = draft.trim();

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
          if (typed) say(typed);
        }}
      >
        <label class="field">
          <span>Type something to say</span>
          <input type="text" value={draft} maxLength={200} autoComplete="off"
            onInput={(e) => setDraft((e.target as HTMLInputElement).value)} />
        </label>
        <div class="type-say-actions">
          <button type="submit" class="btn btn-primary" disabled={!typed}>
            <Speaker /> <span>Say it</span>
          </button>
          {!locked && typed && said === typed && !group.phrases.includes(typed) ? (
            <button type="button" class="btn btn-quiet" onClick={() => update(addTo(book, group.id, typed))}>
              <Plus /> <span>Keep in {group.name}</span>
            </button>
          ) : null}
        </div>
      </form>

      <div class="kind-tabs phrase-groups" role="group" aria-label="Phrase groups">
        {book.map((g) => (
          <button key={g.id} type="button" class="kind-tab" aria-pressed={g.id === group.id} onClick={() => setGroupId(g.id)}>
            {g.name} <span class="kind-count">{g.phrases.length}</span>
          </button>
        ))}
      </div>

      <div class="section-head">
        <h2>{group.name}</h2>
        {!locked ? (
          <button type="button" class="btn btn-quiet btn-small" aria-pressed={editing} onClick={() => setEditing(!editing)}>
            <Pencil size={20} /> <span>{editing ? "Done" : "Edit"}</span>
          </button>
        ) : null}
      </div>
      {group.id === "quick" ? <p class="fine">The first four are on Listen.</p> : null}

      {media && editing && !locked ? <MediaEditor item={media} rate={settings.voiceRate} onClose={() => setMedia(null)} /> : null}

      {group.phrases.length ? (
        <ul class="phrase-grid">
          {group.phrases.map((p, i) => (
            <li key={p}>
              <button type="button" class={`phrase${said === p ? " is-said" : ""}`} onClick={() => say(p)}>
                {photoFor(p) ? <img class="thumb" src={photoFor(p)} alt="" /> : voiceFor(p) ? <Mic size={22} /> : <Speaker size={22} />}
                <span>{p}</span>
              </button>
              {editing && !locked ? (
                <div class="phrase-edit">
                  <button type="button" class="btn btn-quiet btn-small" disabled={i === 0} aria-label={`Move “${p}” earlier`}
                    onClick={() => update(movePhrase(book, group.id, p, -1))}>
                    <Earlier size={20} /> <span>Earlier</span>
                  </button>
                  <button type="button" class="btn btn-quiet btn-small" disabled={i === group.phrases.length - 1}
                    aria-label={`Move “${p}” later`} onClick={() => update(movePhrase(book, group.id, p, 1))}>
                    <Later size={20} /> <span>Later</span>
                  </button>
                  <button type="button" class="btn btn-quiet btn-small" aria-label={`Photo and voice for “${p}”`}
                    aria-expanded={media === p} onClick={() => setMedia(media === p ? null : p)}>
                    <Camera size={20} /> <span>Photo, voice</span>
                  </button>
                  <button type="button" class="btn btn-quiet btn-small" aria-label={`Remove “${p}”`}
                    onClick={() => {
                      const next = removeFrom(book, group.id, p);
                      update(next);
                      if (!next.some((g) => g.phrases.includes(p))) void forgetItem(p);
                      if (media === p) setMedia(null);
                    }}>
                    <Trash size={20} /> <span>Remove</span>
                  </button>
                </div>
              ) : null}
            </li>
          ))}
        </ul>
      ) : (
        <p class="empty-state">{group.name} is empty for now. Type a phrase above, say it, then keep it here.</p>
      )}

      {editing && !locked ? (
        <div class="group-edit">
          {index > 0 ? (
            <div class="actions">
              <button type="button" class="btn btn-quiet btn-small" disabled={index <= 1}
                onClick={() => update(moveGroup(book, group.id, -1))}>
                <Earlier size={20} /> <span>Move {group.name} earlier</span>
              </button>
              <button type="button" class="btn btn-quiet btn-small" disabled={index === book.length - 1}
                onClick={() => update(moveGroup(book, group.id, 1))}>
                <Later size={20} /> <span>Move {group.name} later</span>
              </button>
              {group.own ? (
                <button type="button" class="btn btn-quiet btn-small" onClick={() => {
                  const next = removeGroup(book, group.id);
                  update(next);
                  for (const p of group.phrases) if (!next.some((g) => g.phrases.includes(p))) void forgetItem(p);
                  setGroupId("quick");
                }}>
                  <Trash size={20} /> <span>Remove the group {group.name}</span>
                </button>
              ) : null}
            </div>
          ) : null}
          {book.length < MAX_GROUPS ? (
            <form
              class="setup-name"
              onSubmit={(e) => {
                e.preventDefault();
                const next = addGroup(book, newGroup);
                if (next !== book) {
                  update(next);
                  setGroupId(next[next.length - 1].id);
                  setNewGroup("");
                }
              }}
            >
              <label class="field">
                <span>A new group</span>
                <input type="text" value={newGroup} maxLength={30} autoComplete="off"
                  onInput={(e) => setNewGroup((e.target as HTMLInputElement).value)} />
              </label>
              <button type="submit" class="btn btn-quiet" disabled={!newGroup.trim()}>
                <Plus /> <span>Add group</span>
              </button>
            </form>
          ) : null}
        </div>
      ) : null}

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
