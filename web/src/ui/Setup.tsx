import { useState } from "preact/hooks";
import { addMyWord, readMyWords, saveMyWords } from "../engine/mywords";
import { readCard, saveCard } from "../engine/phrases";
import { endSetup } from "../engine/setup";
import { Check, IdCard, Plus } from "./icons";
import { CardForm } from "./Phrases";
import type { Settings } from "./settings";

type Task = "names" | "card" | "text";

/** Three optional things a family member can do on the first visit. Never in
 * the way of Listen: Not now ends it for good, and so does Done. */
export function Setup({ settings, patch, onEnd }: { settings: Settings; patch(p: Partial<Settings>): void; onEnd(): void }) {
  const [open, setOpen] = useState<Task | null>(null);
  const [done, setDone] = useState<Set<Task>>(new Set());
  const [names, setNames] = useState<string[]>(() => readMyWords().filter((w) => w.kind === "person").map((w) => w.word));
  const [name, setName] = useState("");
  const finish = (t: Task) => {
    setDone(new Set([...done, t]));
    setOpen(null);
  };
  const end = () => {
    endSetup();
    onEnd();
  };
  const task = (t: Task, label: string, icon: preact.JSX.Element) => (
    <button
      type="button"
      class={`btn btn-quiet setup-task${done.has(t) ? " is-done" : ""}`}
      aria-expanded={open === t}
      onClick={() => setOpen(open === t ? null : t)}
    >
      {done.has(t) ? <Check /> : icon} <span>{label}</span>
    </button>
  );

  return (
    <section class="setup" aria-labelledby="setup-title">
      <h2 id="setup-title" class="recent-title">Set up Echo</h2>
      <div class="setup-tasks">
        {task("names", "Add the names I use", <Plus />)}
        {task("card", "Fill in my card", <IdCard />)}
        {task("text", "Choose the text size", <span class="setup-aa" aria-hidden="true">Aa</span>)}
      </div>

      {open === "names" ? (
        <div class="setup-body">
          <form
            class="setup-name"
            onSubmit={(e) => {
              e.preventDefault();
              const w = name.trim();
              if (!w) return;
              const next = addMyWord(readMyWords(), w, "", "person");
              saveMyWords(next);
              setNames(next.filter((x) => x.kind === "person").map((x) => x.word));
              setName("");
            }}
          >
            <label class="field">
              <span>A name</span>
              <input type="text" value={name} maxLength={40} autoComplete="off"
                onInput={(e) => setName((e.target as HTMLInputElement).value)} />
            </label>
            <button type="submit" class="btn btn-quiet" disabled={!name.trim()}>
              <Plus /> <span>Add</span>
            </button>
          </form>
          {names.length ? (
            <ul class="setup-names" aria-label="Names added">
              {names.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          ) : null}
          <button type="button" class="btn btn-quiet setup-done" onClick={() => finish("names")}>
            <Check /> <span>Done with names</span>
          </button>
        </div>
      ) : null}

      {open === "card" ? (
        <div class="setup-body">
          <CardForm card={readCard()} onSave={(c) => { saveCard(c); finish("card"); }} />
        </div>
      ) : null}

      {open === "text" ? (
        <fieldset class="setup-body">
          <legend class="sr-only">Text size</legend>
          {(["standard", "large", "largest"] as const).map((t) => (
            <label key={t} class="choice">
              <input type="radio" name="setup-text" checked={settings.textSize === t}
                onChange={() => { patch({ textSize: t }); setDone(new Set([...done, "text"])); }} />
              <span>{t === "standard" ? "Standard" : t === "large" ? "Large" : "Largest"}</span>
            </label>
          ))}
        </fieldset>
      ) : null}

      <div class="setup-end">
        <button type="button" class="btn btn-quiet btn-small" onClick={end}>
          {done.size ? <><Check size={20} /> <span>Done</span></> : <span>Not now</span>}
        </button>
      </div>
    </section>
  );
}
