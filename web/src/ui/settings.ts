import { useEffect, useState } from "preact/hooks";
import { normalizeCues, STEPS, type Step } from "../engine/practice";

export type Hint = "first-sound" | "word" | "spoken";

export interface Settings {
  theme: "system" | "light" | "dark";
  textSize: "standard" | "large" | "largest";
  hand: "right" | "left";
  /** How much a new card gives away at first: the first sound, the word, or the word spoken aloud. */
  hint: Hint;
  voiceRate: number;
  microphone: string;
  /** How long a pause in the middle of a sentence counts as being stuck. */
  pauseMs: number;
  /** Which cues practice offers, and whether it starts from the least help or the most. */
  practiceCues: Step[];
  practiceOrder: "least" | "most";
  /** Phrases, My words and the card cannot be changed until a family member unlocks them. */
  locked: boolean;
}

const KEY = "echo.settings.v1";
export const defaults: Settings = {
  theme: "system",
  textSize: "standard",
  hand: "right",
  hint: "word",
  voiceRate: 0.9,
  microphone: "",
  pauseMs: 1300,
  practiceCues: [...STEPS],
  practiceOrder: "least",
  locked: false,
};

export function readSettings(store: Storage = localStorage): Settings {
  try {
    const raw = store.getItem(KEY);
    const saved = raw ? (JSON.parse(raw) as Partial<Settings> & { speakAutomatically?: boolean }) : {};
    const merged = { ...defaults, ...saved };
    // Before hint levels there was one switch for saying each word aloud.
    if (saved.speakAutomatically && !saved.hint) merged.hint = "spoken";
    delete (merged as { speakAutomatically?: boolean }).speakAutomatically;
    merged.practiceCues = normalizeCues(merged.practiceCues);
    merged.locked = merged.locked === true;
    if (merged.practiceOrder !== "most") merged.practiceOrder = "least";
    merged.pauseMs = Math.min(4000, Math.max(800, Number(merged.pauseMs) || defaults.pauseMs));
    return merged;
  } catch {
    return defaults;
  }
}

/** Settings live on this device only and survive reloads. */
export function useSettings(): [Settings, (patch: Partial<Settings>) => void] {
  const [s, setS] = useState<Settings>(() => readSettings());
  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(s));
    } catch {
      /* private mode: settings last for this visit */
    }
    const root = document.documentElement;
    if (s.theme === "system") delete root.dataset.theme;
    else root.dataset.theme = s.theme;
    root.dataset.hand = s.hand;
    root.dataset.text = s.textSize;
  }, [s]);
  return [s, (patch) => setS((prev) => ({ ...prev, ...patch }))];
}
