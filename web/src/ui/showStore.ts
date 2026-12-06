import { useEffect, useState } from "preact/hooks";

/** What fills the whole screen for the person opposite: the app's frame goes. */
export interface Shown {
  /** Small line above the message, e.g. "My name is Ana." */
  lead?: string;
  text: string;
  /** What "Read it aloud" says; defaults to lead and text. */
  speech?: string;
  /** An optional contact line with a phone number to call. */
  contact?: { label: string; phone: string };
  tint: "name" | "thing" | "doing";
}

let shown: Shown | null = null;
const listeners = new Set<(s: Shown | null) => void>();

export function showFullScreen(s: Shown | null): void {
  shown = s;
  listeners.forEach((l) => l(s));
}

export function useFullScreen(): Shown | null {
  const [s, setS] = useState<Shown | null>(shown);
  useEffect(() => {
    listeners.add(setS);
    return () => {
      listeners.delete(setS);
    };
  }, []);
  return s;
}
