import { useEffect, useState } from "preact/hooks";

export interface Settings {
  theme: "system" | "light" | "dark";
  hand: "right" | "left";
  speakAutomatically: boolean;
  voiceRate: number;
  microphone: string;
}

const KEY = "echo.settings.v1";
export const defaults: Settings = {
  theme: "system",
  hand: "right",
  speakAutomatically: false,
  voiceRate: 0.9,
  microphone: "",
};

function read(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? { ...defaults, ...(JSON.parse(raw) as Partial<Settings>) } : defaults;
  } catch {
    return defaults;
  }
}

/** Settings live on this device only. */
export function useSettings(): [Settings, (patch: Partial<Settings>) => void] {
  const [s, setS] = useState<Settings>(read);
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
  }, [s]);
  return [s, (patch) => setS((prev) => ({ ...prev, ...patch }))];
}
