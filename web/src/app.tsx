import { useEffect, useState } from "preact/hooks";
import { Gear } from "./ui/icons";
import { History } from "./ui/History";
import { Home } from "./ui/Home";
import { Listen } from "./ui/Listen";
import { useSettings, type Settings } from "./ui/settings";

type Route = "/" | "/listen" | "/history";
const routeOf = (path: string): Route =>
  path.startsWith("/listen") ? "/listen" : path.startsWith("/history") ? "/history" : "/";

export function App() {
  const [route, setRoute] = useState<Route>(routeOf(location.pathname));
  const [settings, patch] = useSettings();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const onPop = () => setRoute(routeOf(location.pathname));
    addEventListener("popstate", onPop);
    return () => removeEventListener("popstate", onPop);
  }, []);

  const go = (r: Route) => {
    if (r !== route) history.pushState(null, "", r);
    setRoute(r);
    scrollTo(0, 0);
    document.getElementById("main")?.focus({ preventScroll: true });
  };

  return (
    <>
      <a class="skip" href="#main">
        Skip to the main content
      </a>
      <header class="top page-wide">
        <a
          class="wordmark"
          href="/"
          onClick={(e) => {
            e.preventDefault();
            go("/");
          }}
        >
          <span class="wordmark-cell" aria-hidden="true">
            E
          </span>
          Echo
        </a>
        <nav class="top-nav" aria-label="Echo">
        <a
          class="btn btn-quiet btn-small"
          href="/history"
          aria-current={route === "/history" ? "page" : undefined}
          onClick={(e) => {
            e.preventDefault();
            go("/history");
          }}
        >
          <span>Words I looked for</span>
        </a>
        <button
          type="button"
          class="btn btn-quiet btn-small"
          aria-expanded={open}
          aria-controls="settings"
          onClick={() => setOpen(!open)}
        >
          <Gear size={20} /> <span>Settings</span>
        </button>
        </nav>
      </header>
      {open ? <SettingsPanel settings={settings} patch={patch} onClose={() => setOpen(false)} /> : null}
      {route === "/" ? (
        <Home settings={settings} onListen={() => go("/listen")} />
      ) : route === "/listen" ? (
        <Listen settings={settings} onSettings={patch} onHome={() => go("/")} onHistory={() => go("/history")} />
      ) : (
        <History settings={settings} onHome={() => go("/")} onListen={() => go("/listen")} />
      )}
      <footer class="foot page-wide">
        <p>
          by Liqian (Eric) Yan · <a href="https://liqianyan.com">liqianyan.com</a>
        </p>
        <p>
          <a href="https://github.com/ericyan534-dev/echo">Source code</a> ·{" "}
          <a href="/console/">Engineering console</a>
        </p>
      </footer>
    </>
  );
}

function SettingsPanel({ settings, patch, onClose }: {
  settings: Settings;
  patch(p: Partial<Settings>): void;
  onClose(): void;
}) {
  return (
    <section id="settings" class="settings page-wide" aria-labelledby="settings-title">
      <h2 id="settings-title">Settings</h2>
      <div class="settings-grid">
        <fieldset>
          <legend>Colours</legend>
          {(["system", "light", "dark"] as const).map((t) => (
            <label key={t} class="choice">
              <input type="radio" name="theme" checked={settings.theme === t} onChange={() => patch({ theme: t })} />
              <span>{t === "system" ? "Match this device" : t === "light" ? "Light" : "Dark"}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Buttons on the side of</legend>
          {(["right", "left"] as const).map((h) => (
            <label key={h} class="choice">
              <input type="radio" name="hand" checked={settings.hand === h} onChange={() => patch({ hand: h })} />
              <span>{h === "right" ? "My right hand" : "My left hand"}</span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Speaking the word</legend>
          <label class="choice">
            <input
              type="checkbox"
              checked={settings.speakAutomatically}
              onChange={(e) => patch({ speakAutomatically: (e.target as HTMLInputElement).checked })}
            />
            <span>Say each new word aloud</span>
          </label>
          <label class="field">
            <span>Voice speed</span>
            <select
              value={String(settings.voiceRate)}
              onChange={(e) => patch({ voiceRate: Number((e.target as HTMLSelectElement).value) })}
            >
              <option value="0.7">Slow</option>
              <option value="0.9">Steady</option>
              <option value="1.05">Brisk</option>
            </select>
          </label>
        </fieldset>
      </div>
      <button type="button" class="btn btn-primary" onClick={onClose}>
        <span>Done</span>
      </button>
    </section>
  );
}
