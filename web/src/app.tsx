import type { JSX } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { FullScreen } from "./ui/FullScreen";
import { useFullScreen } from "./ui/showStore";
import { loadMedia } from "./ui/media";
import { History } from "./ui/History";
import { HowItWorks } from "./ui/HowItWorks";
import { Book, Chat, Clock, Gear, Info, Mic } from "./ui/icons";
import { Listen } from "./ui/Listen";
import { MyWords } from "./ui/MyWords";
import { Phrases } from "./ui/Phrases";
import { SettingsPage } from "./ui/SettingsPage";
import { useSettings } from "./ui/settings";

export type Route = "/listen" | "/phrases" | "/words" | "/history" | "/settings" | "/how";
const ROUTES: Route[] = ["/listen", "/phrases", "/words", "/history", "/settings", "/how"];
/** The app opens on Listen, the thing a returning person uses. */
const routeOf = (path: string): Route => ROUTES.find((r) => path.startsWith(r)) ?? "/listen";

const NAV: { route: Route; label: string; icon: (p: { size?: number }) => JSX.Element; wide?: boolean }[] = [
  { route: "/listen", label: "Listen", icon: Mic },
  { route: "/phrases", label: "Phrases", icon: Chat },
  { route: "/words", label: "My words", icon: Book },
  { route: "/history", label: "History", icon: Clock },
  { route: "/settings", label: "Settings", icon: Gear },
  // On a phone the bar keeps to five; How it works sits in the header instead.
  { route: "/how", label: "How it works", icon: Info, wide: true },
];

export function App() {
  const [route, setRoute] = useState<Route>(routeOf(location.pathname));
  const [settings, patch] = useSettings();
  const shown = useFullScreen();
  useEffect(() => {
    void loadMedia();
  }, []);

  useEffect(() => {
    const onPop = () => setRoute(routeOf(location.pathname));
    addEventListener("popstate", onPop);
    if (location.pathname === "/") history.replaceState(null, "", "/listen");
    return () => removeEventListener("popstate", onPop);
  }, []);

  const more = useRef<HTMLDetailsElement>(null);
  useEffect(() => { if (more.current) more.current.open = false; }, [route]);
  const go = (r: Route) => {
    if (more.current) more.current.open = false;
    if (r !== route) history.pushState(null, "", r);
    setRoute(r);
    scrollTo(0, 0);
    document.getElementById("main")?.focus({ preventScroll: true });
  };

  const link = (r: Route) => ({
    href: r,
    "aria-current": route === r ? ("page" as const) : undefined,
    onClick: (e: MouseEvent) => {
      e.preventDefault();
      go(r);
    },
  });

  // A message for the person opposite fills the screen and the app's frame
  // goes; the app stays mounted underneath, so a running session carries on.
  return (
    <>
      {shown ? <FullScreen shown={shown} rate={settings.voiceRate} /> : null}
      <div class="app-frame" hidden={!!shown}>
      <a class="skip" href="#main">
        Skip to the main content
      </a>
      <header class="top page-wide">
        <a class="wordmark" {...link("/listen")}>
          <span class="wordmark-cell" aria-hidden="true">
            E
          </span>
          Echo
        </a>
        <nav class="app-nav" aria-label="Echo">
          {NAV.slice(0, 2).map(({ route: r, label, icon: Icon }) => (
            <a key={r} class="nav-item" {...link(r)}><Icon size={22} /><span>{label}</span></a>
          ))}
          <details class="nav-more" ref={more} onKeyDown={(event) => {
            if (event.key === "Escape" && more.current) {
              more.current.open = false;
              more.current.querySelector("summary")?.focus();
            }
          }}>
            <summary class="nav-item">{NAV.slice(2).find((item) => item.route === route)?.label ?? "More"} ▾</summary>
            <div>{NAV.slice(2).map(({ route: r, label, icon: Icon }) => (
              <a key={r} class="nav-item" {...link(r)}><Icon size={20} />{label}</a>
            ))}</div>
          </details>
        </nav>
      </header>
      {route === "/listen" ? (
        <Listen settings={settings} onSettings={patch} onGo={go} />
      ) : route === "/phrases" ? (
        <Phrases settings={settings} patch={patch} />
      ) : route === "/words" ? (
        <MyWords settings={settings} patch={patch} />
      ) : route === "/history" ? (
        <History settings={settings} onGo={go} />
      ) : route === "/settings" ? (
        <SettingsPage settings={settings} patch={patch} />
      ) : (
        <HowItWorks settings={settings} onListen={() => go("/listen")} />
      )}
      <footer class="foot page-wide">
        <p>
          by Liqian (Eric) Yan · <a href={document.documentElement.dataset.portfolio || "https://liqianyan.com"}>liqianyan.com</a>
        </p>
        <p>
          <a href="https://github.com/ericyan534-dev/echo">Source code</a>
        </p>
      </footer>
      </div>
    </>
  );
}
