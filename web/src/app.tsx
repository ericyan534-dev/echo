import type { JSX } from "preact";
import { useEffect, useState } from "preact/hooks";
import { History } from "./ui/History";
import { HowItWorks } from "./ui/HowItWorks";
import { Book, Clock, Gear, Info, Mic } from "./ui/icons";
import { Home } from "./ui/Home";
import { Listen } from "./ui/Listen";
import { MyWords } from "./ui/MyWords";
import { SettingsPage } from "./ui/SettingsPage";
import { useSettings } from "./ui/settings";

export type Route = "/" | "/listen" | "/words" | "/history" | "/settings" | "/how";
const ROUTES: Route[] = ["/listen", "/words", "/history", "/settings", "/how"];
const routeOf = (path: string): Route => ROUTES.find((r) => path.startsWith(r)) ?? "/";

const NAV: { route: Route; label: string; icon: (p: { size?: number }) => JSX.Element }[] = [
  { route: "/listen", label: "Listen", icon: Mic },
  { route: "/words", label: "My words", icon: Book },
  { route: "/history", label: "History", icon: Clock },
  { route: "/settings", label: "Settings", icon: Gear },
  { route: "/how", label: "How it works", icon: Info },
];

export function App() {
  const [route, setRoute] = useState<Route>(routeOf(location.pathname));
  const [settings, patch] = useSettings();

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
          aria-current={route === "/" ? "page" : undefined}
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
        <nav class="app-nav" aria-label="Echo">
          {NAV.map(({ route: r, label, icon: Icon }) => (
            <a
              key={r}
              class="nav-item"
              href={r}
              aria-current={route === r ? "page" : undefined}
              onClick={(e) => {
                e.preventDefault();
                go(r);
              }}
            >
              <Icon size={22} />
              <span>{label}</span>
            </a>
          ))}
        </nav>
      </header>
      {route === "/" ? (
        <Home settings={settings} onListen={() => go("/listen")} onHow={() => go("/how")} />
      ) : route === "/listen" ? (
        <Listen settings={settings} onSettings={patch} onHome={() => go("/")} onGo={go} />
      ) : route === "/words" ? (
        <MyWords onListen={() => go("/listen")} />
      ) : route === "/history" ? (
        <History settings={settings} onListen={() => go("/listen")} onErased={() => patch({})} />
      ) : route === "/settings" ? (
        <SettingsPage settings={settings} patch={patch} />
      ) : (
        <HowItWorks onListen={() => go("/listen")} onHome={() => go("/")} />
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
