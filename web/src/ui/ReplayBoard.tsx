import { useEffect, useRef, useState } from "preact/hooks";
import type { Ending, Refusal } from "../engine/protocol";
import { loadClips, startReplay, type Clip, type ReplayHandle } from "../engine/replay";
import { Again, Play, Stop } from "./icons";
import { refusalText } from "./words";
import { tint, WordStage } from "./WordStage";
import { useCards } from "./useCards";
import type { Settings } from "./settings";

type Phase = "idle" | "loading" | "playing" | "done" | "problem";

export function ReplayBoard({ settings, autoplay }: { settings: Settings; autoplay: number }) {
  const [clips, setClips] = useState<Clip[] | null>(null);
  const [active, setActive] = useState(0);
  const [phase, setPhase] = useState<Phase>("idle");
  const [heard, setHeard] = useState(0);
  const [heardUm, setHeardUm] = useState(false);
  const [problem, setProblem] = useState("");
  const [muted, setMuted] = useState(false);
  const handle = useRef<ReplayHandle | null>(null);
  const clock = useRef(0);
  const c = useCards({ ...settings, now: () => clock.current });

  useEffect(() => {
    loadClips().then(setClips, () => {
      setPhase("problem");
      setProblem("The recorded examples failed to load. Check the connection and reload the page.");
    });
    return () => handle.current?.stop();
  }, []);

  const play = async (index: number) => {
    if (!clips) return;
    handle.current?.stop();
    handle.current = null;
    setActive(index);
    setHeard(0);
    setHeardUm(false);
    c.reset();
    setPhase("loading");
    const result = await startReplay(
      clips[index],
      {
        onMessage(msg) {
          if (msg.type === "prediction") c.receive(msg);
        },
        onEnd(ending: Ending) {
          if (ending === "lost") {
            setPhase("problem");
            setProblem("The connection to Echo dropped during the example. Play it again to retry.");
          }
        },
        onProgress(words, pos) {
          clock.current = pos;
          setHeard(words);
        },
        onAcoustic() {
          setHeardUm(true);
        },
        onDone() {
          setPhase("done");
        },
      },
      { muted },
    );
    if (result === "failed") {
      setPhase("problem");
      setProblem("This browser failed to play the example. A current Chrome, Edge, Firefox or Safari will play it.");
      return;
    }
    if (typeof result === "string") {
      setPhase("problem");
      setProblem(refusalText(result as Refusal, "replay"));
      return;
    }
    handle.current = result;
    c.driver.current = result.driver;
    setPhase("playing");
  };

  useEffect(() => {
    if (autoplay > 0 && clips) void play(0);
  }, [autoplay, clips]);

  const clip = clips?.[active];
  const words = clip ? clip.words.slice(0, heard).map((w) => w.text) : [];

  return (
    <section class="board" aria-labelledby="board-title">
      <header class="board-head">
        <h2 id="board-title">Four recorded examples</h2>
        <p class="board-note">The voice is synthesized, and Echo’s detector runs on your device as each clip plays.</p>
      </header>
      <ol class="clips">
        {(clips ?? []).map((k, i) => (
          <li key={k.id}>
            <button
              type="button"
              class={`cell clip tint-${tint(k.found ?? "")}`}
              aria-current={i === active ? "true" : undefined}
              onClick={() => void play(i)}
            >
              <span class="clip-title">{k.title}</span>
              <span class="clip-cue">{k.cue}</span>
            </button>
          </li>
        ))}
      </ol>

      <div class="scene" id="scene">
        {clip ? (
          <div class="said">
            {clip.context.map((line, i) => (
              <p class="said-context" key={line}>
                <span class="said-who">{i === clip.context.length - 1 ? "They asked" : "Earlier"}</span> {line}
              </p>
            ))}
            <p class="said-line" aria-live="off">
              <span class="said-who">The speaker</span>{" "}
              {phase === "idle" ? `${clip.transcript} …` : words.join(" ")}
              {phase === "playing" && heard < clip.words.length ? <span class="caret" aria-hidden="true" /> : null}
              {heardUm ? <span class="heard"> heard a hesitation</span> : null}
            </p>
          </div>
        ) : null}

        <WordStage
          cards={c.cards}
          preview={phase === "idle" && clip?.found ? clip.found : undefined}
          waitingLabel={
            phase === "loading"
              ? "Getting the example ready."
              : phase === "problem"
                ? problem
                : phase === "done"
                  ? "This example has finished. Play it again to hear it once more."
                  : "Listening."
          }
          onHear={c.hear}
          onYes={c.yes}
          onNo={c.no}
          onChoose={c.choose}
        />
      </div>

      <div class="board-controls">
        {(phase === "playing" || phase === "loading") && !c.cards.current ? (
          <button type="button" class="btn btn-quiet" onClick={() => { handle.current?.stop(); setPhase("done"); }}>
            <Stop /> <span>Stop</span>
          </button>
        ) : (
          <button type="button" class="btn btn-primary" onClick={() => void play(active)} disabled={!clips}>
            {phase === "idle" ? <Play /> : <Again />}
            <span>{phase === "idle" ? `Play “${clip?.title ?? "the first example"}”` : "Play it again"}</span>
          </button>
        )}
        <label class="toggle">
          <input type="checkbox" checked={!muted} onChange={(e) => {
              const m = !(e.target as HTMLInputElement).checked;
              setMuted(m);
              handle.current?.setMuted(m);
            }} />
          <span>Play the sound</span>
        </label>
      </div>
    </section>
  );
}
