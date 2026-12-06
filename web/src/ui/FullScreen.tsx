import { useEffect, useRef, useState } from "preact/hooks";
import { Back, Speaker, Turn } from "./icons";
import { showFullScreen, type Shown } from "./showStore";
import { speak } from "./speak";

/** A message for the person opposite, filling the screen. One way back. */
export function FullScreen({ shown, rate }: { shown: Shown; rate: number }) {
  const [flipped, setFlipped] = useState(false);
  const backRef = useRef<HTMLButtonElement>(null);
  const close = () => {
    showFullScreen(null);
    // Back where the person was, with focus on the page they left.
    requestAnimationFrame(() => document.getElementById("main")?.focus({ preventScroll: true }));
  };
  useEffect(() => {
    scrollTo(0, 0);
    backRef.current?.focus({ preventScroll: true });
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  return (
    <main class="fullscreen" id="shown" aria-label="Message for the person opposite">
      <div class={`fullscreen-message tint-${shown.tint}${flipped ? " is-flipped" : ""}`}>
        {shown.lead ? <p class="fullscreen-lead">{shown.lead}</p> : null}
        <p class={shown.text.length > 40 ? "fullscreen-text is-long" : "fullscreen-text"}>{shown.text}</p>
        {shown.contact ? (
          <p class="fullscreen-contact">
            {shown.contact.label}{" "}
            {shown.contact.phone ? (
              <a href={`tel:${shown.contact.phone.replace(/[^0-9+]/g, "")}`}>{shown.contact.phone}</a>
            ) : null}
          </p>
        ) : null}
      </div>
      <div class="fullscreen-actions">
        <button type="button" class="btn btn-quiet btn-big" onClick={() => speak(shown.speech ?? [shown.lead, shown.text].filter(Boolean).join(" "), rate)}>
          <Speaker /> <span>Read it aloud</span>
        </button>
        <button type="button" class="btn btn-quiet btn-big" aria-pressed={flipped} onClick={() => setFlipped(!flipped)}>
          <Turn /> <span>Turn it round</span>
        </button>
        <button type="button" class="btn btn-primary btn-big" ref={backRef} onClick={close}>
          <Back /> <span>Back</span>
        </button>
      </div>
    </main>
  );
}
