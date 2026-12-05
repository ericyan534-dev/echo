import { useState } from "preact/hooks";
import { liveListeningSupported } from "../engine/transcriber";
import { Keyboard, Mic, Play } from "./icons";
import { ReplayBoard } from "./ReplayBoard";
import type { Settings } from "./settings";

export function Home({ settings, onListen }: { settings: Settings; onListen(): void }) {
  const [autoplay, setAutoplay] = useState(0);
  const live = liveListeningSupported();
  return (
    <main id="main">
      <div class="hero page-wide">
        <div class="hero-copy" data-enter>
          <p class="kicker">A word-finding aid built for aphasia</p>
          <h1>When a word won’t come, Echo shows it.</h1>
          <p class="lede">
            Echo listens while you talk. When you stop in the middle of a sentence, say “um”, or describe the thing you
            mean, it puts the word it thinks you want on a large card you can tap to hear.
          </p>
          <div class="actions">
            <button
              type="button"
              class="btn btn-primary btn-big"
              onClick={() => {
                setAutoplay((n) => n + 1);
                const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
                document
                  .getElementById("scene")
                  ?.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "center" });
              }}
            >
              <Play /> <span>Watch it work</span>
            </button>
            <a
              class="btn btn-quiet btn-big"
              href="/listen"
              onClick={(e) => {
                e.preventDefault();
                onListen();
              }}
            >
              {live ? <Mic /> : <Keyboard />} <span>{live ? "Try it with my voice" : "Try it by typing"}</span>
            </a>
          </div>
          <p class="fine">
            {live
              ? "The examples play in any browser. Trying it with your voice uses the microphone, in Chrome or Edge on a computer; typing works everywhere."
              : "The examples play in this browser, and you can try Echo by typing. Speaking to it needs Chrome or Edge on a computer for now."}
          </p>
        </div>
        <ReplayBoard settings={settings} autoplay={autoplay} />
      </div>

      <section class="band page-wide" aria-labelledby="how-title">
        <h2 id="how-title">How Echo notices you are stuck</h2>
        <dl class="signs">
          <div class="sign">
            <dt>A pause</dt>
            <dd>You stop for more than a second in the middle of a sentence.</dd>
          </div>
          <div class="sign">
            <dt>An “um” or an “uh”</dt>
            <dd>A small model on your own computer hears it, because speech-to-text drops it from the words.</dd>
          </div>
          <div class="sign">
            <dt>Talking around the word</dt>
            <dd>You say “what’s it called” or “the thing”, and Echo reads the description.</dd>
          </div>
        </dl>
        <p class="band-note">
          Then a language model reads the sentence so far and the conversation before it, and offers up to three words.
          Names you mentioned earlier count, which is how the last example finds Boston.
        </p>
      </section>
    </main>
  );
}
