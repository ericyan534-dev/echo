import { useState } from "preact/hooks";
import { Mic, Play } from "./icons";
import { ReplayBoard } from "./ReplayBoard";
import type { Settings } from "./settings";

/** Everything about how Echo works lives here, away from the tabs a person
 * uses: the four recorded examples, the signs it listens for, where words go,
 * and what has been measured. */
export function HowItWorks({ settings, onListen }: { settings: Settings; onListen(): void }) {
  const [autoplay, setAutoplay] = useState(0);
  return (
    <main id="main" class="how">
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
                document.getElementById("scene")?.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "center" });
              }}
            >
              <Play /> <span>Watch an example</span>
            </button>
            <a
              class="btn btn-quiet btn-big"
              href="/listen"
              onClick={(e) => {
                e.preventDefault();
                onListen();
              }}
            >
              <Mic /> <span>Start listening</span>
            </a>
          </div>
        </div>
        <ReplayBoard settings={settings} autoplay={autoplay} />
      </div>

      <section class="band page-wide" aria-labelledby="how-title">
        <h2 id="how-title">How Echo notices you are stuck</h2>
        <dl class="signs">
          <div class="sign">
            <dt>A pause</dt>
            <dd>You stop in the middle of a sentence for longer than your usual pause. Settings can measure yours.</dd>
          </div>
          <div class="sign">
            <dt>An “um” or an “uh”</dt>
            <dd>A small model on your own device hears it, because most speech-to-text drops it from the words.</dd>
          </div>
          <div class="sign">
            <dt>Talking around the word</dt>
            <dd>You say “what’s it called” or “the thing”, and Echo reads the description.</dd>
          </div>
        </dl>
        <p class="band-note">
          You can also ask at any time with Help me find a word. Echo then reads the sentence so far, the conversation
          before it, and your own list in My words, and offers up to three words. Settings decides whether a new card
          shows only the first sound until you tap it, the whole word, or the word spoken aloud.
        </p>
      </section>

      <section class="band page-wide" aria-labelledby="where-title">
        <h2 id="where-title">Where your words go</h2>
        <div class="explain">
          <p>
            In Chrome and Edge on a computer, the browser turns your speech into text with its own speech service, run
            by the browser’s maker. In other browsers, Echo sends the sound of each sentence to its server, which has a
            cloud speech service turn it into text and keeps nothing. Echo’s own listener for “um”, “uh” and held sounds
            runs on your device; of the sound it hears, only the moments it notices leave it.
          </p>
          <p>
            To suggest a word, Echo’s server sends the last few sentences of text and your list from My words to a
            cloud language model. A conversation lasts only as long as the session: it is deleted when you close the
            page, and a session lasts at most ten minutes.
          </p>
          <p>
            History, My words, your phrases, your card and settings stay in this browser on this device. Settings can
            save them all to a backup file, and erase them.
          </p>
          <p>
            Page visits are counted with Cloudflare Web Analytics, without cookies: the page’s address, the page you
            came from, how long it took to load, your browser and your country. Nothing you say or type, and none of
            your lists, photos or recordings, is part of it.
          </p>
        </div>
      </section>

      <section class="band page-wide" aria-labelledby="numbers-title">
        <h2 id="numbers-title">What has been measured</h2>
        <dl class="signs">
          <div class="sign">
            <dt>36 of 39</dt>
            <dd>“Um”s caught in a test conversation, a median 540 ms before a pause alone would have fired.</dd>
          </div>
          <div class="sign">
            <dt>54 of 60</dt>
            <dd>Written stalled sentences where Echo’s first guess was the intended word; 58 of 60 in its top three.</dd>
          </div>
          <div class="sign">
            <dt>3 of 51</dt>
            <dd>Word searches in recorded speech from people with aphasia where the intended word was in Echo’s top three, which is why My words matters so much.</dd>
          </div>
        </dl>
      </section>
    </main>
  );
}
