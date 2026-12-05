import { Mic, Play } from "./icons";

export function HowItWorks({ onListen, onHome }: { onListen(): void; onHome(): void }) {
  return (
    <main class="page listen how" id="main">
      <h1>How Echo works</h1>
      <p class="lede">
        Echo listens while you talk. When it notices you are stuck on a word, it shows the word it thinks you mean on a
        large card. You can tap the card to hear the word, say yes, or ask for another guess.
      </p>

      <h2>How it notices you are stuck</h2>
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
        before it, and your own list in My words, and offers up to three words.
      </p>

      <h2>Hints that give away a little or a lot</h2>
      <p class="band-note">
        Settings decides what a new card shows first. “The first sound” shows only the start of the word, such as
        “pl…” for plumber, until you tap it; “the word” shows it whole; “the word, spoken” also says it aloud.
      </p>

      <h2>Where your words go</h2>
      <div class="explain">
        <p>
          In Chrome and Edge on a computer, the browser turns your speech into text with its own speech service, run by
          the browser’s maker. In other browsers, Echo sends the sound of each sentence to its server, which has a
          cloud speech service turn it into text and keeps nothing.
        </p>
        <p>
          To suggest a word, Echo’s server sends the last few sentences of text, and your list from My words, to a
          cloud language model. The conversation lasts only as long as the session: it is deleted when you close the
          page, and a session lasts at most ten minutes.
        </p>
        <p>
          Your history, My words and settings stay in this browser on this device. History can be printed or saved as
          a spreadsheet for a therapist, and Settings can erase everything at once.
        </p>
      </div>

      <div class="actions">
        <button type="button" class="btn btn-primary btn-big" onClick={onListen}>
          <Mic /> <span>Start listening</span>
        </button>
        <button type="button" class="btn btn-quiet btn-big" onClick={onHome}>
          <Play /> <span>Watch the examples</span>
        </button>
      </div>
    </main>
  );
}
