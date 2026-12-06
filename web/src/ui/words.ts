import type { Ending, Refusal } from "../engine/protocol";

/** Every state the page can be in, said in words. */
export function refusalText(r: Refusal, mode: "live" | "replay"): string {
  switch (r) {
    case "paused":
      return "Live listening is switched off at the moment. The recorded examples on the first page still work.";
    case "budget_exhausted":
      return "Today's demonstration budget is used up, so live listening opens again tomorrow. The recorded examples still work.";
    case "busy":
      return "Echo is helping as many people as it can at once right now. Try again in a minute.";
    case "rate_limited":
      return "This connection has started many sessions in the last hour. Try again later.";
    case "offline":
      return mode === "live"
        ? "Echo's server is out of reach right now. Check the connection and try again."
        : "Echo's server is out of reach right now, and the example needs it. Check the connection and try again.";
  }
}

export function endingText(e: Ending, minutes: number): string {
  switch (e) {
    case "time":
      return `Each session lasts up to ${minutes} minutes, and this one has reached that. Start again to keep going.`;
    case "idle":
      return "Echo stopped listening after a long quiet spell. Start again when you are ready.";
    case "budget":
      return "Today's demonstration budget is used up, so live listening opens again tomorrow. The recorded examples still work.";
    case "lost":
      return "The connection to Echo dropped. Your words stay on screen; start again to carry on.";
    case "closed":
      return "Echo has stopped listening.";
  }
}
