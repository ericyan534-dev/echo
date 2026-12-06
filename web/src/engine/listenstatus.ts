import type { Card } from "./cards";

export type ListenPhase = "live" | "paused" | "ended";

/** The Listen heading says what is happening now. */
export function listenHeading(phase: ListenPhase, typing: boolean, card: Card | null, asking: boolean): string {
  if (phase === "ended") return "Stopped";
  if (phase === "paused") return "Paused";
  if (asking) return "Finding another word";
  if (card?.status === "open") return "Is this your word?";
  if (card?.status === "yes") return "Found it";
  if (card?.status === "no") return typing ? "Ready for your sentence" : "Listening";
  return typing ? "Ready for your sentence" : "Listening";
}

/** How a session ended, as the connection reports it. */
export type SessionEnding = "closed" | "lost" | "time" | "idle" | "budget";

/** The sentence to keep on screen after a session ends without the person
 * asking: what they typed, or the words heard so far. Stop keeps nothing,
 * and neither does a spent daily budget, since starting again cannot help. */
export function keptSentence(ending: SessionEnding | null, typing: boolean, draft: string, said: string[]): string {
  if (!ending || ending === "closed" || ending === "budget") return "";
  return (typing ? draft : said.join(" ")).trim();
}
