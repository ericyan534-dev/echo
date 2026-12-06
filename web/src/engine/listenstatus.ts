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
