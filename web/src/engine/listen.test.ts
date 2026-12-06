// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { emptyCards, onPrediction, sayYes, undoYes } from "./cards";
import { addHistory, readHistory, removeLatest } from "./history";
import { listenHeading } from "./listenstatus";
import { quickPhrases } from "./phrases";
import type { PredictionMsg } from "./protocol";

const pred: PredictionMsg = {
  type: "prediction", fragment: "I made some toast in the", trigger: "request", served: "live", final: true,
  candidates: [{ word: "toaster", confidence: 1 }, { word: "oven", confidence: 0.8 }],
};

describe("Listen heading follows what is happening", () => {
  it("covers every state", () => {
    const open = onPrediction(emptyCards, pred);
    expect(listenHeading("live", false, null, false)).toBe("Listening");
    expect(listenHeading("live", true, null, false)).toBe("Ready for your sentence");
    expect(listenHeading("live", false, open.current, false)).toBe("Is this your word?");
    expect(listenHeading("live", false, sayYes(open).current, false)).toBe("Found it");
    expect(listenHeading("live", false, open.current, true)).toBe("Finding another word");
    expect(listenHeading("paused", false, open.current, false)).toBe("Paused");
    expect(listenHeading("ended", true, null, false)).toBe("Stopped");
  });
});

describe("undo a Yes", () => {
  beforeEach(() => localStorage.clear());
  it("reopens the card and removes only the newest matching history entry", () => {
    const yes = sayYes(onPrediction(emptyCards, pred));
    expect(undoYes(yes).current?.status).toBe("open");
    expect(undoYes(onPrediction(emptyCards, pred)).current?.status).toBe("open");
    addHistory({ word: "toaster", outcome: "found", sentence: "a", at: 1 });
    addHistory({ word: "toaster", outcome: "no", sentence: "b", at: 2 });
    addHistory({ word: "toaster", outcome: "found", sentence: "c", at: 3 });
    removeLatest("toaster", "found");
    expect(readHistory().map((e) => e.sentence)).toEqual(["b", "a"]);
  });
});

describe("quick phrases", () => {
  it("are the first four the person keeps", () => {
    expect(quickPhrases(["a", "b", "c", "d", "e"])).toEqual(["a", "b", "c", "d"]);
    expect(quickPhrases(["a"])).toEqual(["a"]);
  });
});
