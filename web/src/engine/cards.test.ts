import { describe, expect, it } from "vitest";
import { choose, dismiss, emptyCards, onPrediction, sayNo, sayYes } from "./cards";
import type { PredictionMsg } from "./protocol";

const pred = (words: string[], over: Partial<PredictionMsg> = {}): PredictionMsg => ({
  type: "prediction",
  fragment: "I made some toast in the",
  trigger: "pause",
  served: "live",
  final: true,
  candidates: words.map((word) => ({ word, confidence: 0.9 })),
  ...over,
});

describe("cards", () => {
  it("shows the first word large and up to two alternates", () => {
    const s = onPrediction(emptyCards, pred(["toaster", "oven", "pan", "grill"]));
    expect(s.current?.word).toBe("toaster");
    expect(s.current?.alternates).toEqual(["oven", "pan"]);
  });

  it("keeps a streamed first word and fills in the rest", () => {
    let s = onPrediction(emptyCards, pred(["toaster"], { final: false }));
    expect(s.current?.partial).toBe(true);
    s = onPrediction(s, pred(["toaster", "oven"]));
    expect(s.current?.word).toBe("toaster");
    expect(s.current?.alternates).toEqual(["oven"]);
    expect(s.current?.partial).toBe(false);
    expect(s.recent).toEqual([]);
  });

  it("keeps the last three cards when new ones arrive", () => {
    let s = emptyCards;
    for (const w of ["a", "b", "c", "d", "e"]) s = onPrediction(s, pred([w], { fragment: w }));
    expect(s.current?.word).toBe("e");
    expect(s.recent.map((c) => c.word)).toEqual(["d", "c", "b"]);
  });

  it("an empty answer leaves the current card in place", () => {
    const s = onPrediction(emptyCards, pred(["toaster"]));
    expect(onPrediction(s, pred([], { fragment: "other" })).current?.word).toBe("toaster");
  });

  it("No moves the next guess up and remembers every rejected word", () => {
    let s = onPrediction(emptyCards, pred(["toaster", "oven"]));
    const a = sayNo(s);
    expect(a.rejected).toEqual(["toaster"]);
    expect(a.state.current?.word).toBe("oven");
    expect(a.state.asking).toBe(false);
    const b = sayNo(a.state);
    expect(b.rejected).toEqual(["toaster", "oven"]);
    expect(b.state.asking).toBe(true);
    s = onPrediction(b.state, pred(["grill", "oven"], { served: "reject" }));
    expect(s.current?.word).toBe("grill");
    expect(s.asking).toBe(false);
  });

  it("says so when there is no other guess", () => {
    const { state } = sayNo(onPrediction(emptyCards, pred(["toaster"])));
    expect(sayNo(state).rejected).toEqual([]);
    const s = onPrediction(state, pred([], { served: "reject" }));
    expect(s.current?.status).toBe("no");
  });

  it("Yes and choosing an alternate mark the answer", () => {
    const s = onPrediction(emptyCards, pred(["toaster", "oven"]));
    expect(sayYes(s).current?.status).toBe("yes");
    const c = choose(s, "oven");
    expect(c.current?.word).toBe("oven");
    expect(c.current?.alternates).toEqual(["toaster"]);
    expect(dismiss(c).recent[0].word).toBe("oven");
  });
});
