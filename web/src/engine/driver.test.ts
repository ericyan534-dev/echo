import { describe, expect, it } from "vitest";
import { Driver } from "./driver";
import type { ClientMsg } from "./protocol";

function make() {
  const sent: ClientMsg[] = [];
  return { sent, d: new Driver({ send: (m) => sent.push(m) }) };
}

describe("Driver", () => {
  it("sends no ticks before anything has been said", () => {
    const { sent, d } = make();
    for (let t = 0; t < 5000; t += 250) d.tick(t);
    expect(sent).toEqual([]);
  });

  it("ticks during a pause and closes the sentence after 2.5 s", () => {
    const { sent, d } = make();
    d.word("toast", 0, 300);
    for (let t = 500; t <= 3000; t += 250) d.tick(t);
    expect(sent.filter((m) => m.type === "silence")).toHaveLength(11);
    expect(sent.at(-1)).toEqual({ type: "turn_end" });
  });

  it("allows 4 s to finish the sentence after a suggestion", () => {
    const { sent, d } = make();
    d.word("toast", 0, 300);
    d.suggestionShown(1600);
    for (let t = 500; t <= 3500; t += 250) d.tick(t);
    expect(sent.some((m) => m.type === "turn_end")).toBe(false);
    d.tick(4400);
    expect(sent.at(-1)).toEqual({ type: "turn_end" });
  });

  it("drops empty words and forwards acoustic events", () => {
    const { sent, d } = make();
    d.word("  ", 0, 10);
    d.acoustic({ kind: "filler", at_ms: 900, confidence: 0.9 });
    expect(sent).toEqual([{ type: "acoustic", kind: "filler", at_ms: 900, confidence: 0.9 }]);
  });
});

describe("Driver, on request and feedback", () => {
  it("sends typed words spaced like speech, then help, accept and heard", () => {
    const sent: ClientMsg[] = [];
    const d = new Driver({ send: (m) => sent.push(m) });
    d.typed(["I", "made", "toast"], 10000);
    d.help();
    d.accept("toaster");
    d.heard("toaster");
    expect(sent.slice(0, 3)).toEqual([
      { type: "word", text: "I", start_ms: 9150, end_ms: 9400 },
      { type: "word", text: "made", start_ms: 9450, end_ms: 9700 },
      { type: "word", text: "toast", start_ms: 9750, end_ms: 10000 },
    ]);
    expect(sent.slice(3)).toEqual([
      { type: "help" },
      { type: "accept", word: "toaster" },
      { type: "heard", word: "toaster" },
    ]);
  });
});
