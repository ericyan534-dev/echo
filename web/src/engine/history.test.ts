// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { addHistory, clearHistory, readHistory } from "./history";

describe("history", () => {
  beforeEach(() => localStorage.clear());

  it("keeps entries newest first across reads, and clears", () => {
    addHistory({ word: "toaster", outcome: "found", sentence: "I made some toast in the", at: 1 });
    addHistory({ word: "Tokyo", outcome: "found", sentence: "We are flying to", at: 2 });
    expect(readHistory().map((e) => e.word)).toEqual(["Tokyo", "toaster"]);
    clearHistory();
    expect(readHistory()).toEqual([]);
  });

  it("survives a corrupted store", () => {
    localStorage.setItem("echo.history.v1", "{nope");
    expect(readHistory()).toEqual([]);
  });
});
