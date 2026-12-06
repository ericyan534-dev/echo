// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { firstSound } from "./cue";
import { addHistory, eraseEverything, historyCsv, readHistory } from "./history";
import { addMyWord, hintsOf, readMyWords, saveMyWords } from "./mywords";

describe("firstSound", () => {
  it("gives the consonants before the first vowel", () => {
    expect(firstSound("plumber")).toBe("pl");
    expect(firstSound("toaster")).toBe("t");
    expect(firstSound("Boston")).toBe("B");
    expect(firstSound("street")).toBe("str");
    expect(firstSound("oven")).toBe("o");
  });
});

describe("My words", () => {
  beforeEach(() => localStorage.clear());
  it("adds, refuses duplicates, persists and becomes hints", () => {
    let list = addMyWord([], " Priya ", "my daughter");
    list = addMyWord(list, "priya", "again");
    list = addMyWord(list, "Biscuit", "the dog");
    saveMyWords(list);
    expect(readMyWords()).toEqual([
      { word: "Biscuit", note: "the dog", kind: "other" },
      { word: "Priya", note: "my daughter", kind: "other" },
    ]);
    expect(hintsOf(readMyWords())).toEqual(["Biscuit", "Priya"]);
  });
});

describe("history export and erase", () => {
  beforeEach(() => localStorage.clear());
  it("writes a CSV oldest first with quoting", () => {
    addHistory({ word: "toaster", outcome: "found", sentence: "I made, some toast", at: Date.UTC(2026, 11, 6, 9) });
    addHistory({ word: "oven", outcome: "no", sentence: "x", at: Date.UTC(2026, 11, 6, 8) });
    expect(historyCsv(readHistory())).toBe(
      "time,word,what happened,sentence,cue\n" +
        "2026-12-06T08:00:00.000Z,oven,\"No, a different word\",x,\n" +
        "2026-12-06T09:00:00.000Z,toaster,\"Yes, that was the word\",\"I made, some toast\",\n",
    );
  });
  it("erases only what Echo keeps", () => {
    localStorage.setItem("echo.settings.v1", "{}");
    localStorage.setItem("other", "keep");
    addHistory({ word: "a", outcome: "found", sentence: "", at: 1 });
    eraseEverything();
    expect(Object.keys(localStorage)).toEqual(["other"]);
  });
});
