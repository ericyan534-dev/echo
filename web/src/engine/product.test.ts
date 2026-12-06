// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { makeBackup, restoreBackup } from "./backup";
import { addHistory, readHistory } from "./history";
import { addMyWord, filterMyWords, hasMyWord, normalizeMyWords, readMyWords, saveMyWords } from "./mywords";
import { addPhrase, cardSpeech, DEFAULT_PHRASES, normalizeCard, readCard, readPhrases, saveCard, savePhrases } from "./phrases";
import { quickOf, readBook } from "./phrasebook";
import { addPractice, cueFor, readPractice, stuckWords } from "./practice";

beforeEach(() => localStorage.clear());

describe("My words by kind", () => {
  it("keeps the kind, migrates old entries to Other, filters and searches", () => {
    expect(normalizeMyWords([{ word: "Priya", note: "my daughter" }])).toEqual([
      { word: "Priya", note: "my daughter", kind: "other" },
    ]);
    let list = addMyWord([], "Priya", "my daughter", "person");
    list = addMyWord(list, "Lisbon", "where I grew up", "place");
    list = addMyWord(list, "Metformin", "morning tablet", "medicine");
    saveMyWords(list);
    const back = readMyWords();
    expect(filterMyWords(back, "place", "").map((w) => w.word)).toEqual(["Lisbon"]);
    expect(filterMyWords(back, "all", "tablet").map((w) => w.word)).toEqual(["Metformin"]);
    expect(filterMyWords(back, "all", "PRI").map((w) => w.word)).toEqual(["Priya"]);
    expect(hasMyWord(back, " lisbon ")).toBe(true);
  });
});

describe("quick phrases and my card", () => {
  it("starts with defaults, adds without duplicates, and persists", () => {
    expect(readPhrases()).toEqual(DEFAULT_PHRASES);
    let list = addPhrase(readPhrases(), "  Where is the bathroom?  ");
    list = addPhrase(list, "Where is the bathroom?");
    savePhrases(list);
    expect(readPhrases().at(-1)).toBe("Where is the bathroom?");
    expect(readPhrases()).toHaveLength(DEFAULT_PHRASES.length + 1);
    savePhrases([]);
    expect(readPhrases()).toEqual([]);
  });

  it("speaks the card in order and keeps only phone characters", () => {
    saveCard({ name: "Ana", message: "I have aphasia.", contactName: "Rui", contactPhone: "+351 912 (345) abc" });
    const card = readCard();
    expect(card.contactPhone).toBe("+351 912 (345) ");
    expect(cardSpeech(card)).toBe("My name is Ana. I have aphasia. If I need help, please call Rui, +351 912 (345) .");
    expect(normalizeCard({}).message).toContain("I have aphasia");
  });
});

describe("practice", () => {
  it("lists words offered more than once or confirmed, most frequent first", () => {
    const e = (word: string, outcome: "found" | "no", at: number, sentence = "s") => ({ word, outcome, at, sentence });
    const list = stuckWords([e("toaster", "no", 1), e("toaster", "found", 2, "I made toast in the"), e("pan", "no", 3), e("Boston", "found", 4)]);
    expect(list.map((s) => [s.word, s.times, s.found])).toEqual([["toaster", 2, 1], ["Boston", 1, 1]]);
    expect(list[0].sentence).toBe("I made toast in the");
  });
  it("walks the cue ladder", () => {
    expect(cueFor("plumber", "I need to call the", "sentence")).toBe("I need to call the …");
    expect(cueFor("plumber", "", "sound")).toBe("pl…");
    expect(cueFor("plumber", "", "word")).toBe("plumber");
  });
});

describe("backup", () => {
  it("round-trips everything Echo keeps", () => {
    saveMyWords(addMyWord([], "Priya", "my daughter", "person"));
    savePhrases(["Hello."]);
    saveCard({ name: "Ana", message: "m", contactName: "", contactPhone: "" });
    addHistory({ word: "toaster", outcome: "found", sentence: "x", at: 5 });
    addPractice({ word: "toaster", cue: "sound", at: 6 });
    localStorage.setItem("echo.settings.v1", JSON.stringify({ theme: "dark" }));
    const file = JSON.stringify(makeBackup());
    localStorage.clear();
    const r = restoreBackup(file);
    expect(r).toEqual({ myWords: 1, phrases: expect.any(Number), history: 1, practice: 1, card: true, settings: true });
    expect(readMyWords()[0].kind).toBe("person");
    expect(quickOf(readBook())).toEqual(["Hello."]);
    expect(readCard().name).toBe("Ana");
    expect(readHistory()[0].word).toBe("toaster");
    expect(readPractice()).toEqual([{ word: "toaster", cue: "sound", at: 6 }]);
    expect(JSON.parse(localStorage.getItem("echo.settings.v1")!).theme).toBe("dark");
  });
  it("refuses other files in plain words", () => {
    expect(() => restoreBackup("{nope")).toThrow("something other than an Echo backup");
    expect(() => restoreBackup(JSON.stringify({ format: "x" }))).toThrow();
  });
});
