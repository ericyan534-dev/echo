// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { eraseEverything, historyCsv, outcomeMark } from "./history";
import { addPractice, normalizeCues, practiceOf, practiceSteps, readPractice } from "./practice";
import { readSettings } from "../ui/settings";

beforeEach(() => localStorage.clear());

describe("practice settings", () => {
  it("offers the chosen cues from the least help or the most, never none", () => {
    expect(practiceSteps(["sentence", "sound", "word"], "least")).toEqual(["sentence", "sound", "word"]);
    expect(practiceSteps(["word", "sentence"], "least")).toEqual(["sentence", "word"]);
    expect(practiceSteps(["sentence", "sound", "word"], "most")).toEqual(["word", "sound", "sentence"]);
    expect(practiceSteps([], "least")).toEqual(["word"]);
  });
  it("reads old settings without practice choices as every cue, least help first", () => {
    localStorage.setItem("echo.settings.v1", JSON.stringify({ theme: "dark" }));
    const s = readSettings();
    expect(s.practiceCues).toEqual(["sentence", "sound", "word"]);
    expect(s.practiceOrder).toBe("least");
    expect(normalizeCues(["nonsense"])).toEqual(["sentence", "sound", "word"]);
  });
});

describe("which cue helped", () => {
  it("records each practice and reports the cue from the last time the word was said", () => {
    addPractice({ word: "plumber", cue: "word", at: 1 });
    addPractice({ word: "Plumber", cue: null, at: 2 });
    addPractice({ word: "plumber", cue: "sound", at: 3 });
    addPractice({ word: "oven", cue: null, at: 4 });
    const log = readPractice();
    expect(practiceOf(log, "plumber")).toEqual({ times: 3, cue: "sound" });
    expect(practiceOf(log, "oven")).toEqual({ times: 1, cue: null });
    expect(practiceOf(log, "kettle")).toEqual({ times: 0, cue: null });
  });
  it("puts practice rows and the cue into the CSV, oldest first", () => {
    const csv = historyCsv(
      [{ word: "plumber", outcome: "found", sentence: "call the", at: Date.UTC(2026, 11, 6, 9) }],
      [
        { word: "plumber", cue: "sound", at: Date.UTC(2026, 11, 6, 10) },
        { word: "plumber", cue: null, at: Date.UTC(2026, 11, 6, 8) },
      ],
    );
    expect(csv.split("\n")).toEqual([
      "time,word,what happened,sentence,cue",
      "2026-12-06T08:00:00.000Z,plumber,\"Practised, stopped before saying it\",,",
      "2026-12-06T09:00:00.000Z,plumber,\"Yes, that was the word\",call the,",
      "2026-12-06T10:00:00.000Z,plumber,Practised and said it,,the first sound",
      "",
    ]);
  });
  it("is erased with everything else", () => {
    addPractice({ word: "plumber", cue: "sound", at: 1 });
    eraseEverything();
    expect(readPractice()).toEqual([]);
  });
});

describe("History marks", () => {
  it("name each answer in a word", () => {
    expect([outcomeMark("found"), outcomeMark("no"), outcomeMark("none")]).toEqual(["Yes", "No", "No more guesses"]);
  });
});
