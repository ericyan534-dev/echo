// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { backupStatus, markBackedUp } from "./backup";
import { micChoices } from "./devices";
import { addMyWord, saveMyWords } from "./mywords";
import { saveCard, DEFAULT_CARD } from "./phrases";
import { readSettings } from "../ui/settings";

beforeEach(() => localStorage.clear());

describe("plain microphone list", () => {
  it("puts this device's microphone first and leaves out the browser's aliases", () => {
    const { choices, namesHidden } = micChoices([
      { deviceId: "default", label: "Default - MacBook Microphone", groupId: "g1" },
      { deviceId: "a1", label: "MacBook Microphone", groupId: "g1" },
      { deviceId: "communications", label: "Communications", groupId: "g3" },
      { deviceId: "b2", label: "USB headset", groupId: "g2" },
    ]);
    expect(choices.map((c) => c.label)).toEqual(["This device’s microphone", "USB headset"]);
    expect(choices[0].id).toBe("");
    expect(namesHidden).toBe(false);
  });
  it("says when the browser is hiding the names", () => {
    expect(micChoices([{ deviceId: "", label: "" }])).toEqual({
      choices: [{ id: "", label: "This device’s microphone" }],
      namesHidden: true,
    });
    expect(micChoices([{ deviceId: "x", label: "" }]).choices[1].label).toBe("Another microphone 1");
  });
});

describe("lock", () => {
  it("is off by default and only on when saved as true", () => {
    expect(readSettings().locked).toBe(false);
    localStorage.setItem("echo.settings.v1", JSON.stringify({ locked: "yes" }));
    expect(readSettings().locked).toBe(false);
    localStorage.setItem("echo.settings.v1", JSON.stringify({ locked: true }));
    expect(readSettings().locked).toBe(true);
  });
});

describe("backup reminder", () => {
  it("is due once the person's own lists hold three things and have changed since the last backup", () => {
    expect(backupStatus()).toEqual({ last: null, due: false });
    let words = addMyWord([], "Priya", "", "person");
    words = addMyWord(words, "Lisbon", "", "place");
    saveMyWords(words);
    expect(backupStatus().due).toBe(false);
    saveCard({ ...DEFAULT_CARD, name: "Ana" });
    expect(backupStatus()).toEqual({ last: null, due: true });
    markBackedUp(localStorage, 1000);
    expect(backupStatus()).toEqual({ last: 1000, due: false });
    saveMyWords(addMyWord(words, "Biscuit", "", "other"));
    expect(backupStatus()).toEqual({ last: 1000, due: true });
  });
});
