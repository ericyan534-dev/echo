// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { addHistory } from "./history";
import { addMyWord, saveMyWords } from "./mywords";
import { DEFAULT_CARD, saveCard } from "./phrases";
import { endSetup, offerSetup } from "./setup";

beforeEach(() => localStorage.clear());

describe("first-run set-up", () => {
  it("is offered to someone with nothing set up, and not again once ended", () => {
    expect(offerSetup()).toBe(true);
    endSetup();
    expect(offerSetup()).toBe(false);
  });
  it("is not offered to someone who already has names, a card or a history", () => {
    saveMyWords(addMyWord([], "Priya", "", "person"));
    expect(offerSetup()).toBe(false);
    localStorage.clear();
    saveCard({ ...DEFAULT_CARD, name: "Ana" });
    expect(offerSetup()).toBe(false);
    localStorage.clear();
    addHistory({ word: "toaster", outcome: "found", sentence: "", at: 1 });
    expect(offerSetup()).toBe(false);
  });
});
