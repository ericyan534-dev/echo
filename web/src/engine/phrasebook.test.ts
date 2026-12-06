// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { makeBackup, restoreBackup } from "./backup";
import {
  addGroup,
  addTo,
  DEFAULT_BOOK,
  moveGroup,
  movePhrase,
  normalizeBook,
  quickOf,
  readBook,
  removeFrom,
  removeGroup,
  saveBook,
} from "./phrasebook";
import { DEFAULT_PHRASES } from "./phrases";

beforeEach(() => localStorage.clear());

describe("phrase groups", () => {
  it("start with Quick, Needs, Feelings, People and Out and about", () => {
    expect(readBook().map((g) => g.name)).toEqual(["Quick", "Needs", "Feelings", "People", "Out and about"]);
    expect(quickOf(readBook())).toEqual(DEFAULT_PHRASES);
  });
  it("move an old single list into Quick and keep the other groups", () => {
    localStorage.setItem("echo.phrases.v1", JSON.stringify(["Where is the bathroom?", "Hello."]));
    const book = readBook();
    expect(quickOf(book)).toEqual(["Where is the bathroom?", "Hello."]);
    expect(book).toHaveLength(DEFAULT_BOOK.length);
  });
  it("keep, reorder and remove phrases within a group", () => {
    let book = addTo(readBook(), "needs", "  I need my glasses.  ");
    book = addTo(book, "needs", "I need my glasses.");
    const needs = () => book.find((g) => g.id === "needs")!.phrases;
    expect(needs().filter((p) => p === "I need my glasses.")).toHaveLength(1);
    book = movePhrase(book, "needs", "I need my glasses.", -1);
    expect(needs().at(-2)).toBe("I need my glasses.");
    book = movePhrase(book, "needs", needs()[0], -1);
    expect(needs()[0]).toBe(DEFAULT_BOOK[1].phrases[0]);
    book = removeFrom(book, "needs", "I need my glasses.");
    expect(needs()).toEqual(DEFAULT_BOOK[1].phrases);
  });
  it("add the person's own groups, reorder groups with Quick kept first, and remove only their own", () => {
    let book = addGroup(readBook(), "Church", 1);
    expect(addGroup(book, "church", 2)).toBe(book);
    expect(book.at(-1)).toMatchObject({ name: "Church", own: true });
    book = moveGroup(book, book.at(-1)!.id, -1);
    expect(book.at(-2)!.name).toBe("Church");
    expect(moveGroup(book, "quick", 1)).toBe(book);
    expect(moveGroup(book, "needs", -1)).toBe(book);
    expect(removeGroup(book, "needs")).toEqual(book);
    expect(removeGroup(book, book.at(-2)!.id).some((g) => g.name === "Church")).toBe(false);
  });
  it("repair a stored book: built-ins restored, Quick first, junk dropped", () => {
    const book = normalizeBook([{ id: "needs", name: "x", phrases: ["a", "a", 3] }, { id: "quick", phrases: [] }, null, { id: "", name: "y" }]);
    expect(book[0].id).toBe("quick");
    expect(book.find((g) => g.id === "needs")).toMatchObject({ name: "Needs", phrases: ["a"] });
    expect(book).toHaveLength(DEFAULT_BOOK.length);
  });
  it("travel in the backup file, and an older backup's flat list lands in Quick", () => {
    saveBook(addTo(readBook(), "people", "Call Priya."));
    const file = JSON.stringify(makeBackup());
    localStorage.clear();
    restoreBackup(file);
    expect(readBook().find((g) => g.id === "people")!.phrases.at(-1)).toBe("Call Priya.");
    localStorage.clear();
    restoreBackup(JSON.stringify({ format: "echo-backup", version: 1, phrases: ["Hello."], myWords: [] }));
    expect(quickOf(readBook())).toEqual(["Hello."]);
  });
});
