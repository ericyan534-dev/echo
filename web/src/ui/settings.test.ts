// @vitest-environment happy-dom
import { beforeEach, describe, expect, it } from "vitest";
import { readSettings } from "./settings";

describe("readSettings", () => {
  beforeEach(() => localStorage.clear());
  it("fills defaults, migrates the old speak switch, and clamps the pause", () => {
    localStorage.setItem("echo.settings.v1", JSON.stringify({ speakAutomatically: true, pauseMs: 99999, theme: "dark" }));
    const s = readSettings();
    expect(s.hint).toBe("spoken");
    expect(s.pauseMs).toBe(4000);
    expect(s.theme).toBe("dark");
    expect(s.textSize).toBe("standard");
    expect("speakAutomatically" in s).toBe(false);
  });
  it("survives junk", () => {
    localStorage.setItem("echo.settings.v1", "{oops");
    expect(readSettings().pauseMs).toBe(1300);
  });
});
