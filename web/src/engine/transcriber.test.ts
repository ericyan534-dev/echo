// @vitest-environment happy-dom
import { afterEach, describe, expect, it } from "vitest";
import { liveListeningSupported, tokenize } from "./transcriber";

const nav = (data?: { mobile: boolean; brands: { brand: string }[] }) =>
  ({ userAgentData: data }) as unknown as Navigator;

describe("liveListeningSupported", () => {
  afterEach(() => {
    delete (window as unknown as Record<string, unknown>).webkitSpeechRecognition;
  });

  it("is false without speech recognition (Firefox)", () => {
    expect(liveListeningSupported(nav({ mobile: false, brands: [{ brand: "Chromium" }] }))).toBe(false);
  });

  it("is true for Chrome and Edge on a computer only", () => {
    (window as unknown as Record<string, unknown>).webkitSpeechRecognition = function Rec() {};
    expect(liveListeningSupported(nav({ mobile: false, brands: [{ brand: "Google Chrome" }] }))).toBe(true);
    expect(liveListeningSupported(nav({ mobile: false, brands: [{ brand: "Microsoft Edge" }] }))).toBe(true);
    expect(liveListeningSupported(nav({ mobile: true, brands: [{ brand: "Google Chrome" }] }))).toBe(false);
    expect(liveListeningSupported(nav(undefined))).toBe(false); // Safari exposes no userAgentData
  });
});

describe("tokenize", () => {
  it("splits on any whitespace", () => {
    expect(tokenize("  I made\tsome  toast ")).toEqual(["I", "made", "some", "toast"]);
  });
});
