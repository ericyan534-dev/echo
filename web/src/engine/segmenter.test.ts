import { describe, expect, it } from "vitest";
import { Segmenter, type Segment } from "./segmenter";

const frame = (v = 0.1) => new Float32Array(1600).fill(v);

function run(pattern: string): Segment[] {
  // "s" = a speech frame, "." = a quiet frame, 100 ms each, starting at t=100
  const out: Segment[] = [];
  const seg = new Segmenter((s) => out.push(s));
  [...pattern].forEach((c, i) => seg.push(frame(), c === "s" ? 0.9 : 0.1, (i + 1) * 100));
  return out;
}

describe("Segmenter", () => {
  it("cuts at 500 ms of quiet and keeps 300 ms from before the speech", () => {
    const out = run("....ssssss.......");
    expect(out).toHaveLength(1);
    expect(out[0].startMs).toBe(100); // three pre-roll frames before t=500
    expect(out[0].pcm.length).toBe((3 + 6 + 5) * 1600);
  });

  it("keeps a short pause inside one segment", () => {
    expect(run("sss....sss.......")).toHaveLength(1);
  });

  it("drops a click shorter than 300 ms of speech", () => {
    expect(run("..s.........")).toHaveLength(0);
  });

  it("splits long speech at eight seconds", () => {
    expect(run("s".repeat(100) + ".......").length).toBe(2);
  });

  it("remembers when speech was last heard", () => {
    const seg = new Segmenter(() => {});
    seg.push(frame(), 0.9, 1000);
    seg.push(frame(), 0.1, 1100);
    expect(seg.lastSpeechMs).toBe(1000);
  });
});
