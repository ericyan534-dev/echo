import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as ort from "onnxruntime-node";
import { describe, expect, it } from "vitest";
import expected from "./__fixtures__/acoustic_expected.json";
import { AcousticEngine, ProlongationTracker, type AcousticModels } from "./acoustic";
import { loadModels, type OrtLike } from "./models";

const PUBLIC = resolve(__dirname, "../../public");

function clipPcm(id: string): Float32Array {
  const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", `${PUBLIC}/replay/${id}.flac`, "-f", "s16le", "-"]);
  const view = new Int16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
  return Float32Array.from(view, (v) => v / 32768);
}

async function models(): Promise<AcousticModels> {
  const file = (name: string) => new Uint8Array(readFileSync(`${PUBLIC}/models/${name}`));
  return loadModels(ort as unknown as OrtLike, {
    vad: file("silero_vad.onnx"),
    filler: file("fillernet.onnx"),
    envelope: file("envelope.onnx"),
  });
}

describe("AcousticEngine matches the Python AcousticStream", () => {
  const settings = {
    confThresh: expected.settings.conf_thresh,
    minVoicedMs: expected.settings.min_voiced_ms,
    refractoryMs: expected.settings.refractory_ms,
  };
  for (const [id, want] of Object.entries(expected.clips)) {
    it(`emits the same events on the ${id} clip`, async () => {
      const engine = new AcousticEngine(await models(), settings);
      const pcm = clipPcm(id);
      const got = [];
      for (let i = 0; i < pcm.length; i += 1600) got.push(...(await engine.feed(pcm.subarray(i, i + 1600))));
      expect(got.map((e) => [e.kind, e.at_ms])).toEqual(want.map((e) => [e.kind, e.at_ms]));
      got.forEach((e, i) => expect(e.confidence).toBeCloseTo(want[i].confidence, 2));
    });
  }
});

describe("ProlongationTracker", () => {
  const flat = async () => Float32Array.from({ length: 64 }, (_, i) => Math.sin(i));
  const vowel = new Float32Array(800).fill(0.2);

  it("fires once a sound has held for 600 ms, then waits out its refractory", async () => {
    const t = new ProlongationTracker(flat);
    const fires: number[] = [];
    for (let ms = 0; ms < 2500; ms += 50) if (await t.observe(vowel, ms)) fires.push(ms);
    expect(fires).toEqual([600, 2100]);
  });

  it("never fires on silence", async () => {
    const t = new ProlongationTracker(flat);
    for (let ms = 0; ms < 2000; ms += 50) expect(await t.observe(new Float32Array(800), ms)).toBe(false);
  });
});
