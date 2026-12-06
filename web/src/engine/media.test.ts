// @vitest-environment happy-dom
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  backupTooLarge,
  decodeMedia,
  encodeMedia,
  exportMedia,
  fitWithin,
  fromBase64,
  importMedia,
  MAX_BACKUP_BYTES,
  mediaKey,
  MemoryMediaStore,
  toBase64,
} from "./media";

describe("photos and recordings", () => {
  it("are keyed by kind and by the item's text, whatever its case", () => {
    expect(mediaKey("photo", " Priya ")).toBe("photo:priya");
    expect(mediaKey("voice", "Please give me a moment.")).toBe("voice:please give me a moment.");
  });
  it("shrink a photo to 512 px on its longer side and never enlarge it", () => {
    expect(fitWithin(4032, 3024)).toEqual({ w: 512, h: 384 });
    expect(fitWithin(1080, 1920)).toEqual({ w: 288, h: 512 });
    expect(fitWithin(300, 200)).toEqual({ w: 300, h: 200 });
  });
  it("round-trip through base64 for the backup file", () => {
    const bytes = new Uint8Array(70000).map((_, i) => i % 251);
    expect(fromBase64(toBase64(bytes))).toEqual(bytes);
  });
  it("travel in the backup file, and only well-formed photos and recordings are read back", async () => {
    const a = new MemoryMediaStore();
    await a.put("photo:priya", new Blob([new Uint8Array([1, 2, 3])], { type: "image/jpeg" }));
    await a.put("voice:priya", new Blob([new Uint8Array([4, 5])], { type: "audio/webm" }));
    const file = JSON.parse(JSON.stringify({ media: encodeMedia(await exportMedia(a)) }));
    file.media["photo:bad"] = { type: "text/html", data: "PGgxPg==" };
    file.media["script:x"] = { type: "image/png", data: "AA==" };
    file.media["voice:big"] = { type: "audio/webm", data: "A".repeat(3 * 1024 * 1024) };
    const entries = decodeMedia(file.media);
    expect(entries.map((e) => e.key).sort()).toEqual(["photo:priya", "voice:priya"]);
    const b = new MemoryMediaStore();
    expect(await importMedia(b, entries)).toBe(2);
    const photo = await b.get("photo:priya");
    expect(photo?.type).toBe("image/jpeg");
    expect([...new Uint8Array(await photo!.arrayBuffer())]).toEqual([1, 2, 3]);
    expect(decodeMedia(null)).toEqual([]);
  });
  it("cap the backup's size with a plain message", () => {
    expect(backupTooLarge(MAX_BACKUP_BYTES)).toBeNull();
    expect(backupTooLarge(MAX_BACKUP_BYTES + 1)).toMatch(/more than the 25\.0 MB a backup can hold\. Remove some photos or recordings/);
  });
  it("are never handed to anything that makes a request", () => {
    const src = join(__dirname, "..");
    const read = (p: string) => readFileSync(join(src, p), "utf8");
    for (const f of ["engine/media.ts", "ui/media.ts", "ui/MediaEditor.tsx"]) {
      expect(read(f)).not.toMatch(/fetch\(|XMLHttpRequest|sendBeacon|WebSocket|Connection|from "\.\.\/engine\/protocol"/);
    }
    // Nothing that talks to the server imports the media.
    const files = [...readdirSync(join(src, "engine")).map((f) => `engine/${f}`)];
    for (const f of files.filter((f) => /protocol|driver|transcriber|segmenter|capture/.test(f) && !f.endsWith(".test.ts"))) {
      expect(read(f)).not.toMatch(/from "\.\/media"|from "\.\.\/ui\/media"|voiceFor|photoFor/);
    }
  });
});
