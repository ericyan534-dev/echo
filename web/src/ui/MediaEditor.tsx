import { useEffect, useRef, useState } from "preact/hooks";
import { fitWithin, MAX_RECORDING_MS } from "../engine/media";
import { Back, Camera, Mic, Play, Stop, Trash } from "./icons";
import { photoFor, removeMedia, setMedia, useMedia, voiceFor } from "./media";
import { speak } from "./speak";

/** Shrink a photo to 512 px on its longer side, as a JPEG. */
async function shrink(file: File): Promise<Blob> {
  const bmp = await createImageBitmap(file);
  const { w, h } = fitWithin(bmp.width, bmp.height);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d")!.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("no image"))), "image/jpeg", 0.82),
  );
}

/** Add or remove a photo and a recorded voice for one word or phrase. */
export function MediaEditor({ item, rate, onClose }: { item: string; rate: number; onClose(): void }) {
  useMedia();
  const [note, setNote] = useState("");
  const [recording, setRecording] = useState(0);
  const fileRef = useRef<HTMLInputElement>(null);
  const rec = useRef<{ r: MediaRecorder; stream: MediaStream; timer: number; tick: number } | null>(null);
  const photo = photoFor(item);
  const voice = voiceFor(item);
  const panel = useRef<HTMLElement>(null);

  useEffect(() => {
    panel.current?.scrollIntoView({ block: "nearest" });
    return () => stopRecording(false);
  }, [item]);

  async function addPhoto(file: File): Promise<void> {
    setNote("");
    try {
      await setMedia("photo", item, await shrink(file));
    } catch {
      setNote("This photo could not be kept. Try another, or free some space on this device.");
    }
  }

  async function startRecording(): Promise<void> {
    setNote("");
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setNote("The browser did not allow the microphone. Allow it for this site, then try again.");
      return;
    }
    const chunks: Blob[] = [];
    const r = new MediaRecorder(stream);
    r.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    r.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      if (!keep.current || !chunks.length) return;
      const blob = new Blob(chunks, { type: r.mimeType || chunks[0].type || "audio/webm" });
      void setMedia("voice", item, blob).catch(() =>
        setNote("This recording could not be kept. Free some space on this device, then try again."),
      );
    };
    const started = Date.now();
    rec.current = {
      r,
      stream,
      timer: window.setTimeout(() => stopRecording(true), MAX_RECORDING_MS),
      tick: window.setInterval(() => setRecording(Math.max(1, Math.ceil((Date.now() - started) / 1000))), 250),
    };
    keep.current = true;
    r.start();
    setRecording(1);
  }

  const keep = useRef(true);
  function stopRecording(save: boolean): void {
    const c = rec.current;
    if (!c) return;
    rec.current = null;
    keep.current = save;
    clearTimeout(c.timer);
    clearInterval(c.tick);
    if (c.r.state !== "inactive") c.r.stop();
    else c.stream.getTracks().forEach((t) => t.stop());
    setRecording(0);
  }

  return (
    <section class="media-editor" ref={panel} aria-labelledby="media-title">
      <div class="section-head">
        <h3 id="media-title">Photo and voice for “{item}”</h3>
        <button type="button" class="btn btn-quiet btn-small" onClick={onClose}>
          <Back size={20} /> <span>Close</span>
        </button>
      </div>
      <p class="fine">Photos and recordings stay on this device and in your backup file. They are never uploaded.</p>

      <div class="media-row">
        {photo ? <img class="media-photo" src={photo} alt={`Photo for ${item}`} /> : <span class="media-photo is-empty" aria-hidden="true"><Camera /></span>}
        <div class="actions">
          <button type="button" class="btn btn-quiet btn-small" onClick={() => fileRef.current?.click()}>
            <Camera size={20} /> <span>{photo ? "Change the photo" : "Add a photo"}</span>
          </button>
          {photo ? (
            <button type="button" class="btn btn-quiet btn-small" onClick={() => void removeMedia("photo", item)}>
              <Trash size={20} /> <span>Remove the photo</span>
            </button>
          ) : null}
          <input ref={fileRef} type="file" accept="image/*" class="sr-only" tabIndex={-1} aria-hidden="true"
            onChange={(e) => {
              const input = e.target as HTMLInputElement;
              const f = input.files?.[0];
              input.value = "";
              if (f) void addPhoto(f);
            }} />
        </div>
      </div>

      <div class="media-row">
        <span class={`media-voice${voice ? "" : " is-empty"}`} aria-hidden="true"><Mic /></span>
        <div class="actions">
          {recording ? (
            <button type="button" class="btn btn-primary btn-small" onClick={() => stopRecording(true)}>
              <Stop size={20} /> <span>Stop ({recording} s)</span>
            </button>
          ) : (
            <button type="button" class="btn btn-quiet btn-small" onClick={() => void startRecording()}>
              <Mic size={20} /> <span>{voice ? "Record again" : "Record a voice"}</span>
            </button>
          )}
          {voice && !recording ? (
            <>
              <button type="button" class="btn btn-quiet btn-small" onClick={() => speak(item, rate)}>
                <Play size={20} /> <span>Play it</span>
              </button>
              <button type="button" class="btn btn-quiet btn-small" onClick={() => void removeMedia("voice", item)}>
                <Trash size={20} /> <span>Remove the recording</span>
              </button>
            </>
          ) : null}
        </div>
      </div>
      {note ? <p class="notice" role="alert">{note}</p> : null}
    </section>
  );
}
