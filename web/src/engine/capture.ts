/** Microphone capture at the device's own rate, delivered as 16 kHz frames. */

export type MicProblem = "denied" | "missing" | "unavailable";

export interface Capture {
  stop(): void;
}

export interface CaptureOptions {
  deviceId?: string;
  onFrame(pcm: Float32Array, peak: number): void;
}

export async function listMicrophones(): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const all = await navigator.mediaDevices.enumerateDevices();
  return all.filter((d) => d.kind === "audioinput");
}

export async function startCapture(opts: CaptureOptions): Promise<Capture | MicProblem> {
  if (!navigator.mediaDevices?.getUserMedia) return "unavailable";
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        deviceId: opts.deviceId ? { exact: opts.deviceId } : undefined,
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: true,
      },
    });
  } catch (err) {
    const name = err instanceof DOMException ? err.name : "";
    if (name === "NotAllowedError" || name === "SecurityError") return "denied";
    if (name === "NotFoundError" || name === "OverconstrainedError") return "missing";
    return "unavailable";
  }
  // The device's own rate: some browsers refuse a 16 kHz context on a 48 kHz
  // microphone, so the worklet resamples instead.
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/worklet/to16k.js");
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "to16k");
  node.port.onmessage = (ev: MessageEvent<{ pcm: Float32Array; peak: number }>) =>
    opts.onFrame(ev.data.pcm, ev.data.peak);
  source.connect(node);
  return {
    stop() {
      node.port.onmessage = null;
      source.disconnect();
      node.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      void ctx.close();
    },
  };
}
