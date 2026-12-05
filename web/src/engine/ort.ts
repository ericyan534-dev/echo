import type { AcousticModels } from "./acoustic";
import { loadModels, type OrtLike } from "./models";

let pending: Promise<AcousticModels> | null = null;

/** Loads onnxruntime and the three models once, from this site only. */
export function acousticModels(): Promise<AcousticModels> {
  pending ??= (async () => {
    const ort = await import("onnxruntime-web/wasm");
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    return loadModels(ort as unknown as OrtLike, {
      vad: "/models/silero_vad.onnx",
      filler: "/models/fillernet.onnx",
      envelope: "/models/envelope.onnx",
    }, { executionProviders: ["wasm"] });
  })();
  pending.catch(() => {
    pending = null;
  });
  return pending;
}
