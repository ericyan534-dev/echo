import type { AcousticModels } from "./acoustic";

/** The slice of onnxruntime's API this file uses (web and node share it). */
export interface OrtLike {
  Tensor: new (type: "float32" | "int64", data: Float32Array | BigInt64Array, dims: number[]) => unknown;
  InferenceSession: {
    create(source: string | Uint8Array, options?: object): Promise<SessionLike>;
  };
}
interface SessionLike {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
}

export interface ModelSources {
  vad: string | Uint8Array;
  filler: string | Uint8Array;
  envelope: string | Uint8Array;
}

/** Load the three ONNX models and wrap them as AcousticModels. */
export async function loadModels(ort: OrtLike, src: ModelSources, options?: object): Promise<AcousticModels> {
  const [vad, filler, envelope] = await Promise.all([
    ort.InferenceSession.create(src.vad, options),
    ort.InferenceSession.create(src.filler, options),
    ort.InferenceSession.create(src.envelope, options),
  ]);
  const sr = new ort.Tensor("int64", BigInt64Array.from([16000n]), []);
  return {
    async vad(input, state) {
      const out = await vad.run({
        input: new ort.Tensor("float32", input, [1, input.length]),
        state: new ort.Tensor("float32", state, [2, 1, 128]),
        sr,
      });
      return {
        prob: (out.output.data as Float32Array)[0],
        state: new Float32Array(out.stateN.data as Float32Array),
      };
    },
    async filler(window) {
      const out = await filler.run({ pcm: new ort.Tensor("float32", window, [1, window.length]) });
      return new Float32Array(out.out.data as Float32Array);
    },
    async envelope(frame) {
      const out = await envelope.run({ pcm: new ort.Tensor("float32", frame, [1, frame.length]) });
      return new Float32Array(out.out.data as Float32Array);
    },
  };
}
