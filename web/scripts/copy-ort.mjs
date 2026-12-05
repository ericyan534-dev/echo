// Copies onnxruntime-web's WebAssembly runtime into public/ort so the app
// serves it from its own origin.
import { copyFileSync, mkdirSync } from "node:fs";
const src = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
const dst = new URL("../public/ort/", import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) copyFileSync(new URL(f, src), new URL(f, dst));
