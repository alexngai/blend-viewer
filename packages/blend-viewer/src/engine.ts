/**
 * Side-effect-free headless entry point (`blend-viewer/engine`).
 *
 * Safe to import in Node.js, Deno, Bun, Web Workers, and SSR environments
 * without touching `customElements` or requiring a DOM.
 */
export { BlendWasmEngine, DEFAULT_WASM_URL } from "./wasm-bridge.js";
export type { LoadedBlendSession } from "./wasm-bridge.js";
export { evaluateFCurve, SceneAnimator } from "./renderer/animation.js";
export type { EvaluatedFrame } from "./renderer/animation.js";
export { evaluateDriverExpression } from "./renderer/driver-expr.js";
export { isGlb, loadGlb } from "./gltf-session.js";
export { parseGlb } from "./renderer/glb-loader.js";
export type { GlbPrimitive, ParsedGlbScene } from "./renderer/glb-loader.js";
export { decodeRadianceHdr } from "./renderer/hdr-decoder.js";
export type { DecodedHdrImage } from "./renderer/hdr-decoder.js";
export { NoopBakeProvider } from "./bake-provider.js";
export type { BakeProvider, BakeRequest, BakeResult } from "./bake-provider.js";
export { HttpBakeProvider } from "./bake-http.js";
export type { HttpBakeProviderOptions } from "./bake-http.js";
export type * from "./types.js";
