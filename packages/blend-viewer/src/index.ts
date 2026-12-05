export { NoopBakeProvider } from "./bake-provider.js";
export type { BakeProvider, BakeRequest, BakeResult } from "./bake-provider.js";
export { BlendViewerElement, registerBlendViewer } from "./element.js";
export { parseGlb } from "./renderer/glb-loader.js";
export type { GlbPrimitive, ParsedGlbScene } from "./renderer/glb-loader.js";
export { WebGL2Renderer } from "./renderer/webgl2-renderer.js";
export type { CameraPreset } from "./renderer/webgl2-renderer.js";
export { BlendWasmEngine } from "./wasm-bridge.js";
export type { LoadedBlendSession } from "./wasm-bridge.js";
export type * from "./types.js";

import { registerBlendViewer } from "./element.js";
registerBlendViewer();
