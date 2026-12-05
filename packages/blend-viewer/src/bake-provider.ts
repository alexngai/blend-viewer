import type { SceneDiagnostics } from "./types.js";

export interface BakeRequest {
  source: ArrayBuffer | string;
  diagnostics: SceneDiagnostics;
  targetFidelity?: "geometry" | "full-pbr" | "animated";
  signal?: AbortSignal;
  onProgress?: (stage: string, progress01?: number) => void;
}

export interface BakeResult {
  format: "glb";
  data: ArrayBuffer;
  notes?: string[];
}

export interface BakeProvider {
  readonly name: string;
  /** Return true if this provider can meaningfully improve on client diagnostics. */
  shouldBake(diagnostics: SceneDiagnostics): boolean;
  /** Asynchronously produce a server-baked GLB for hot-swapping into the viewer. */
  bake(req: BakeRequest): Promise<BakeResult>;
}

/** Default MVP stub: explicitly no-op, keeps the viewer 100% client-side. */
export class NoopBakeProvider implements BakeProvider {
  readonly name = "noop-stub";

  shouldBake(_diagnostics: SceneDiagnostics): boolean {
    return false;
  }

  async bake(_req: BakeRequest): Promise<BakeResult> {
    throw new Error("BakeProvider is not configured (client-only mode).");
  }
}
