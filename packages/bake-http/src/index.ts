export interface BakeDiagnosticsSummary {
  fidelity: "full" | "partial" | "base-only";
}

export interface BakeRequest {
  source: ArrayBuffer | string;
  diagnostics: BakeDiagnosticsSummary;
  signal?: AbortSignal;
  onProgress?: (stage: string, pct?: number) => void;
}

export interface BakeResult {
  format: "glb";
  data: ArrayBuffer;
}

export interface BakeProvider {
  readonly name: string;
  shouldBake(diagnostics: BakeDiagnosticsSummary): boolean;
  bake(request: BakeRequest): Promise<BakeResult>;
}

export interface HttpBakeProviderOptions {
  /** HTTP endpoint of the bake worker (e.g. `http://127.0.0.1:8787/bake`). */
  endpoint: string;
  /** Optional extra HTTP headers (e.g. Authorization). */
  headers?: Record<string, string>;
  /**
   * Controls when `shouldBake(diagnostics)` returns true:
   * - `"partial"` (default): bake whenever `fidelity !== "full"`
   * - `"base-only"`: bake only when `fidelity === "base-only"`
   * - `"always"`: always allow baking
   */
  policy?: "partial" | "base-only" | "always";
  /** Optional custom `fetch` implementation (defaults to global `fetch`). */
  fetchImpl?: typeof fetch;
}

async function sha256Hex(buf: ArrayBuffer): Promise<string | null> {
  if (typeof crypto === "undefined" || !crypto.subtle) return null;
  const digest = await crypto.subtle.digest("SHA-256", buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/**
 * Concrete HTTP `BakeProvider` that posts `.blend` payloads to a stateless headless-Blender
 * bake worker (cached by SHA-256 content hash) and returns a ready-to-hot-swap `.glb`.
 */
export class HttpBakeProvider implements BakeProvider {
  readonly name = "http-bake";
  private readonly endpoint: string;
  private readonly headers: Record<string, string>;
  private readonly policy: "partial" | "base-only" | "always";
  private readonly fetchImpl: typeof fetch;
  /** Last HTTP response `X-Bake-Cache` header (`"HIT"` | `"MISS"` | null). */
  lastCacheStatus: string | null = null;

  constructor(options: HttpBakeProviderOptions) {
    if (!options.endpoint) {
      throw new Error("HttpBakeProvider requires a non-empty endpoint URL");
    }
    this.endpoint = options.endpoint;
    this.headers = { ...(options.headers ?? {}) };
    this.policy = options.policy ?? "partial";
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);
  }

  shouldBake(diagnostics: BakeDiagnosticsSummary): boolean {
    if (this.policy === "always") return true;
    if (this.policy === "base-only") return diagnostics.fidelity === "base-only";
    return diagnostics.fidelity !== "full";
  }

  async bake(request: BakeRequest): Promise<BakeResult> {
    request.onProgress?.("Preparing .blend payload", 0.05);

    let payload: ArrayBuffer;
    if (typeof request.source === "string") {
      const srcResp = await this.fetchImpl(request.source, { signal: request.signal });
      if (!srcResp.ok) {
        throw new Error(`Failed to fetch source .blend (${srcResp.status})`);
      }
      payload = await srcResp.arrayBuffer();
    } else {
      payload = request.source;
    }

    const hash = await sha256Hex(payload);
    const headers: Record<string, string> = {
      "Content-Type": "application/octet-stream",
      Accept: "model/gltf-binary",
      ...this.headers,
    };
    if (hash) {
      headers["X-Blend-Sha256"] = hash;
    }

    request.onProgress?.("Baking in headless Blender", 0.35);
    const resp = await this.fetchImpl(this.endpoint, {
      method: "POST",
      headers,
      body: payload,
      signal: request.signal,
    });

    if (!resp.ok) {
      const msg = await resp.text().catch(() => resp.statusText);
      throw new Error(`Bake worker failed (${resp.status}): ${msg}`);
    }

    this.lastCacheStatus = resp.headers.get("X-Bake-Cache");
    request.onProgress?.("Downloading baked .glb", 0.85);
    const data = await resp.arrayBuffer();
    request.onProgress?.("Bake complete", 1.0);

    return { format: "glb", data };
  }
}
