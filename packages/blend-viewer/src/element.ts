import { NoopBakeProvider, type BakeProvider, type BakeResult } from "./bake-provider.js";
import { WebGL2Renderer, type CameraPreset } from "./renderer/webgl2-renderer.js";
import type {
  AssetResolver,
  CollectionNode,
  LoadOptions,
  ResolvedShadingMode,
  SceneDiagnostics,
  ShadingMode,
  ToneMappingMode,
  ViewerManifest,
} from "./types.js";
import { VIEWER_STYLES } from "./ui/styles.js";
import { BlendWasmEngine, DEFAULT_WASM_URL, type LoadedBlendSession } from "./wasm-bridge.js";

/** Custom DOM events dispatched by `<blend-viewer>`. */
export interface BlendViewerEventMap {
  "blend-load": CustomEvent<{ manifest: ViewerManifest }>;
  "blend-error": CustomEvent<Error>;
  "blend-baked": CustomEvent<BakeResult>;
}

/**
 * Embeddable `<blend-viewer>` Web Component.
 *
 * Attributes:
 * - `src`: URL to a `.blend` file (uncompressed, gzip, or seekable zstd)
 * - `wasm-src`: optional override URL for `blend_wasm.wasm`
 * - `shading`: `"auto"` (default) | `"wireframe"` | `"clay"` | `"material"`
 * - `outliner`: `"collapsed"` (default) | `"open"`
 * - `diagnostics`: `"badge"` (default) | `"open"` | `"hidden"`
 * - `camera`: `"active"` | `"orbit"` | `"front"` | `"right"` | `"top"` | `"iso"`
 * - `tone-mapping`: `"agx"` (default) | `"aces"` | `"filmic"` | `"standard"`
 * - `bloom`: `"true"` (default) | `"false"`
 * - `controls`: `"visible"` (default) | `"hidden"`
 * - `auto-bake`: if present, automatically invokes `bakeProvider.bake(...)` when `shouldBake` is true
 */
const BaseElement: typeof HTMLElement =
  typeof HTMLElement !== "undefined"
    ? HTMLElement
    : (class {} as unknown as typeof HTMLElement);

export class BlendViewerElement extends BaseElement {
  static observedAttributes = [
    "src",
    "wasm-src",
    "shading",
    "outliner",
    "diagnostics",
    "camera",
    "tone-mapping",
    "bloom",
    "controls",
    "auto-bake",
  ];

  private readonly shadow: ShadowRoot;
  private rootEl!: HTMLDivElement;
  private canvas!: HTMLCanvasElement;
  private posterCanvas!: HTMLCanvasElement;
  private renderer: WebGL2Renderer | null = null;
  private resizeObserver: ResizeObserver | null = null;

  private enginePromise: Promise<BlendWasmEngine> | null = null;
  private currentSession: LoadedBlendSession | null = null;
  private currentSource: ArrayBuffer | string | null = null;
  private _bakeProvider: BakeProvider = new NoopBakeProvider();
  private _assetResolver: AssetResolver | null = null;
  private isBaked = false;

  // HUD elements
  private outlinerEl!: HTMLDivElement;
  private outlinerTreeEl!: HTMLDivElement;
  private outlinerToggleBtn!: HTMLButtonElement;
  private cameraSelectEl!: HTMLSelectElement;
  private toneSelectEl!: HTMLSelectElement;
  private bloomToggleBtn!: HTMLButtonElement;
  private diagWrapEl!: HTMLDivElement;
  private diagBtnEl!: HTMLButtonElement;
  private diagDrawerEl!: HTMLDivElement;
  private statsPillEl!: HTMLSpanElement;
  private statusEl!: HTMLDivElement;
  private emptyHintEl!: HTMLDivElement;
  private dropOverlayEl!: HTMLDivElement;
  private timelineEl!: HTMLDivElement;
  private timelinePlayBtn!: HTMLButtonElement;
  private timelineSliderEl!: HTMLInputElement;
  private timelineLabelEl!: HTMLSpanElement;
  private shadingButtons = new Map<ShadingMode, HTMLButtonElement>();

  private shadingAttr: ShadingMode = "auto";
  private objectVisibility = new Map<number, boolean>();

  constructor() {
    super();
    this.shadow = this.attachShadow({ mode: "open" });
    this.buildDom();
  }

  /** URL of the `.blend` file to load (reflects `src` attribute). */
  get src(): string | null {
    return this.getAttribute("src");
  }
  set src(val: string | null) {
    if (val === null) this.removeAttribute("src");
    else this.setAttribute("src", val);
  }

  /** Optional override URL for `blend_wasm.wasm` (reflects `wasm-src` attribute). */
  get wasmSrc(): string | null {
    return this.getAttribute("wasm-src");
  }
  set wasmSrc(val: string | null) {
    if (val === null) this.removeAttribute("wasm-src");
    else this.setAttribute("wasm-src", val);
  }

  /** Shading mode (`"auto"` | `"wireframe"` | `"clay"` | `"material"`). */
  get shading(): ShadingMode {
    return this.shadingAttr;
  }
  set shading(val: ShadingMode) {
    this.setAttribute("shading", val);
  }

  /** Tone mapping curve (`"agx"` | `"aces"` | `"filmic"` | `"standard"`). */
  get toneMapping(): ToneMappingMode {
    return (
      this.renderer?.getPostSettings().toneMapping ??
      ((this.getAttribute("tone-mapping") as ToneMappingMode) || "agx")
    );
  }
  set toneMapping(val: ToneMappingMode) {
    this.setAttribute("tone-mapping", val);
  }

  /** Whether quarter-res HDR Bloom is enabled (reflects `bloom` attribute). */
  get bloom(): boolean {
    return this.renderer?.getPostSettings().bloomEnabled ?? this.getAttribute("bloom") !== "false";
  }
  set bloom(val: boolean) {
    this.setAttribute("bloom", val ? "true" : "false");
  }

  /** HUD visibility (`"visible"` | `"hidden"`). */
  get controls(): "visible" | "hidden" {
    return this.getAttribute("controls") === "hidden" ? "hidden" : "visible";
  }
  set controls(val: "visible" | "hidden") {
    this.setAttribute("controls", val);
  }

  /** Optional `BakeProvider` for server-side headless-Blender `.glb` fallback. */
  get bakeProvider(): BakeProvider {
    return this._bakeProvider;
  }

  set bakeProvider(provider: BakeProvider) {
    this._bakeProvider = provider ?? new NoopBakeProvider();
    this.renderDiagnostics();
    if (this.hasAttribute("auto-bake") && this.currentSession && !this.isBaked) {
      void this.maybeAutoBake();
    }
  }

  /** Optional hook to resolve unpacked external texture/asset paths (e.g. `//textures/albedo.png`). */
  get assetResolver(): AssetResolver | null {
    return this._assetResolver;
  }

  set assetResolver(resolver: AssetResolver | null) {
    this._assetResolver = resolver;
    this.renderer?.setAssetResolver(resolver);
  }

  /** Parsed manifest of the currently loaded `.blend` file, or `null`. */
  get manifest(): ViewerManifest | null {
    return this.currentSession?.manifest ?? null;
  }

  /** Diagnostics report for the currently loaded `.blend` file, or `null`. */
  get diagnostics(): SceneDiagnostics | null {
    return this.currentSession?.manifest.diagnostics ?? null;
  }

  /** Whether timeline animation playback is currently running. */
  get isPlaying(): boolean {
    return this.renderer?.getAnimationInfo().playing ?? false;
  }

  /** Current Blender timeline frame number. */
  get currentFrame(): number {
    return this.renderer?.getAnimationInfo().currentFrame ?? 1;
  }

  /** `[frameStart, frameEnd]` of the loaded scene animation, or `null` if static. */
  get frameRange(): [number, number] | null {
    const info = this.renderer?.getAnimationInfo();
    return info?.hasAnimation ? [info.frameStart, info.frameEnd] : null;
  }

  connectedCallback(): void {
    if (!this.renderer) {
      this.renderer = new WebGL2Renderer(this.canvas);
      this.renderer.onFrameChange = (frame) => {
        this.syncTimelineFrame(frame);
      };
    }
    this.resizeObserver = new ResizeObserver(() => this.renderer?.resize());
    this.resizeObserver.observe(this);
    this.syncAttributes();

    const src = this.getAttribute("src");
    if (src) {
      void this.loadUrl(src);
    }
  }

  disconnectedCallback(): void {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;
    this.currentSession?.dispose();
    this.currentSession = null;
    this.renderer?.dispose();
    this.renderer = null;
  }

  attributeChangedCallback(name: string, oldVal: string | null, newVal: string | null): void {
    if (oldVal === newVal) return;
    if (name === "wasm-src") {
      this.enginePromise = null;
    }
    if (!this.isConnected) return;
    if (name === "src" && newVal) {
      void this.loadUrl(newVal);
    } else {
      this.syncAttributes();
    }
  }

  /** Loads a `.blend` file from a URL. */
  async loadUrl(url: string, options?: LoadOptions): Promise<ViewerManifest> {
    this.setStatus("Fetching .blend…");
    const resp = await fetch(url);
    if (!resp.ok) {
      const err = new Error(`Failed to fetch ${url} (${resp.status})`);
      this.setStatus(err.message);
      this.dispatchEvent(new CustomEvent("blend-error", { detail: err }));
      throw err;
    }
    const buf = await resp.arrayBuffer();
    this.currentSource = url;
    return this.loadBuffer(buf, options);
  }

  /** Loads a `.blend` file directly from an `ArrayBuffer` or `Uint8Array`. */
  async loadBuffer(
    data: ArrayBuffer | Uint8Array,
    options?: LoadOptions
  ): Promise<ViewerManifest> {
    try {
      this.setStatus("Initializing WASM…");
      const engine = await this.getEngine();
      const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
      if (this.currentSource === null || this.currentSource instanceof ArrayBuffer) {
        this.currentSource = bytes.buffer.slice(
          bytes.byteOffset,
          bytes.byteOffset + bytes.byteLength
        ) as ArrayBuffer;
      }

      this.setStatus("Parsing .blend…");
      const session = engine.load(bytes, options);

      // Immediately surface embedded TEST thumbnail poster if present
      this.showThumbnailPoster(session);

      this.currentSession?.dispose();
      this.currentSession = session;
      this.isBaked = false;
      this.emptyHintEl.style.display = "none";

      if (options?.assetResolver) {
        this._assetResolver = options.assetResolver;
        this.renderer?.setAssetResolver(options.assetResolver);
      } else if (this._assetResolver) {
        this.renderer?.setAssetResolver(this._assetResolver);
      }
      const resolvedShading = this.resolveShading(session.manifest);
      this.renderer?.loadSession(session, resolvedShading);
      this.applyCameraAttribute(session.manifest);

      // Hide poster once WebGL2 geometry is uploaded
      requestAnimationFrame(() => this.posterCanvas.classList.remove("visible"));

      this.populateOutliner(session.manifest);
      this.populateCameras(session.manifest);
      this.syncPostUi();
      this.updateTimelineUi();
      this.renderDiagnostics();
      this.updateStatsPill(session.manifest);
      this.setStatus(
        `${session.manifest.diagnostics.stats.parseMs.toFixed(1)} ms · ${resolvedShading}`
      );

      this.dispatchEvent(
        new CustomEvent("blend-load", { detail: { manifest: session.manifest } })
      );

      if (this.hasAttribute("auto-bake")) {
        void this.maybeAutoBake();
      }
      return session.manifest;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setStatus(`Error: ${msg}`);
      this.dispatchEvent(new CustomEvent("blend-error", { detail: err }));
      throw err;
    }
  }

  /** Invokes the configured `BakeProvider` and hot-swaps the returned `.glb` while preserving camera. */
  async triggerBake(): Promise<void> {
    if (!this.currentSession || !this.currentSource) return;
    const diag = this.currentSession.manifest.diagnostics;
    if (!this._bakeProvider.shouldBake(diag)) return;

    this.setStatus(`Baking via ${this._bakeProvider.name}…`);
    const result = await this._bakeProvider.bake({
      source: this.currentSource,
      diagnostics: diag,
      onProgress: (stage, pct) => {
        const suffix = pct !== undefined ? ` (${Math.round(pct * 100)}%)` : "";
        this.setStatus(`${stage}${suffix}`);
      },
    });
    if (result.format !== "glb") {
      throw new Error(`Unsupported BakeResult format: ${result.format}`);
    }
    const swapped = this.renderer?.hotSwapGlb(result.data);
    this.isBaked = true;
    if (swapped) {
      this.statsPillEl.textContent = `${swapped.triangles.toLocaleString()} tris · baked GLB`;
    }
    this.setStatus(`Hot-swapped baked GLB (${this._bakeProvider.name})`);
    this.renderDiagnostics();
    this.dispatchEvent(new CustomEvent("blend-baked", { detail: result }));
  }

  private async maybeAutoBake(): Promise<void> {
    if (!this.currentSession) return;
    if (
      this.currentSession.manifest.diagnostics.fidelity !== "full" &&
      this._bakeProvider.shouldBake(this.currentSession.manifest.diagnostics)
    ) {
      try {
        await this.triggerBake();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.setStatus(`Bake skipped: ${msg}`);
      }
    }
  }

  /** Loads a `.blend` file from a browser `File` or `Blob` (e.g. from `<input type="file">`). */
  async loadFile(file: File | Blob, options?: LoadOptions): Promise<ViewerManifest> {
    const buf = await file.arrayBuffer();
    this.currentSource = buf;
    return this.loadBuffer(buf, options);
  }

  private getEngine(): Promise<BlendWasmEngine> {
    if (!this.enginePromise) {
      const url = this.getAttribute("wasm-src") || DEFAULT_WASM_URL;
      this.enginePromise = BlendWasmEngine.instantiate(url);
    }
    return this.enginePromise;
  }

  /** Starts animation playback if the loaded `.blend` file has Actions/FCurves. */
  play(): void {
    this.renderer?.play();
    this.updateTimelineUi();
  }

  /** Pauses animation playback. */
  pause(): void {
    this.renderer?.pause();
    this.updateTimelineUi();
  }

  /** Seeks the scene animation to a specific Blender frame number. */
  setFrame(frame: number): void {
    this.renderer?.setFrame(frame);
  }

  /** Sets the viewport shading mode (`"auto"`, `"wireframe"`, `"clay"`, or `"material"`). */
  setShading(mode: ShadingMode): void {
    this.setAttribute("shading", mode);
  }

  /**
   * Switches the active camera to a preset (`"front"`, `"right"`, `"top"`, `"iso"`),
   * `"orbit"` (auto-framed), `"active"` (Blender's active scene camera), or a
   * zero-based index into `manifest.cameras`.
   */
  setCamera(target: CameraPreset | "active" | "orbit" | number): void {
    if (typeof target === "number") {
      this.renderer?.setSceneCamera(target);
      if (this.cameraSelectEl) this.cameraSelectEl.value = `scene:${target}`;
      return;
    }
    if (target === "active") {
      const idx = this.currentSession?.manifest.activeCamera;
      if (idx !== null && idx !== undefined) {
        this.renderer?.setSceneCamera(idx);
        if (this.cameraSelectEl) this.cameraSelectEl.value = `scene:${idx}`;
      }
      return;
    }
    if (target === "orbit") {
      this.renderer?.frameBounds(true);
      if (this.cameraSelectEl) this.cameraSelectEl.value = "preset:iso";
      return;
    }
    this.renderer?.setCameraPreset(target);
    if (this.cameraSelectEl) this.cameraSelectEl.value = `preset:${target}`;
  }

  /** Frames the orbit camera to fit the entire scene bounding box. */
  frameBounds(): void {
    this.renderer?.frameBounds(false);
  }

  /** Shows or hides a scene object by its index in `manifest.objects`. */
  setObjectVisibility(objectIndex: number, visible: boolean): void {
    this.objectVisibility.set(objectIndex, visible);
    this.renderer?.setObjectVisibility(objectIndex, visible);
  }

  /** Sets the HDR post-processing tone mapping curve (`agx`, `aces`, `filmic`, or `standard`). */
  setToneMapping(mode: ToneMappingMode): void {
    this.renderer?.setToneMapping(mode);
    this.syncPostUi();
  }

  /** Enables or disables the quarter-resolution HDR Bloom post-processing pass. */
  setBloomEnabled(enabled: boolean): void {
    this.renderer?.setBloomEnabled(enabled);
    this.syncPostUi();
  }

  /**
   * Captures the current WebGL2 viewport as an encoded image `Blob` (default `"image/png"`).
   */
  async screenshot(type = "image/png", quality?: number): Promise<Blob | null> {
    if (!this.canvas) return null;
    this.renderer?.renderNow();
    return new Promise<Blob | null>((resolve) => {
      this.canvas.toBlob((blob) => resolve(blob), type, quality);
    });
  }

  private resolveShading(manifest: ViewerManifest): ResolvedShadingMode {
    if (this.shadingAttr !== "auto") return this.shadingAttr;
    const hasMaterials = manifest.materials.length > 0;
    const hasShaderGraph = manifest.materials.some((m) => !!m.shaderGraph);
    const allTexturesMissing =
      !hasShaderGraph &&
      manifest.diagnostics.missingExternalFiles.length > 0 &&
      manifest.packedImages.length === 0 &&
      manifest.materials.every((m) => m.baseColorTexture === null);
    return hasMaterials && !allTexturesMissing ? "material" : "clay";
  }

  private applyCameraAttribute(manifest: ViewerManifest): void {
    const camAttr = (this.getAttribute("camera") || "orbit").toLowerCase();
    if (camAttr === "active" && manifest.activeCamera !== null) {
      this.renderer?.setSceneCamera(manifest.activeCamera);
    } else if (camAttr === "front" || camAttr === "right" || camAttr === "top" || camAttr === "iso") {
      this.renderer?.setCameraPreset(camAttr);
    } else {
      this.renderer?.frameBounds(true);
    }
  }

  private syncAttributes(): void {
    const shading = (this.getAttribute("shading") || "auto").toLowerCase() as ShadingMode;
    this.shadingAttr =
      shading === "wireframe" || shading === "clay" || shading === "material" ? shading : "auto";
    this.updateShadingButtons();
    if (this.currentSession) {
      this.renderer?.setShading(this.resolveShading(this.currentSession.manifest));
    }

    const outliner = (this.getAttribute("outliner") || "collapsed").toLowerCase();
    this.outlinerEl.classList.toggle("collapsed", outliner !== "open");
    this.outlinerToggleBtn.classList.toggle("active", outliner === "open");

    const diagAttr = (this.getAttribute("diagnostics") || "badge").toLowerCase();
    this.diagWrapEl.style.display = diagAttr === "hidden" ? "none" : "flex";
    this.diagDrawerEl.classList.toggle("open", diagAttr === "open");

    const controlsAttr = (this.getAttribute("controls") || "visible").toLowerCase();
    this.rootEl.classList.toggle("bv-no-controls", controlsAttr === "hidden");

    const toneAttr = this.getAttribute("tone-mapping")?.toLowerCase();
    if (toneAttr === "agx" || toneAttr === "aces" || toneAttr === "filmic" || toneAttr === "standard") {
      this.renderer?.setToneMapping(toneAttr);
      this.syncPostUi();
    }

    const bloomAttr = this.getAttribute("bloom")?.toLowerCase();
    if (bloomAttr !== undefined) {
      const enabled = bloomAttr !== "false" && bloomAttr !== "off" && bloomAttr !== "0";
      this.renderer?.setBloomEnabled(enabled);
      this.syncPostUi();
    }
  }

  private showThumbnailPoster(session: LoadedBlendSession): void {
    const thumb = session.getThumbnailRgba();
    if (!thumb) return;
    this.posterCanvas.width = thumb.width;
    this.posterCanvas.height = thumb.height;
    const ctx = this.posterCanvas.getContext("2d");
    if (!ctx) return;
    const imgData = new ImageData(
      new Uint8ClampedArray(thumb.rgba),
      thumb.width,
      thumb.height
    );
    ctx.putImageData(imgData, 0, 0);
    this.posterCanvas.classList.add("visible");
  }

  private buildDom(): void {
    const style = document.createElement("style");
    style.textContent = VIEWER_STYLES;

    const root = document.createElement("div");
    root.className = "bv-root";
    this.rootEl = root;
    root.innerHTML = `
      <canvas class="bv-canvas"></canvas>
      <canvas class="bv-poster"></canvas>
      <div class="bv-empty-hint">
        <strong>Drop a .blend file here</strong>
        <span>Raw, Gzip, or Zstd · Blender 2.8 – 5.x · 100% client-side WASM</span>
      </div>
      <div class="bv-drop-overlay">Drop .blend file to inspect</div>

      <div class="bv-topbar">
        <div class="bv-group">
          <button class="bv-btn" data-role="outliner-toggle" title="Toggle Outliner">Outliner</button>
          <span class="bv-pill" data-role="stats">No file loaded</span>
        </div>
        <div class="bv-group">
          <div class="bv-segmented" data-role="shading-bar"></div>
          <select class="bv-select" data-role="tone-select" title="Tone mapping curve">
            <option value="agx">AgX</option>
            <option value="aces">ACES</option>
            <option value="filmic">Filmic</option>
            <option value="standard">Std</option>
          </select>
          <button class="bv-btn active" data-role="bloom-toggle" title="Toggle HDR Bloom">Bloom</button>
          <select class="bv-select" data-role="camera-select" title="Camera view">
            <option value="preset:iso">Orbit (Iso)</option>
            <option value="preset:front">Front</option>
            <option value="preset:right">Right</option>
            <option value="preset:top">Top</option>
          </select>
          <button class="bv-btn" data-role="frame-btn" title="Frame scene (F)">Frame</button>
        </div>
      </div>

      <div class="bv-outliner collapsed">
        <div class="bv-panel-header">
          <span>Outliner</span>
          <span data-role="scene-name">Scene</span>
        </div>
        <div class="bv-tree"></div>
      </div>

      <div class="bv-diag-wrap">
        <div class="bv-diag-drawer"></div>
        <button class="bv-btn bv-pill" data-role="diag-btn" style="display:none"></button>
      </div>

      <div class="bv-timeline" data-role="timeline">
        <button class="bv-btn bv-timeline-play" data-role="timeline-play" title="Play / Pause (Space)">▶</button>
        <input class="bv-timeline-slider" data-role="timeline-slider" type="range" min="1" max="60" step="0.1" value="1" />
        <span class="bv-timeline-label" data-role="timeline-label">1 / 60</span>
      </div>

      <div class="bv-status">Ready</div>
    `;

    this.shadow.append(style, root);

    this.canvas = root.querySelector(".bv-canvas")!;
    this.posterCanvas = root.querySelector(".bv-poster")!;
    this.outlinerEl = root.querySelector(".bv-outliner")!;
    this.outlinerTreeEl = root.querySelector(".bv-tree")!;
    this.outlinerToggleBtn = root.querySelector('[data-role="outliner-toggle"]')!;
    this.cameraSelectEl = root.querySelector('[data-role="camera-select"]')!;
    this.toneSelectEl = root.querySelector('[data-role="tone-select"]')!;
    this.bloomToggleBtn = root.querySelector('[data-role="bloom-toggle"]')!;
    this.diagWrapEl = root.querySelector(".bv-diag-wrap")!;
    this.diagBtnEl = root.querySelector('[data-role="diag-btn"]')!;
    this.diagDrawerEl = root.querySelector(".bv-diag-drawer")!;
    this.statsPillEl = root.querySelector('[data-role="stats"]')!;
    this.statusEl = root.querySelector(".bv-status")!;
    this.emptyHintEl = root.querySelector(".bv-empty-hint")!;
    this.dropOverlayEl = root.querySelector(".bv-drop-overlay")!;
    this.timelineEl = root.querySelector('[data-role="timeline"]')!;
    this.timelinePlayBtn = root.querySelector('[data-role="timeline-play"]')!;
    this.timelineSliderEl = root.querySelector('[data-role="timeline-slider"]')!;
    this.timelineLabelEl = root.querySelector('[data-role="timeline-label"]')!;

    this.toneSelectEl.addEventListener("change", () => {
      this.renderer?.setToneMapping(this.toneSelectEl.value as ToneMappingMode);
    });
    this.bloomToggleBtn.addEventListener("click", () => {
      const cur = this.renderer?.getPostSettings().bloomEnabled ?? true;
      this.renderer?.setBloomEnabled(!cur);
      this.syncPostUi();
    });

    this.timelinePlayBtn.addEventListener("click", () => {
      this.renderer?.togglePlay();
      this.updateTimelineUi();
    });
    this.timelineSliderEl.addEventListener("input", () => {
      const f = Number(this.timelineSliderEl.value);
      this.renderer?.pause();
      this.renderer?.setFrame(f);
      this.updateTimelineUi();
    });

    // Build shading toolbar buttons
    const shadingBar = root.querySelector('[data-role="shading-bar"]')!;
    const modes: Array<[ShadingMode, string]> = [
      ["auto", "Auto"],
      ["wireframe", "Wire"],
      ["clay", "Clay"],
      ["material", "PBR"],
    ];
    for (const [mode, label] of modes) {
      const btn = document.createElement("button");
      btn.className = "bv-btn";
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.shadingAttr = mode;
        this.updateShadingButtons();
        if (this.currentSession) {
          const resolved = this.resolveShading(this.currentSession.manifest);
          this.renderer?.setShading(resolved);
          this.setStatus(
            `${this.currentSession.manifest.diagnostics.stats.parseMs.toFixed(1)} ms · ${resolved}`
          );
        }
      });
      this.shadingButtons.set(mode, btn);
      shadingBar.appendChild(btn);
    }
    this.updateShadingButtons();

    this.outlinerToggleBtn.addEventListener("click", () => {
      const isCollapsed = this.outlinerEl.classList.toggle("collapsed");
      this.outlinerToggleBtn.classList.toggle("active", !isCollapsed);
    });

    root.querySelector('[data-role="frame-btn"]')!.addEventListener("click", () => {
      this.renderer?.frameBounds(false);
    });

    this.cameraSelectEl.addEventListener("change", () => {
      const val = this.cameraSelectEl.value;
      if (val.startsWith("scene:")) {
        this.renderer?.setSceneCamera(Number(val.slice(6)));
      } else if (val.startsWith("preset:")) {
        this.renderer?.setCameraPreset(val.slice(7) as CameraPreset);
      }
    });

    this.diagBtnEl.addEventListener("click", () => {
      this.diagDrawerEl.classList.toggle("open");
    });

    // Keyboard shortcuts: F to frame scene, Space to toggle animation playback
    this.tabIndex = 0;
    this.addEventListener("keydown", (e) => {
      if (e.key === "f" || e.key === "F") {
        this.renderer?.frameBounds(false);
      } else if (e.key === " " && this.renderer?.getAnimationInfo().hasAnimation) {
        e.preventDefault();
        this.renderer.togglePlay();
        this.updateTimelineUi();
      }
    });

    // Drag-and-drop .blend file support
    root.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.dropOverlayEl.classList.add("active");
    });
    root.addEventListener("dragleave", (e) => {
      if (e.target === root || e.target === this.canvas) {
        this.dropOverlayEl.classList.remove("active");
      }
    });
    root.addEventListener("drop", (e) => {
      e.preventDefault();
      this.dropOverlayEl.classList.remove("active");
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      this.currentSource = null;
      void file.arrayBuffer().then((buf) => this.loadBuffer(buf));
    });
  }

  private updateShadingButtons(): void {
    for (const [mode, btn] of this.shadingButtons) {
      btn.classList.toggle("active", mode === this.shadingAttr);
    }
  }

  private syncPostUi(): void {
    const post = this.renderer?.getPostSettings();
    if (!post) return;
    this.toneSelectEl.value = post.toneMapping;
    this.bloomToggleBtn.classList.toggle("active", post.bloomEnabled);
  }

  private updateTimelineUi(): void {
    const info = this.renderer?.getAnimationInfo();
    if (!info || !info.hasAnimation) {
      this.timelineEl.classList.remove("visible");
      return;
    }
    this.timelineEl.classList.add("visible");
    this.timelinePlayBtn.textContent = info.playing ? "❚❚" : "▶";
    this.timelineSliderEl.min = String(info.frameStart);
    this.timelineSliderEl.max = String(info.frameEnd);
    this.syncTimelineFrame(info.currentFrame);
  }

  private syncTimelineFrame(frame: number): void {
    const info = this.renderer?.getAnimationInfo();
    if (!info || !info.hasAnimation) return;
    this.timelineSliderEl.value = frame.toFixed(1);
    this.timelineLabelEl.textContent = `F ${Math.round(frame)} / ${info.frameEnd} (${Math.round(info.fps)} fps)`;
  }

  private updateStatsPill(manifest: ViewerManifest): void {
    const s = manifest.diagnostics.stats;
    this.statsPillEl.textContent = `${manifest.sceneName} · ${s.triangles.toLocaleString()} tris · ${s.objects} objs`;
  }

  private populateCameras(manifest: ViewerManifest): void {
    this.cameraSelectEl.innerHTML = "";
    const addOpt = (value: string, label: string) => {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      this.cameraSelectEl.appendChild(opt);
    };
    addOpt("preset:iso", "Orbit (Iso)");
    addOpt("preset:front", "Front");
    addOpt("preset:right", "Right");
    addOpt("preset:top", "Top");
    manifest.cameras.forEach((cam, idx) => {
      const tag = idx === manifest.activeCamera ? " ★" : "";
      addOpt(`scene:${idx}`, `Cam: ${cam.objectName}${tag}`);
    });
    if (this.getAttribute("camera") === "active" && manifest.activeCamera !== null) {
      this.cameraSelectEl.value = `scene:${manifest.activeCamera}`;
    }
  }

  private populateOutliner(manifest: ViewerManifest): void {
    const nameEl = this.shadow.querySelector('[data-role="scene-name"]');
    if (nameEl) nameEl.textContent = manifest.sceneName;

    this.outlinerTreeEl.innerHTML = "";
    this.objectVisibility.clear();
    for (const obj of manifest.objects) {
      this.objectVisibility.set(obj.index, obj.visible);
    }

    const renderCollection = (col: CollectionNode, depth: number) => {
      const colRow = document.createElement("div");
      colRow.className = `bv-tree-row${col.visible ? "" : " hidden-item"}`;
      colRow.style.paddingLeft = `${6 + depth * 12}px`;

      let colVis = col.visible;
      const eye = document.createElement("button");
      eye.className = "bv-eye";
      eye.textContent = colVis ? "👁" : "◌";
      eye.title = "Toggle collection visibility";
      eye.addEventListener("click", (e) => {
        e.stopPropagation();
        colVis = !colVis;
        eye.textContent = colVis ? "👁" : "◌";
        colRow.classList.toggle("hidden-item", !colVis);
        const toggleSub = (c: CollectionNode) => {
          for (const oi of c.objectIndices) {
            this.objectVisibility.set(oi, colVis);
            this.renderer?.setObjectVisibility(oi, colVis);
          }
          c.children.forEach(toggleSub);
        };
        toggleSub(col);
        this.refreshOutlinerObjectRows();
      });

      const badge = document.createElement("span");
      badge.className = "bv-tree-badge";
      badge.textContent = "COL";

      const label = document.createElement("span");
      label.className = "bv-tree-name";
      label.textContent = col.name;

      colRow.append(eye, badge, label);
      this.outlinerTreeEl.appendChild(colRow);

      for (const objIdx of col.objectIndices) {
        const obj = manifest.objects[objIdx];
        if (!obj) continue;
        const row = document.createElement("div");
        row.className = `bv-tree-row${obj.visible ? "" : " hidden-item"}`;
        row.dataset.objIdx = String(obj.index);
        row.style.paddingLeft = `${18 + depth * 12}px`;

        const objEye = document.createElement("button");
        objEye.className = "bv-eye";
        objEye.textContent = obj.visible ? "👁" : "◌";
        objEye.title = "Toggle object visibility";
        objEye.addEventListener("click", (e) => {
          e.stopPropagation();
          const next = !(this.objectVisibility.get(obj.index) ?? true);
          this.objectVisibility.set(obj.index, next);
          this.renderer?.setObjectVisibility(obj.index, next);
          objEye.textContent = next ? "👁" : "◌";
          row.classList.toggle("hidden-item", !next);
        });

        const objBadge = document.createElement("span");
        objBadge.className = `bv-tree-badge ${obj.kind.toLowerCase()}`;
        const shortTag: Record<string, string> = {
          MESH: "MESH",
          CURVE: "CRV",
          FONT: "TXT",
          CAMERA: "CAM",
          LIGHT: "LGT",
          EMPTY: obj.instanceCollection ? "INST" : "EMP",
        };
        objBadge.textContent = shortTag[obj.blenderTypeName] ?? obj.blenderTypeName.slice(0, 4);

        const objName = document.createElement("span");
        objName.className = "bv-tree-name";
        objName.textContent = obj.instanceCollection
          ? `${obj.name} → ${obj.instanceCollection}`
          : obj.name;

        row.addEventListener("click", () => {
          if (obj.drawCallIndices.length > 0) {
            this.renderer?.focusObject(obj.index);
          }
        });

        row.append(objEye, objBadge, objName);
        this.outlinerTreeEl.appendChild(row);
      }

      for (const child of col.children) {
        renderCollection(child, depth + 1);
      }
    };

    renderCollection(manifest.rootCollection, 0);
  }

  private refreshOutlinerObjectRows(): void {
    const rows = this.outlinerTreeEl.querySelectorAll<HTMLElement>("[data-obj-idx]");
    rows.forEach((row) => {
      const idx = Number(row.dataset.objIdx);
      const vis = this.objectVisibility.get(idx) ?? true;
      row.classList.toggle("hidden-item", !vis);
      const eye = row.querySelector<HTMLButtonElement>(".bv-eye");
      if (eye) eye.textContent = vis ? "👁" : "◌";
    });
  }

  private renderDiagnostics(): void {
    if (!this.currentSession) {
      this.diagBtnEl.style.display = "none";
      this.diagDrawerEl.classList.remove("open");
      return;
    }
    const d = this.currentSession.manifest.diagnostics;
    const fidelityLabel = this.isBaked
      ? "Baked GLB"
      : d.fidelity === "full"
      ? "Full Fidelity"
      : d.fidelity === "partial"
      ? "Partial Fidelity"
      : "Base Mesh Only";
    const dotClass = this.isBaked ? "full" : d.fidelity;
    const issueCount =
      d.unsupportedModifiers.length +
      d.unsupportedObjectTypes.length +
      d.unsupportedShaderNodes.length +
      d.missingExternalFiles.length;

    this.diagBtnEl.style.display = "inline-flex";
    this.diagBtnEl.innerHTML = `<span class="bv-dot ${dotClass}"></span><span>${fidelityLabel}${
      issueCount > 0 && !this.isBaked ? ` (${issueCount} notes)` : ""
    }</span>`;

    const sections: string[] = [
      `<div class="bv-diag-row"><span>Blender Version</span><strong>${escapeHtml(d.blenderVersion)} (v${d.fileFormatVersion})</strong></div>`,
      `<div class="bv-diag-row"><span>Compression</span><strong>${escapeHtml(d.compression)}</strong></div>`,
      `<div class="bv-diag-row"><span>Materials / Packed Images</span><strong>${d.stats.materials} / ${d.stats.packedImages}</strong></div>`,
      `<div class="bv-diag-row"><span>Client Parse Time</span><strong>${d.stats.parseMs.toFixed(1)} ms</strong></div>`,
    ];

    if (d.unsupportedModifiers.length > 0) {
      const items = d.unsupportedModifiers
        .map(
          (m) =>
            `<li>${escapeHtml(m.objectName)}: <code>${escapeHtml(m.modifierType)}</code> (${escapeHtml(m.modifierName)} #${m.stackIndex})</li>`
        )
        .join("");
      sections.push(
        `<div class="bv-diag-section"><h4>Skipped Modifiers (${d.unsupportedModifiers.length})</h4><ul class="bv-diag-list">${items}</ul></div>`
      );
    }
    if (d.unsupportedObjectTypes.length > 0) {
      const items = d.unsupportedObjectTypes
        .map((o) => `<li>${escapeHtml(o.objectName)} (<code>${escapeHtml(o.type)}</code>)</li>`)
        .join("");
      sections.push(
        `<div class="bv-diag-section"><h4>Unsupported Object Types</h4><ul class="bv-diag-list">${items}</ul></div>`
      );
    }
    if (d.unsupportedShaderNodes.length > 0) {
      const items = d.unsupportedShaderNodes
        .map(
          (s) =>
            `<li>${escapeHtml(s.materialName)}: <code>${escapeHtml(s.nodeIdname)}</code></li>`
        )
        .join("");
      sections.push(
        `<div class="bv-diag-section"><h4>Unsupported Shader Nodes</h4><ul class="bv-diag-list">${items}</ul></div>`
      );
    }
    if (d.missingExternalFiles.length > 0) {
      const items = d.missingExternalFiles
        .map((p) => `<li><code>${escapeHtml(p)}</code></li>`)
        .join("");
      sections.push(
        `<div class="bv-diag-section"><h4>Unpacked / External Files</h4><ul class="bv-diag-list">${items}</ul></div>`
      );
    }
    if (d.truncatedByBudget) {
      sections.push(
        `<div class="bv-diag-section"><h4>Budget Cap</h4><ul class="bv-diag-list"><li>Mesh geometry truncated by triangle budget.</li></ul></div>`
      );
    }

    this.diagDrawerEl.innerHTML = sections.join("");

    if (!this.isBaked && d.fidelity !== "full" && this._bakeProvider.shouldBake(d)) {
      const btn = document.createElement("button");
      btn.className = "bv-upgrade-btn";
      btn.textContent = `Upgrade fidelity (${this._bakeProvider.name})`;
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Baking…";
        try {
          await this.triggerBake();
        } catch (err) {
          btn.disabled = false;
          btn.textContent = `Retry upgrade (${err instanceof Error ? err.message : "error"})`;
        }
      });
      this.diagDrawerEl.appendChild(btn);
    }
  }

  private setStatus(msg: string): void {
    this.statusEl.textContent = msg;
  }
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function registerBlendViewer(tagName = "blend-viewer"): void {
  if (typeof customElements !== "undefined" && !customElements.get(tagName)) {
    customElements.define(tagName, BlendViewerElement);
  }
}

declare global {
  interface HTMLElementTagNameMap {
    "blend-viewer": BlendViewerElement;
  }
}

