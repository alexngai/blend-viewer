import { isGlb, loadGlb } from "./gltf-session.js";
import { NoopBakeProvider, type BakeProvider, type BakeResult } from "./bake-provider.js";
import { normalizeClipPlanes, WebGL2Renderer, type CameraPreset } from "./renderer/webgl2-renderer.js";
import type {
  AssetResolver,
  BlendPickDetail,
  CameraPose,
  ClipPlane,
  CollectionNode,
  LoadOptions,
  ObjectStyle,
  PickOptions,
  PickResult,
  RenderStats,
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
  /** The view changed (orbit, zoom, presets, resize), at most once a frame. Not fired for `setCameraPose`. */
  "blend-camera-change": CustomEvent<CameraPose>;
  /** A left click that didn't drag: the object under it (or `null`) and the modifier keys. */
  "blend-pick": CustomEvent<BlendPickDetail>;
}

/**
 * Embeddable `<blend-viewer>` Web Component.
 *
 * Attributes:
 * - `src`: URL to a `.blend` file (uncompressed, gzip, or seekable zstd) or a binary glTF (`.glb`)
 * - `wasm-src`: optional override URL for `blend_wasm.wasm`
 * - `shading`: `"auto"` (default) | `"wireframe"` | `"clay"` | `"material"`
 * - `outliner`: `"collapsed"` (default) | `"open"`
 * - `diagnostics`: `"badge"` (default) | `"open"` | `"hidden"`
 * - `camera`: `"active"` | `"orbit"` | `"front"` | `"right"` | `"top"` | `"iso"`
 * - `tone-mapping`: `"agx"` (default) | `"aces"` | `"filmic"` | `"standard"`
 * - `bloom`: `"true"` (default) | `"false"`
 * - `controls`: `"visible"` (default) | `"hidden"`
 * - `grid`: `"visible"` (default) | `"hidden"`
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
    "grid",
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
  private bakedGlb: ArrayBuffer | null = null;
  /** Drag-dropped files are never uploaded by `auto-bake`; only an explicit Upgrade click sends them. */
  private autoBakeAllowed = true;
  /** Aborted when a newer load starts or the element is removed: stale results are dropped. */
  private loadAbort: AbortController | null = null;
  private bakeAbort: AbortController | null = null;
  private live = false;
  private canvasUsed = false;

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
  private objectStyles = new Map<number, ObjectStyle>();
  private clipPlanes: ClipPlane[] = [];
  private sectionFill: [number, number, number] | null = null;
  /** `pickThrough` for clicks (see `pick`): objects less opaque than this are clicked through. */
  pickThrough = 0;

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

  /** Ground grid visibility (`"visible"` | `"hidden"`), also in `screenshot()`. */
  get grid(): "visible" | "hidden" {
    return this.getAttribute("grid")?.toLowerCase() === "hidden" ? "hidden" : "visible";
  }
  set grid(val: "visible" | "hidden") {
    this.setAttribute("grid", val);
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
    // Not in the constructor: adding attributes there breaks `document.createElement`.
    if (!this.hasAttribute("tabindex")) this.tabIndex = 0;
    // Moved within the document (disconnect + reconnect in one task): keep everything.
    if (this.live) return;
    this.live = true;
    this.mountRenderer();
    this.resizeObserver = new ResizeObserver(() => this.renderer?.resize());
    this.resizeObserver.observe(this);
    this.syncAttributes();

    const src = this.getAttribute("src");
    if (src) {
      this.loadUrl(src).catch(() => {}); // reported via status + `blend-error`
    }
  }

  disconnectedCallback(): void {
    // Defer so a DOM move (reconnected before microtasks run) doesn't destroy the scene.
    queueMicrotask(() => {
      if (this.isConnected || !this.live) return;
      this.live = false;
      this.loadAbort?.abort();
      this.bakeAbort?.abort();
      this.resizeObserver?.disconnect();
      this.resizeObserver = null;
      this.currentSession?.dispose();
      this.currentSession = null;
      this.renderer?.dispose();
      this.renderer = null;
    });
  }

  attributeChangedCallback(name: string, oldVal: string | null, newVal: string | null): void {
    if (oldVal === newVal) return;
    if (name === "wasm-src") {
      this.enginePromise = null;
    }
    // Before connectedCallback (incl. upgrade of parsed markup) it reads all attributes itself.
    if (!this.live) return;
    if (name === "src" && newVal) {
      this.loadUrl(newVal).catch(() => {}); // reported via status + `blend-error`
    } else {
      this.syncAttributes();
    }
  }

  /** Loads a `.blend` or binary glTF (`.glb`) file from a URL. */
  loadUrl(url: string, options?: LoadOptions): Promise<ViewerManifest> {
    // Fetch the WASM engine alongside the file, unless the file is a .glb (pure JS).
    const prefetchEngine = !/\.glb(?:[?#]|$)/i.test(url);
    return this.load(async (signal) => {
      this.setStatus("Fetching…");
      const resp = await fetch(url, { signal });
      if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
      return { bytes: new Uint8Array(await resp.arrayBuffer()), source: url };
    }, options, true, prefetchEngine);
  }

  /** Loads a `.blend` or `.glb` file directly from an `ArrayBuffer` or `Uint8Array`. */
  loadBuffer(data: ArrayBuffer | Uint8Array, options?: LoadOptions): Promise<ViewerManifest> {
    // Own copy: the caller may reuse its buffer, and a later bake re-sends it.
    const bytes = (data instanceof Uint8Array ? data : new Uint8Array(data)).slice();
    return this.load(async () => ({ bytes, source: bytes.buffer }), options, true, !isGlb(bytes));
  }

  /** Loads a `.blend` or `.glb` file from a browser `File` or `Blob` (e.g. from `<input type="file">`). */
  loadFile(file: File | Blob, options?: LoadOptions): Promise<ViewerManifest> {
    return this.load(async () => {
      const buf = await file.arrayBuffer();
      return { bytes: new Uint8Array(buf), source: buf };
    }, options, true, !(file instanceof File && /\.glb$/i.test(file.name)));
  }

  /**
   * Shared load path. A newer load (or removing the element) aborts this one: it then
   * rejects with an `AbortError` without touching the scene or firing `blend-error`.
   */
  private async load(
    read: (signal: AbortSignal) => Promise<{ bytes: Uint8Array; source: ArrayBuffer | string }>,
    options?: LoadOptions,
    autoBakeAllowed = true,
    prefetchEngine = true
  ): Promise<ViewerManifest> {
    this.loadAbort?.abort();
    const ctl = (this.loadAbort = new AbortController());
    try {
      // A failed prefetch is handled in getEngine; a .blend load awaits it again below.
      if (prefetchEngine) void this.getEngine();
      const { bytes, source } = await read(ctl.signal);
      ctl.signal.throwIfAborted();

      let session: LoadedBlendSession;
      const gltf = isGlb(bytes);
      if (gltf) {
        this.setStatus("Parsing .glb…");
        session = loadGlb(bytes, options);
      } else {
        const engine = await this.getEngine();
        ctl.signal.throwIfAborted();
        this.setStatus("Parsing .blend…");
        try {
          session = engine.load(bytes, options);
        } catch (err) {
          // A Rust panic traps the instance and leaks its memory: start a fresh one next time.
          if (err instanceof WebAssembly.RuntimeError) this.enginePromise = null;
          throw err;
        }
      }

      // Immediately surface embedded TEST thumbnail poster if present
      this.showThumbnailPoster(session);

      this.bakeAbort?.abort();
      this.currentSession?.dispose();
      this.currentSession = session;
      // Only a .blend goes to the bake provider: null keeps triggerBake and Upgrade off for glTF.
      this.currentSource = gltf ? null : source;
      this.autoBakeAllowed = autoBakeAllowed;
      this.isBaked = false;
      this.bakedGlb = null;
      this.objectStyles.clear();
      this.emptyHintEl.style.display = "none";

      if (options?.assetResolver) this._assetResolver = options.assetResolver;
      const resolvedShading = this.showInRenderer(session);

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
      if (!ctl.signal.aborted) this.reportError(err);
      throw err;
    }
  }

  /** Invokes the configured `BakeProvider` and hot-swaps the returned `.glb` while preserving camera. */
  async triggerBake(): Promise<void> {
    const session = this.currentSession;
    const source = this.currentSource;
    if (!session || !source) return;
    const diag = session.manifest.diagnostics;
    if (!this._bakeProvider.shouldBake(diag)) return;

    this.bakeAbort?.abort();
    const ctl = (this.bakeAbort = new AbortController());
    const isCurrent = () => !ctl.signal.aborted && session === this.currentSession;
    this.setStatus(`Baking via ${this._bakeProvider.name}…`);
    let result: BakeResult;
    try {
      result = await this._bakeProvider.bake({
        source,
        diagnostics: diag,
        signal: ctl.signal,
        onProgress: (stage, pct) => {
          if (!isCurrent()) return;
          const suffix = pct !== undefined ? ` (${Math.round(pct * 100)}%)` : "";
          this.setStatus(`${stage}${suffix}`);
        },
      });
    } catch (err) {
      if (!isCurrent()) return;
      throw err;
    }
    // A newer file (or bake) replaced this one while the server worked: drop the result.
    if (!isCurrent()) return;
    if (result.format !== "glb") {
      throw new Error(`Unsupported BakeResult format: ${result.format}`);
    }
    const swapped = this.renderer?.hotSwapGlb(result.data);
    this.isBaked = true;
    this.bakedGlb = result.data;
    if (swapped) {
      this.statsPillEl.textContent = `${swapped.triangles.toLocaleString()} tris · baked GLB`;
    }
    this.setStatus(`Hot-swapped baked GLB (${this._bakeProvider.name})`);
    this.renderDiagnostics();
    this.dispatchEvent(new CustomEvent("blend-baked", { detail: result }));
  }

  private async maybeAutoBake(): Promise<void> {
    if (!this.currentSession || !this.autoBakeAllowed) return;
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

  private getEngine(): Promise<BlendWasmEngine> {
    if (!this.enginePromise) {
      const p = BlendWasmEngine.instantiate(this.getAttribute("wasm-src") || DEFAULT_WASM_URL);
      // Don't cache a failure (e.g. a network blip): the next load retries.
      p.catch(() => {
        if (this.enginePromise === p) this.enginePromise = null;
      });
      this.enginePromise = p;
    }
    return this.enginePromise;
  }

  /** (Re)creates the renderer; a canvas whose context was released is swapped for a fresh one. */
  private mountRenderer(): void {
    this.renderer?.dispose();
    this.renderer = null;
    if (this.canvasUsed) {
      const fresh = this.canvas.cloneNode() as HTMLCanvasElement;
      this.canvas.replaceWith(fresh);
      this.canvas = fresh;
    }
    this.canvasUsed = true;
    try {
      const r = new WebGL2Renderer(this.canvas);
      r.onFrameChange = (frame) => this.syncTimelineFrame(frame);
      r.onCameraChange = () =>
        this.dispatchEvent(new CustomEvent("blend-camera-change", { detail: r.getCameraPose() }));
      r.onContextRestored = () => this.remountAfterContextLoss();
      r.onClick = (e) => {
        const detail: BlendPickDetail = {
          result: r.pick(e.clientX, e.clientY, { pickThrough: this.pickThrough }),
          shiftKey: e.shiftKey,
          ctrlKey: e.ctrlKey,
          altKey: e.altKey,
          metaKey: e.metaKey,
        };
        this.dispatchEvent(new CustomEvent("blend-pick", { detail }));
      };
      r.setClipPlanes(this.clipPlanes);
      r.setSectionFill(this.sectionFill);
      this.renderer = r;
    } catch (err) {
      this.reportError(err); // e.g. WebGL2 unavailable: parsing/manifest still work
    }
  }

  /** The GPU dropped our context and gave it back: rebuild every GPU resource from the session. */
  private remountAfterContextLoss(): void {
    const post = this.renderer?.getPostSettings();
    this.mountRenderer();
    const r = this.renderer;
    if (!r) return;
    r.resize();
    if (this.currentSession) this.showInRenderer(this.currentSession);
    for (const [idx, visible] of this.objectVisibility) r.setObjectVisibility(idx, visible);
    r.setObjectStyles(this.objectStyles);
    if (this.bakedGlb) r.hotSwapGlb(this.bakedGlb);
    if (post) {
      r.setToneMapping(post.toneMapping);
      r.setBloomEnabled(post.bloomEnabled);
    }
    r.setGridVisible(this.grid === "visible");
    this.syncPostUi();
    this.updateTimelineUi();
  }

  private showInRenderer(session: LoadedBlendSession): ResolvedShadingMode {
    const shading = this.resolveShading(session.manifest);
    if (this.renderer) {
      // Set before loadSession so texture requests for the new file use the current resolver.
      this.renderer.assetResolver = this._assetResolver;
      this.renderer.loadSession(session, shading);
      this.applyCameraAttribute(session.manifest);
    }
    return shading;
  }

  private reportError(err: unknown): void {
    const error = err instanceof Error ? err : new Error(String(err));
    this.setStatus(`Error: ${error.message}`);
    this.dispatchEvent(new CustomEvent("blend-error", { detail: error }));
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

  /** Frames the orbit camera to fit the visible objects (hidden ones are left out). */
  frameBounds(): void {
    this.renderer?.frameBounds(false);
  }

  /**
   * Frames the given objects (indices into `manifest.objects`), keeping the view direction.
   * `padding` is extra margin as a fraction of their size (default `0.15`).
   */
  frameObjects(objectIndices: number[], options?: { padding?: number }): void {
    this.renderer?.frameObjects(objectIndices, options?.padding ?? 0.15);
  }

  /** Frames one object (an index into `manifest.objects`). */
  focusObject(objectIndex: number): void {
    this.renderer?.focusObject(objectIndex);
  }

  /**
   * Places the orbit camera, in Blender's Z-up world space. With the same position, target and
   * `fovY` as a three.js `PerspectiveCamera` (Y-up, so swap axes), it frames the same view.
   * Unset `fovY`, `orthoScale`, `near` and `far` keep their current values.
   */
  setCameraPose(pose: CameraPose): void {
    this.renderer?.setCameraPose(pose);
    if (this.cameraSelectEl) this.cameraSelectEl.value = "preset:iso";
  }

  /** The current view in Blender's Z-up world space, or `null` before the viewer is ready. */
  getCameraPose(): CameraPose | null {
    return this.renderer?.getCameraPose() ?? null;
  }

  /** Shows or hides a scene object by its index in `manifest.objects`. */
  setObjectVisibility(objectIndex: number, visible: boolean): void {
    this.objectVisibility.set(objectIndex, visible);
    this.renderer?.setObjectVisibility(objectIndex, visible);
  }

  /**
   * Overrides an object's look (index into `manifest.objects`): `color` (sRGB), `opacity` and
   * `highlight`. `null` restores the file's material. Styles survive camera and shading changes
   * and are cleared when a new file loads.
   */
  setObjectStyle(objectIndex: number, style: ObjectStyle | null): void {
    this.setObjectStyles([[objectIndex, style]]);
  }

  /** Several styles in one call and one redraw, e.g. `viewer.setObjectStyles(map)`. */
  setObjectStyles(entries: Iterable<readonly [number, ObjectStyle | null]>): void {
    const list = [...entries];
    for (const [idx, style] of list) {
      if (style) this.objectStyles.set(idx, style);
      else this.objectStyles.delete(idx);
    }
    this.renderer?.setObjectStyles(list);
  }

  /** Removes every style set with `setObjectStyle(s)`. */
  clearObjectStyles(): void {
    this.objectStyles.clear();
    this.renderer?.clearObjectStyles();
  }

  /**
   * The visible object under a point in client (CSS) pixels, as from a `PointerEvent`, or
   * `null`. Hidden objects are never hit. `point` and `normal` are in Blender's Z-up space.
   */
  pick(clientX: number, clientY: number, options?: PickOptions): PickResult | null {
    return this.renderer?.pick(clientX, clientY, options) ?? null;
  }

  /**
   * Cuts the scene with up to 6 planes in Blender's Z-up world space (see `ClipPlane`), in every
   * shading mode, in shadows and in `pick`. Only what all planes keep is drawn. `null` or `[]`
   * removes the cut. Planes stay set when a new file loads.
   */
  setClipPlanes(planes: readonly ClipPlane[] | null): void {
    const list = (planes ?? []).map((p): ClipPlane => ({
      normal: [p.normal[0], p.normal[1], p.normal[2]],
      offset: p.offset,
    }));
    normalizeClipPlanes(list); // throws on a bad plane, before anything is stored
    this.clipPlanes = list;
    this.renderer?.setClipPlanes(list);
  }

  /** Keeps only what is inside a Z-up box: a cut-away view (6 planes). */
  setClipBox(min: [number, number, number], max: [number, number, number]): void {
    this.setClipPlanes([
      { normal: [-1, 0, 0], offset: -min[0] },
      { normal: [0, -1, 0], offset: -min[1] },
      { normal: [0, 0, -1], offset: -min[2] },
      { normal: [1, 0, 0], offset: max[0] },
      { normal: [0, 1, 0], offset: max[1] },
      { normal: [0, 0, 1], offset: max[2] },
    ]);
  }

  /** Removes the clip planes or box. */
  clearClipPlanes(): void {
    this.setClipPlanes(null);
  }

  /**
   * Fills the faces cut by the clip planes in a flat sRGB colour (0..1), so solid walls read as
   * solid (poché); `null` leaves cuts hollow (the default). It works on closed meshes: the fill
   * is drawn where the inside of a solid shows through the cut, so an open surface seen from
   * behind through the cut also takes it, and solids that overlap (walls lapped at a corner)
   * show the faces inside each other. Glass, volumes and faded objects stay hollow. In
   * material shading the colour goes through tone mapping like the rest of the frame.
   */
  setSectionFill(color: [number, number, number] | null): void {
    this.sectionFill = color ? [color[0], color[1], color[2]] : null;
    this.renderer?.setSectionFill(this.sectionFill);
  }

  /** Draw calls in the last frame (objects that share a mesh and material draw as one). */
  getRenderStats(): RenderStats | null {
    return this.renderer?.getRenderStats() ?? null;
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
    // Unpacked images are listed with `byteLen: 0`; they only load through an `assetResolver`.
    const allTexturesMissing =
      !hasShaderGraph &&
      !this._assetResolver &&
      manifest.diagnostics.missingExternalFiles.length > 0 &&
      !manifest.packedImages.some((im) => im.byteLen > 0);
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
    this.renderer?.setGridVisible(this.grid === "visible");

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
        <strong>Drop a .blend or .glb file here</strong>
        <span>Raw, Gzip, or Zstd · Blender 2.8 – 5.x · 100% client-side WASM</span>
      </div>
      <div class="bv-drop-overlay">Drop .blend or .glb file to inspect</div>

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
      const read = async () => {
        const buf = await file.arrayBuffer();
        return { bytes: new Uint8Array(buf), source: buf };
      };
      // autoBakeAllowed=false: never upload a user's local file without an explicit click.
      this.load(read, undefined, false, !/\.glb$/i.test(file.name)).catch(() => {}); // reported via status + `blend-error`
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
      d.missingExternalFiles.length +
      (d.unsupportedExtensions?.length ?? 0);

    this.diagBtnEl.style.display = "inline-flex";
    this.diagBtnEl.innerHTML = `<span class="bv-dot ${dotClass}"></span><span>${fidelityLabel}${
      issueCount > 0 && !this.isBaked ? ` (${issueCount} notes)` : ""
    }</span>`;

    const sections: string[] = [
      this.currentSource
        ? `<div class="bv-diag-row"><span>Blender Version</span><strong>${escapeHtml(d.blenderVersion)} (v${d.fileFormatVersion})</strong></div>`
        : `<div class="bv-diag-row"><span>Format</span><strong>${escapeHtml(d.blenderVersion)}</strong></div>`,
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
    if (d.unsupportedExtensions?.length) {
      const items = d.unsupportedExtensions.map((e) => `<li><code>${escapeHtml(e)}</code></li>`).join("");
      sections.push(
        `<div class="bv-diag-section"><h4>Ignored glTF Extensions</h4><ul class="bv-diag-list">${items}</ul></div>`
      );
    }
    if (d.truncatedByBudget) {
      sections.push(
        `<div class="bv-diag-section"><h4>Budget Cap</h4><ul class="bv-diag-list"><li>Some geometry was left out by a load budget (triangles, size, draw calls or objects).</li></ul></div>`
      );
    }

    this.diagDrawerEl.innerHTML = sections.join("");

    if (this.currentSource && !this.isBaked && d.fidelity !== "full" && this._bakeProvider.shouldBake(d)) {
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

