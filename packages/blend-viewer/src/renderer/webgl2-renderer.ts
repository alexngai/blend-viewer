import type {
  Aabb,
  CameraPose,
  ClipPlane,
  ManifestCamera,
  ManifestLight,
  MaterialData,
  ObjectStyle,
  PickOptions,
  PickResult,
  RenderStats,
  ResolvedShadingMode,
  ToneMappingMode,
  ViewerManifest,
  WorldData,
} from "../types.js";
import type { LoadedBlendSession } from "../wasm-bridge.js";
import { type EvaluatedFrame, mat4Mul, SceneAnimator } from "./animation.js";
import { parseGlb } from "./glb-loader.js";
import { buildHdrHalfFloatMips, decodeRadianceHdr, type HalfFloatMipLevel } from "./hdr-decoder.js";
import {
  mat4InvertRigidOrAffine,
  mat4LookAt,
  mat4Ortho,
  mat4Perspective,
  type Vec3,
} from "./math.js";
import {
  BLOOM_BLUR_FRAG,
  BLOOM_EXTRACT_FRAG,
  buildGraphPbrFragmentShader,
  CLAY_FRAG,
  GRID_FRAG,
  GRID_VERT,
  MESH_VERT,
  PBR_FRAG,
  PICK_FRAG,
  POST_FRAG,
  POST_VERT,
  SHADOW_FRAG,
  SHADOW_VERT,
  SILHOUETTE_FRAG,
  SKY_FRAG,
  SKY_VERT,
  WIRE_FRAG,
  WIRE_VERT,
} from "./shaders.js";

export type CameraPreset = "orbit" | "front" | "right" | "top" | "iso";

const zupToYup = (v: ArrayLike<number>): Vec3 => [v[0], v[2], -v[1]];
const yupToZup = (v: ArrayLike<number>): Vec3 => [v[0], -v[2], v[1]];
const MAX_PITCH = Math.PI * 0.495;

/** GPU buffers of one primitive, shared by every object that uses the same mesh. */
interface GpuGeometry {
  id: number;
  vao: WebGLVertexArrayObject;
  wireVao: WebGLVertexArrayObject;
  vboPos: WebGLBuffer;
  vboNorm: WebGLBuffer;
  vboUv: WebGLBuffer;
  vboColor: WebGLBuffer | null;
  vboJoints: WebGLBuffer | null;
  vboWeights: WebGLBuffer | null;
  eboTri: WebGLBuffer;
  eboWire: WebGLBuffer;
  idxCount: number;
  wireIdxCount: number;
}

interface GpuDrawCall {
  /** Index in `drawCalls`; the pick pass writes `id + 1`. */
  id: number;
  /** Index in `manifest.drawCalls` (or the baked `.glb`'s primitives). */
  drawCallIndex: number;
  objectIndex: number;
  objectName: string;
  visible: boolean;
  matrixWorld: Float32Array;
  negativeScale: boolean;
  materialIndex: number | null;
  skinArmatureObjectIndex: number | null;
  bonePalette: Float32Array | null;
  localMin: [number, number, number];
  localSize: [number, number, number];
  geom: GpuGeometry;
  worldCenter: Vec3;
  worldRadius: number;
  basePos?: Float32Array;
  blendedPos?: Float32Array;
  blendedNorm?: Float32Array;
  triIndices?: Uint32Array;
  preserveVolume?: boolean;
  morphTargets?: Array<{ name: string; defaultValue: number; delta: Float32Array }>;
}

/** A draw call in one pass's draw order; `blend` puts it in the alpha-blended part. */
interface DrawItem {
  dc: GpuDrawCall;
  mat: MaterialData;
  /** Material index for grouping (-1 when the pass ignores materials). */
  matKey: number;
  blend: boolean;
}

/** Consecutive items drawn with one instanced call: instances `first .. first + count - 1`. */
interface DrawBatch extends DrawItem {
  first: number;
  count: number;
}

/** Orders items so that ones that can share an instanced draw end up next to each other. */
const byBatchKey = (a: DrawItem, b: DrawItem): number =>
  a.matKey - b.matKey || a.dc.geom.id - b.dc.geom.id || Number(a.dc.negativeScale) - Number(b.dc.negativeScale);

interface ResolvedStyle {
  color: Vec3 | null; // linear
  opacity: number;
  highlight: Vec3 | null; // linear
}

/** Per-instance floats: model matrix (16), style colour (4), opacity + pick id (4), highlight (4). */
const INSTANCE_FLOATS = 28;
const INSTANCE_BYTES = INSTANCE_FLOATS * 4;
const DEFAULT_HIGHLIGHT: Vec3 = [1.0, 0.55, 0.1]; // sRGB

const srgbToLinear = (c: number): number =>
  c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);

/** sRGB [r, g, b] in 0..1 to linear, or null if it isn't three finite numbers. */
function linearColor(c: unknown): Vec3 | null {
  if (!Array.isArray(c) || c.length < 3) return null;
  const out = c.slice(0, 3).map((v) => (typeof v === "number" && Number.isFinite(v) ? srgbToLinear(Math.min(Math.max(v, 0), 1)) : NaN));
  return out.every((v) => !Number.isNaN(v)) ? (out as Vec3) : null;
}

interface ProgramBundle {
  program: WebGLProgram;
  uniforms: Record<string, WebGLUniformLocation | null>;
}

const DEFAULT_MAT: MaterialData = {
  name: "Default",
  useNodes: false,
  baseColor: [0.76, 0.77, 0.79, 1.0],
  metallic: 0.0,
  roughness: 0.48,
  emissive: [0, 0, 0],
  alpha: 1.0,
  baseColorTexture: null,
  metallicTexture: null,
  roughnessTexture: null,
  emissiveTexture: null,
  normalTexture: null,
  alphaTexture: null,
};

const SHADOW_SIZE = 2048;
const MAX_CLIP_PLANES = 6;
const CLIP_UNIFORMS = ["uClipPlanes", "uClipCount", "uSectionFill"];

/**
 * Z-up clip planes as the `uClipPlanes` array: render (Y-up) space, unit normals, offsets scaled
 * to match. Throws RangeError for more than 6 planes or a zero or non-finite plane.
 */
export function normalizeClipPlanes(planes: readonly ClipPlane[]): Float32Array {
  if (planes.length > MAX_CLIP_PLANES) throw new RangeError(`At most ${MAX_CLIP_PLANES} clip planes`);
  const out = new Float32Array(MAX_CLIP_PLANES * 4);
  planes.forEach((plane, i) => {
    const n = zupToYup(plane.normal);
    const len = Math.hypot(n[0], n[1], n[2]);
    if (!(len > 0) || !Number.isFinite(len) || !Number.isFinite(plane.offset)) {
      throw new RangeError("A clip plane needs a finite, non-zero normal and a finite offset");
    }
    out.set([n[0] / len, n[1] / len, n[2] / len, plane.offset / len], i * 4);
  });
  return out;
}

const PBR_UNIFORMS = [
  ...CLIP_UNIFORMS,
  "uView",
  "uProj",
  "uLightSpaceMat0",
  "uLightSpaceMat1",
  "uShadowParams0",
  "uShadowParams1",
  "uLocalMin",
  "uLocalSize",
  "uSkinned",
  "uBoneMatrices",
  "uCameraPos",
  "uBaseColor",
  "uMetallic",
  "uRoughness",
  "uEmissive",
  "uCoatWeight",
  "uCoatRoughness",
  "uTransmission",
  "uIor",
  "uSubsurfaceWeight",
  "uSubsurfaceRadius",
  "uSubsurfaceScale",
  "uSheenWeight",
  "uIsVolume",
  "uVolumeDensity",
  "uVolumeColor",
  "uVolumeEmission",
  "uVolumeAnisotropy",
  "uWorldColor",
  "uShadowLightIdx0",
  "uShadowLightIdx1",
  "uShadowMap0",
  "uShadowMap1",
  "uHasEnvMap",
  "uEnvIsHdr",
  "uEnvStrength",
  "uEnvMaxMip",
  "uEnvMap",
  "uOutputLinear",
  "uMatBlended",
  "uHasBaseColorTex",
  "uBaseColorTex",
  "uHasMetallicTex",
  "uMetallicTex",
  "uHasRoughnessTex",
  "uRoughnessTex",
  "uHasNormalTex",
  "uNormalTex",
  "uHasEmissiveTex",
  "uEmissiveTex",
  "uLightCount",
  "uLightPosDir",
  "uLightColorEnergy",
  "uLightSpotDirCos",
  "uLightSpotInner",
];

export class WebGL2Renderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly clayProg: ProgramBundle;
  private readonly pbrProg: ProgramBundle;
  private readonly shadowProg: ProgramBundle;
  private readonly skyProg: ProgramBundle;
  private readonly bloomExtractProg: ProgramBundle;
  private readonly bloomBlurProg: ProgramBundle;
  private readonly postProg: ProgramBundle;
  private readonly silhouetteProg: ProgramBundle;
  private readonly wireProg: ProgramBundle;
  private readonly gridProg: ProgramBundle;
  private readonly pickProg: ProgramBundle;
  /** Per-instance data for the pass being drawn (see INSTANCE_FLOATS); refilled each pass. */
  private readonly instanceVbo: WebGLBuffer;
  private instanceData = new Float32Array(INSTANCE_FLOATS * 256);
  private nextGeomId = 0;
  private pickFbo: WebGLFramebuffer | null = null;
  private pickRbos: WebGLRenderbuffer[] = [];
  private styles = new Map<number, ResolvedStyle>();
  /** Section planes in render (Y-up) space: xyz unit normal, w offset; dot(n, p) > w is cut. */
  private clipPlanes: Float32Array = new Float32Array(MAX_CLIP_PLANES * 4);
  private clipCount = 0;
  /** sRGB colour of cut faces, or null for hollow cuts. */
  private sectionFill: Vec3 | null = null;
  private drawCount = 0;
  private stats: RenderStats = { drawCalls: 0, shadowDrawCalls: 0 };
  private readonly graphProgs = new Map<string, ProgramBundle | null>();

  private shadowFbos: [WebGLFramebuffer | null, WebGLFramebuffer | null] = [null, null];
  private shadowTexs: [WebGLTexture | null, WebGLTexture | null] = [null, null];
  private lightSpaceMats: [Float32Array, Float32Array] = [
    new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  ];
  private shadowLightIdxs: [number, number] = [-1, -1];
  /** Per slot: (texel size in world units, 1 / depth range); zero for perspective lights. */
  private shadowParams: [Float32Array, Float32Array] = [new Float32Array(4), new Float32Array(4)];

  // Offscreen HDR + quarter-res Bloom FBO pipeline
  private readonly hasHdrFboSupport: boolean;
  private hdrFbo: WebGLFramebuffer | null = null;
  private hdrColorTex: WebGLTexture | null = null;
  private hdrDepthRbo: WebGLRenderbuffer | null = null;
  private bloomFbos: [WebGLFramebuffer | null, WebGLFramebuffer | null] = [null, null];
  private bloomTexs: [WebGLTexture | null, WebGLTexture | null] = [null, null];
  private postW = 0;
  private postH = 0;
  private toneMapping: ToneMappingMode = "agx";
  private bloomEnabled = true;
  private gridVisible = true;

  private gridVao: WebGLVertexArrayObject | null = null;
  private gridVbo: WebGLBuffer | null = null;
  private gridVertCount = 0;
  private gridFadeRadius = 18;

  private drawCalls: GpuDrawCall[] = [];
  private materials: MaterialData[] = [];
  private lights: ManifestLight[] = [];
  private cameras: ManifestCamera[] = [];
  private world: WorldData | null = null;
  private sceneBounds: Aabb | null = null;
  /** Bounds of visible draw calls; `undefined` until recomputed after a change. */
  private visibleBoundsCache: Aabb | null | undefined = undefined;

  private animator: SceneAnimator | null = null;
  private isPlaying = false;
  private currentFrame = 1;
  private lastTickMs = 0;
  onFrameChange: ((frame: number) => void) | null = null;

  private session: LoadedBlendSession | null = null;
  private glbImageBlobs: Blob[] | null = null;
  /** Resolver for unpacked image paths. Assign directly to skip the reload `setAssetResolver` does. */
  assetResolver: ((filepath: string) => Promise<Blob | ArrayBuffer | Uint8Array | string | null>) | null = null;
  private textures = new Map<number, WebGLTexture>();
  private hdrTextureMaxMip = new Map<number, number>();
  private loadingTextures = new Set<number>();
  private texturesRequested = false;
  /** Bumped by `clearGpuScene`: async texture loads from an older scene are dropped. */
  private sceneGen = 0;
  /** Bound for shader-graph textures that are missing or still loading (unbound samples black). */
  private readonly whiteTex: WebGLTexture | null;
  private contextLost = false;
  /** Called after the browser restores a lost context; GPU state must be rebuilt from scratch. */
  onContextRestored: (() => void) | null = null;

  private shading: ResolvedShadingMode = "clay";
  private activeSceneCamera: number | null = null;

  // Orbit camera state (spherical coordinates around `target`)
  private target: Vec3 = [0, 0.8, 0];
  private yaw = 0.78;
  private pitch = 0.42;
  private distance = 6.0;
  private near = 0.05;
  private far = 500;
  private fovY = (45 * Math.PI) / 180;
  private projection: "perspective" | "orthographic" = "perspective";
  /** Orthographic view width over `distance`, so zooming scales the view. */
  private orthoRatio = 1;
  /** Called after a rendered frame whose view or projection changed. */
  onCameraChange: (() => void) | null = null;
  private lastViewProj = new Float32Array(32);
  /** `setCameraPose` changes are not reported, so two synced viewers don't echo. */
  private quietCameraChange = false;

  private dirty = true;
  private rafId = 0;
  private disposed = false;

  // Pointer interaction state
  private activePointers = new Map<number, { x: number; y: number }>();
  private dragMode: "none" | "orbit" | "pan" = "none";
  private lastX = 0;
  private lastY = 0;
  private lastPinchDist = 0;
  /** Where a left-button press started, until the pointer moves more than 4 px (then it's a drag). */
  private clickStart: { id: number; x: number; y: number } | null = null;
  /** Called for a left click that didn't drag. */
  onClick: ((e: PointerEvent) => void) | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new Error("WebGL2 is not supported in this browser");
    }
    this.gl = gl;
    this.hasHdrFboSupport = Boolean(gl.getExtension("EXT_color_buffer_float"));

    this.clayProg = compileProgram(gl, MESH_VERT, CLAY_FRAG, [
      "uView",
      "uProj",
      "uLocalMin",
      "uLocalSize",
      "uSkinned",
      "uBoneMatrices",
      "uCameraPos",
      "uBaseTint",
      ...CLIP_UNIFORMS,
    ]);
    this.pbrProg = compileProgram(gl, MESH_VERT, PBR_FRAG, PBR_UNIFORMS);
    this.shadowProg = compileProgram(gl, SHADOW_VERT, SHADOW_FRAG, [
      "uLightSpaceMat",
      "uSkinned",
      "uBoneMatrices",
      ...CLIP_UNIFORMS,
    ]);
    this.skyProg = compileProgram(gl, SKY_VERT, SKY_FRAG, [
      "uInvViewProj",
      "uCameraPos",
      "uSunDir",
      "uStrength",
      "uHasEnvMap",
      "uEnvIsHdr",
      "uEnvMap",
      "uOutputLinear",
    ]);
    this.bloomExtractProg = compileProgram(gl, POST_VERT, BLOOM_EXTRACT_FRAG, [
      "uSceneTex",
      "uThreshold",
    ]);
    this.bloomBlurProg = compileProgram(gl, POST_VERT, BLOOM_BLUR_FRAG, ["uTex", "uDir"]);
    this.postProg = compileProgram(gl, POST_VERT, POST_FRAG, [
      "uSceneTex",
      "uBloomTex",
      "uBloomIntensity",
      "uExposure",
      "uToneMap",
    ]);
    this.initShadowMap();
    this.silhouetteProg = compileProgram(gl, MESH_VERT, SILHOUETTE_FRAG, [
      "uView",
      "uProj",
      "uLocalMin",
      "uLocalSize",
      "uSkinned",
      "uBoneMatrices",
      ...CLIP_UNIFORMS,
    ]);
    this.wireProg = compileProgram(gl, WIRE_VERT, WIRE_FRAG, [
      "uView",
      "uProj",
      "uSkinned",
      "uBoneMatrices",
      "uWireColor",
      ...CLIP_UNIFORMS,
    ]);
    this.pickProg = compileProgram(gl, MESH_VERT, PICK_FRAG, [
      "uView",
      "uProj",
      "uLocalMin",
      "uLocalSize",
      "uSkinned",
      "uBoneMatrices",
      "uCameraPos",
      ...CLIP_UNIFORMS,
    ]);
    this.instanceVbo = gl.createBuffer()!;
    this.gridProg = compileProgram(gl, GRID_VERT, GRID_FRAG, [
      "uView",
      "uProj",
      "uCameraPos",
      "uGridFadeRadius",
    ]);

    this.whiteTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.whiteTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.buildGrid(1.0, 20);
    this.bindInputEvents();
    this.startLoop();
  }

  loadSession(session: LoadedBlendSession, resolvedShading: ResolvedShadingMode): void {
    this.clearGpuScene();
    this.session = session;
    this.glbImageBlobs = null;
    this.shading = resolvedShading;

    const manifest: ViewerManifest = session.manifest;
    this.materials = manifest.materials;
    this.lights = manifest.lights;
    this.cameras = manifest.cameras;
    this.world = manifest.world ?? null;
    this.sceneBounds = manifest.worldAabb;
    const vt = (this.world?.viewTransform ?? "AgX").toLowerCase();
    this.toneMapping = vt.includes("filmic")
      ? "filmic"
      : vt.includes("standard")
        ? "standard"
        : vt.includes("aces")
          ? "aces"
          : "agx";

    const arena = session.getGeometryArena();
    // Linked duplicates point at the same packed buffers: upload them once and draw them instanced.
    const geomCache = new Map<string, GpuGeometry>();
    this.styles.clear();

    for (let dcIndex = 0; dcIndex < manifest.drawCalls.length; dcIndex++) {
      const dc = manifest.drawCalls[dcIndex];
      const p = dc.primitive;
      if (p.vertCount === 0 || p.idxCount === 0) continue;

      // Zero-copy typed array views directly over WASM linear memory
      const posView = new Float32Array(
        arena.buffer,
        arena.byteOffset + p.posOffset,
        p.vertCount * 3
      );
      const normView = new Float32Array(
        arena.buffer,
        arena.byteOffset + p.normOffset,
        p.vertCount * 3
      );
      const uvView = new Float32Array(
        arena.buffer,
        arena.byteOffset + p.uvOffset,
        p.vertCount * 2
      );
      const idxView = new Uint32Array(arena.buffer, arena.byteOffset + p.idxOffset, p.idxCount);
      const wireView = new Uint32Array(
        arena.buffer,
        arena.byteOffset + p.wireIdxOffset,
        p.wireIdxCount
      );
      const colorView =
        p.colorOffset !== null && p.colorOffset !== undefined
          ? new Float32Array(arena.buffer, arena.byteOffset + p.colorOffset, p.vertCount * 4)
          : null;
      const jointsView =
        p.jointsOffset !== null && p.jointsOffset !== undefined
          ? new Float32Array(arena.buffer, arena.byteOffset + p.jointsOffset, p.vertCount * 4)
          : null;
      const weightsView =
        p.weightsOffset !== null && p.weightsOffset !== undefined
          ? new Float32Array(arena.buffer, arena.byteOffset + p.weightsOffset, p.vertCount * 4)
          : null;

      const matWorld = new Float32Array(dc.matrixWorld);
      const center = transformCenter(matWorld, p.localAabb);
      const localMin: [number, number, number] = [...p.localAabb.min];
      const localSize: [number, number, number] = [
        Math.max(p.localAabb.max[0] - p.localAabb.min[0], 1e-4),
        Math.max(p.localAabb.max[1] - p.localAabb.min[1], 1e-4),
        Math.max(p.localAabb.max[2] - p.localAabb.min[2], 1e-4),
      ];

      // Shape keys rewrite the position buffer per object, so those never share.
      const hasMorphs = Boolean(p.morphTargets && p.morphTargets.length > 0);
      const key = [p.posOffset, p.normOffset, p.uvOffset, p.colorOffset, p.jointsOffset, p.weightsOffset, p.idxOffset, p.wireIdxOffset].join(":");
      let geom = hasMorphs ? undefined : geomCache.get(key);
      if (!geom) {
        geom = this.uploadGeometry(posView, normView, uvView, colorView, jointsView, weightsView, idxView, wireView);
        if (!hasMorphs) geomCache.set(key, geom);
      }
      const gpuDc: GpuDrawCall = {
        id: this.drawCalls.length,
        drawCallIndex: dcIndex,
        objectIndex: dc.objectIndex,
        objectName: dc.objectName,
        visible: dc.visible,
        matrixWorld: matWorld,
        negativeScale: dc.negativeScale,
        materialIndex: dc.materialIndex,
        skinArmatureObjectIndex: dc.skinArmatureObjectIndex ?? null,
        bonePalette: null,
        localMin,
        localSize,
        geom,
        worldCenter: center.center,
        worldRadius: center.radius,
      };
      gpuDc.preserveVolume = Boolean(manifest.objects[dc.objectIndex]?.armaturePreserveVolume);
      if (p.morphTargets && p.morphTargets.length > 0) {
        gpuDc.basePos = new Float32Array(posView);
        gpuDc.blendedPos = new Float32Array(posView.length);
        gpuDc.blendedNorm = new Float32Array(posView.length);
        gpuDc.triIndices = new Uint32Array(idxView);
        gpuDc.morphTargets = p.morphTargets.map((mt) => ({
          name: mt.name,
          defaultValue: mt.defaultValue,
          delta: new Float32Array(
            arena.buffer,
            arena.byteOffset + mt.deltaPosOffset,
            p.vertCount * 3
          ).slice(),
        }));
      }
      this.drawCalls.push(gpuDc);
    }

    this.animator = new SceneAnimator(manifest);
    this.isPlaying = false;
    this.currentFrame = manifest.timeline?.frameCurrent ?? this.animator.frameStart;
    if (this.animator.hasAnimation) {
      this.applyAnimationFrame(this.currentFrame);
    }

    this.rebuildGridForBounds();
    this.frameBounds();

    if (this.shading === "material") {
      this.ensureTexturesLoaded();
    }
    this.dirty = true;
  }

  getAnimationInfo(): {
    hasAnimation: boolean;
    fps: number;
    frameStart: number;
    frameEnd: number;
    currentFrame: number;
    playing: boolean;
  } {
    if (!this.animator || !this.animator.hasAnimation) {
      return {
        hasAnimation: false,
        fps: 24,
        frameStart: 1,
        frameEnd: 1,
        currentFrame: 1,
        playing: false,
      };
    }
    return {
      hasAnimation: true,
      fps: this.animator.fps,
      frameStart: this.animator.frameStart,
      frameEnd: this.animator.frameEnd,
      currentFrame: this.currentFrame,
      playing: this.isPlaying,
    };
  }

  setFrame(frame: number): void {
    if (!this.animator || !this.animator.hasAnimation) return;
    const clamped = Math.max(this.animator.frameStart, Math.min(this.animator.frameEnd, frame));
    this.currentFrame = clamped;
    this.applyAnimationFrame(clamped);
    this.onFrameChange?.(clamped);
    this.dirty = true;
  }

  play(): void {
    if (!this.animator || !this.animator.hasAnimation) return;
    this.isPlaying = true;
    this.lastTickMs = performance.now();
  }

  pause(): void {
    this.isPlaying = false;
  }

  togglePlay(): boolean {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
    return this.isPlaying;
  }

  private applyAnimationFrame(frame: number): void {
    if (!this.animator) return;
    const evalFrame: EvaluatedFrame = this.animator.evaluate(frame);
    const paletteCache = new Map<string, Float32Array | null>();
    const gl = this.gl;
    this.visibleBoundsCache = undefined;

    for (const dc of this.drawCalls) {
      const m = evalFrame.objectWorldYup[dc.objectIndex];
      if (m) dc.matrixWorld = m;
      if (dc.skinArmatureObjectIndex !== null) {
        const key = `${dc.objectIndex}:${dc.skinArmatureObjectIndex}`;
        let pal = paletteCache.get(key);
        if (pal === undefined) {
          pal = this.animator.buildMeshSkinPalette(
            evalFrame,
            dc.objectIndex,
            dc.skinArmatureObjectIndex
          );
          paletteCache.set(key, pal);
        }
        dc.bonePalette = pal;
      }
      if (dc.morphTargets && dc.basePos && dc.blendedPos) {
        dc.blendedPos.set(dc.basePos);
        const objWeights = evalFrame.shapeKeyWeights.get(dc.objectIndex);
        for (const mt of dc.morphTargets) {
          const w = objWeights?.get(mt.name) ?? mt.defaultValue;
          if (Math.abs(w) > 1e-6) {
            const d = mt.delta;
            const out = dc.blendedPos;
            for (let j = 0; j < out.length; j++) {
              out[j] += w * d[j];
            }
          }
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, dc.geom.vboPos);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, dc.blendedPos);

        // Recompute smooth area-weighted vertex normals for accurate lighting on morphed meshes
        if (dc.blendedNorm && dc.triIndices) {
          const pos = dc.blendedPos;
          const nrm = dc.blendedNorm;
          const idx = dc.triIndices;
          nrm.fill(0);
          for (let t = 0; t + 2 < idx.length; t += 3) {
            const i0 = idx[t] * 3;
            const i1 = idx[t + 1] * 3;
            const i2 = idx[t + 2] * 3;
            const ax = pos[i1] - pos[i0], ay = pos[i1 + 1] - pos[i0 + 1], az = pos[i1 + 2] - pos[i0 + 2];
            const bx = pos[i2] - pos[i0], by = pos[i2 + 1] - pos[i0 + 1], bz = pos[i2 + 2] - pos[i0 + 2];
            const nx = ay * bz - az * by;
            const ny = az * bx - ax * bz;
            const nz = ax * by - ay * bx;
            nrm[i0] += nx; nrm[i0 + 1] += ny; nrm[i0 + 2] += nz;
            nrm[i1] += nx; nrm[i1 + 1] += ny; nrm[i1 + 2] += nz;
            nrm[i2] += nx; nrm[i2 + 1] += ny; nrm[i2 + 2] += nz;
          }
          for (let v = 0; v < nrm.length; v += 3) {
            const l = Math.hypot(nrm[v], nrm[v + 1], nrm[v + 2]);
            if (l > 1e-6) {
              nrm[v] /= l; nrm[v + 1] /= l; nrm[v + 2] /= l;
            } else {
              nrm[v] = 0; nrm[v + 1] = 1; nrm[v + 2] = 0;
            }
          }
          gl.bindBuffer(gl.ARRAY_BUFFER, dc.geom.vboNorm);
          gl.bufferSubData(gl.ARRAY_BUFFER, 0, nrm);
        }
      }
    }

    for (const cam of this.cameras) {
      const lens = evalFrame.cameraLens.get(cam.objectName);
      if (lens !== undefined) cam.lensMm = lens;
    }
    for (const l of this.lights) {
      const energy = evalFrame.lightEnergy.get(l.objectName);
      if (energy !== undefined) l.energy = energy;
      const col = evalFrame.lightColor.get(l.objectName);
      if (col !== undefined) l.color = col;
    }
  }

  /**
   * Hot-swaps the rendered geometry with a server-baked `.glb` while preserving the user's
   * exact current camera view and orbit state.
   */
  hotSwapGlb(glbBuffer: ArrayBuffer): { triangles: number; materials: number } {
    const parsed = parseGlb(glbBuffer);
    // Keep styles and picks keyed by manifest.objects index: map baked primitives back by name.
    const indexByName = new Map(this.session?.manifest.objects.map((o) => [o.name, o.index]) ?? []);
    // Preserve camera state (target, yaw, pitch, distance, activeSceneCamera)
    this.clearGpuScene();
    this.session = null;
    this.animator = null;
    this.isPlaying = false;
    this.glbImageBlobs = parsed.imageBlobs;
    this.materials = parsed.materials;

    let totalTris = 0;
    for (let i = 0; i < parsed.primitives.length; i++) {
      const prim = parsed.primitives[i];
      totalTris += Math.floor(prim.indices.length / 3);
      const lo: [number, number, number] = [Infinity, Infinity, Infinity];
      const hi: [number, number, number] = [-Infinity, -Infinity, -Infinity];
      for (let v = 0; v + 2 < prim.positions.length; v += 3) {
        for (let k = 0; k < 3; k++) {
          lo[k] = Math.min(lo[k], prim.positions[v + k]);
          hi[k] = Math.max(hi[k], prim.positions[v + k]);
        }
      }
      if (!(lo[0] <= hi[0])) {
        lo.fill(0);
        hi.fill(0);
      }
      this.drawCalls.push({
        id: this.drawCalls.length,
        drawCallIndex: -1,
        objectIndex: indexByName.get(prim.objectName) ?? -1,
        objectName: prim.objectName,
        visible: true,
        matrixWorld: prim.matrixWorld,
        negativeScale: prim.negativeScale,
        materialIndex: prim.materialIndex,
        skinArmatureObjectIndex: null,
        bonePalette: null,
        localMin: lo,
        localSize: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
        geom: this.uploadGeometry(prim.positions, prim.normals, prim.uvs, null, null, null, prim.indices, prim.wireIndices),
        worldCenter: [0, 0, 0],
        worldRadius: 1.0,
      });
    }

    if (this.shading === "material") {
      this.ensureTexturesLoaded();
    }
    this.dirty = true;
    return { triangles: totalTris, materials: parsed.materials.length };
  }

  setShading(mode: ResolvedShadingMode): void {
    this.shading = mode;
    if (mode === "material") {
      this.ensureTexturesLoaded();
    }
    this.dirty = true;
  }

  setObjectVisibility(objectIndex: number, visible: boolean): void {
    for (const dc of this.drawCalls) {
      if (dc.objectIndex === objectIndex) {
        dc.visible = visible;
      }
    }
    this.visibleBoundsCache = undefined;
    this.dirty = true;
  }

  focusObject(objectIndex: number): void {
    this.frameObjects([objectIndex]);
  }

  /** Frames the given objects (indices into `manifest.objects`), keeping the view direction. */
  frameObjects(objectIndices: number[], padding = 0.15): void {
    const set = new Set(objectIndices);
    const bounds = this.session ? this.boundsOf((dc) => set.has(dc.objectIndex)) : null;
    if (bounds) this.frameAabb(bounds, padding);
  }

  /** Places the orbit camera; position and target are in Blender Z-up world space. */
  setCameraPose(pose: CameraPose): void {
    const eye = zupToYup(pose.position);
    const target = zupToYup(pose.target);
    const d = [eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]];
    const dist = Math.hypot(d[0], d[1], d[2]);
    if (![...eye, ...target].every(Number.isFinite) || dist < 1e-6) return;
    this.activeSceneCamera = null;
    this.target = target;
    this.distance = dist;
    this.yaw = Math.atan2(d[0], d[2]);
    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, Math.asin(d[1] / dist)));
    this.projection = pose.projection === "orthographic" ? "orthographic" : "perspective";
    const pos = (v: number | undefined) => v !== undefined && Number.isFinite(v) && v > 0;
    if (pos(pose.fovY)) this.fovY = Math.min(pose.fovY!, 179) * (Math.PI / 180);
    if (pos(pose.orthoScale)) this.orthoRatio = pose.orthoScale! / dist;
    if (pos(pose.near)) this.near = pose.near!;
    if (pos(pose.far)) this.far = Math.max(pose.far!, this.near * 2);
    this.quietCameraChange = true;
    this.dirty = true;
  }

  /** The current view, scene cameras included, in Blender Z-up world space. */
  getCameraPose(): CameraPose {
    const aspect = this.canvas.width / Math.max(this.canvas.height, 1);
    const cam = this.activeSceneCamera !== null ? this.cameras[this.activeSceneCamera] : undefined;
    if (cam) {
      const m = cam.matrixWorld;
      const eye: Vec3 = [m[12], m[13], m[14]];
      const len = Math.hypot(m[8], m[9], m[10]) || 1;
      const fwd: Vec3 = [-m[8] / len, -m[9] / len, -m[10] / len];
      // Orbit pivot: the visible scene's center, projected onto the view axis.
      const b = this.visibleBounds();
      let reach = 1;
      if (b) {
        const c = [0, 1, 2].map((i) => (b.min[i] + b.max[i]) * 0.5 - eye[i]);
        reach = Math.max(c[0] * fwd[0] + c[1] * fwd[1] + c[2] * fwd[2], 1);
      }
      const ortho = cam.projection === "orthographic";
      return {
        position: yupToZup(eye),
        target: yupToZup([eye[0] + fwd[0] * reach, eye[1] + fwd[1] * reach, eye[2] + fwd[2] * reach]),
        projection: ortho ? "orthographic" : "perspective",
        ...(ortho
          ? { orthoScale: cam.orthoScale }
          : { fovY: (sceneCameraFovY(cam, aspect) * 180) / Math.PI }),
        near: cam.clipStart,
        far: cam.clipEnd,
      };
    }
    const { eye } = this.orbitEye();
    const ortho = this.projection === "orthographic";
    return {
      position: yupToZup(eye),
      target: yupToZup(this.target),
      projection: this.projection,
      ...(ortho
        ? { orthoScale: this.distance * this.orthoRatio }
        : { fovY: (this.fovY * 180) / Math.PI }),
      near: this.near,
      far: this.far,
    };
  }

  setCameraPreset(preset: CameraPreset): void {
    this.activeSceneCamera = null;
    this.frameBounds(false);
    switch (preset) {
      case "front":
        this.yaw = 0;
        this.pitch = 0.01;
        break;
      case "right":
        this.yaw = Math.PI * 0.5;
        this.pitch = 0.01;
        break;
      case "top":
        this.yaw = 0;
        this.pitch = Math.PI * 0.495;
        break;
      case "iso":
      case "orbit":
        this.yaw = 0.78;
        this.pitch = 0.42;
        break;
    }
    this.dirty = true;
  }

  setSceneCamera(cameraIndex: number | null): void {
    if (cameraIndex !== null && cameraIndex >= 0 && cameraIndex < this.cameras.length) {
      this.activeSceneCamera = cameraIndex;
    } else {
      this.activeSceneCamera = null;
    }
    this.dirty = true;
  }

  /** Frames the visible objects (the whole scene when none are hidden). */
  frameBounds(resetAngles = true): void {
    const bounds = this.visibleBounds();
    this.frameAabb(bounds, 0.15);
    if (bounds) {
      const { min, max } = bounds;
      const radius = Math.max(Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 0.5, 0.35);
      this.near = Math.max(radius * 0.005, 0.01);
      this.far = Math.max(radius * 80, 200);
    }
    if (resetAngles) {
      this.yaw = 0.78;
      this.pitch = 0.42;
    }
  }

  private frameAabb(bounds: Aabb | null, padding: number): void {
    this.activeSceneCamera = null;
    if (!bounds) {
      this.target = [0, 0.5, 0];
      this.distance = 5.0;
    } else {
      const { min, max } = bounds;
      this.target = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
      const radius = Math.max(Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 0.5, 0.35);
      const aspect = this.canvas.width / Math.max(this.canvas.height, 1);
      // Fit the narrower of the vertical and horizontal fields of view.
      const half = Math.min(this.fovY * 0.5, Math.atan(Math.tan(this.fovY * 0.5) * aspect));
      this.distance = Math.max((radius / Math.sin(half)) * (1 + padding), 1.2);
      this.orthoRatio = (2 * radius * (1 + padding) * Math.max(1, aspect)) / this.distance;
    }
    this.dirty = true;
  }

  /** Bounds of the visible draw calls (Y-up), cached until visibility or transforms change. */
  private visibleBounds(): Aabb | null {
    if (this.visibleBoundsCache === undefined) {
      this.visibleBoundsCache = this.boundsOf((dc) => dc.visible);
    }
    return this.visibleBoundsCache;
  }

  /** World AABB (Y-up) of the matching draw calls' transformed local boxes. */
  private boundsOf(keep: (dc: GpuDrawCall) => boolean): Aabb | null {
    const min: Vec3 = [Infinity, Infinity, Infinity];
    const max: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (const dc of this.drawCalls) {
      if (!keep(dc)) continue;
      const m = dc.matrixWorld;
      for (let c = 0; c < 8; c++) {
        const x = dc.localMin[0] + (c & 1 ? dc.localSize[0] : 0);
        const y = dc.localMin[1] + (c & 2 ? dc.localSize[1] : 0);
        const z = dc.localMin[2] + (c & 4 ? dc.localSize[2] : 0);
        for (let i = 0; i < 3; i++) {
          const v = m[i] * x + m[4 + i] * y + m[8 + i] * z + m[12 + i];
          if (v < min[i]) min[i] = v;
          if (v > max[i]) max[i] = v;
        }
      }
    }
    return min[0] <= max[0] ? { min, max } : null;
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.dirty = true;
    }
  }

  setToneMapping(mode: ToneMappingMode): void {
    this.toneMapping = mode;
    this.dirty = true;
  }

  setBloomEnabled(enabled: boolean): void {
    this.bloomEnabled = enabled;
    this.dirty = true;
  }

  setGridVisible(visible: boolean): void {
    this.gridVisible = visible;
    this.dirty = true;
  }

  getPostSettings(): { toneMapping: ToneMappingMode; bloomEnabled: boolean } {
    return { toneMapping: this.toneMapping, bloomEnabled: this.bloomEnabled };
  }

  private disposePostFbos(): void {
    const gl = this.gl;
    if (this.hdrFbo) gl.deleteFramebuffer(this.hdrFbo);
    if (this.hdrColorTex) gl.deleteTexture(this.hdrColorTex);
    if (this.hdrDepthRbo) gl.deleteRenderbuffer(this.hdrDepthRbo);
    this.hdrFbo = null;
    this.hdrColorTex = null;
    this.hdrDepthRbo = null;
    for (let i = 0; i < 2; i++) {
      if (this.bloomFbos[i]) gl.deleteFramebuffer(this.bloomFbos[i]);
      if (this.bloomTexs[i]) gl.deleteTexture(this.bloomTexs[i]);
      this.bloomFbos[i] = null;
      this.bloomTexs[i] = null;
    }
    this.postW = 0;
    this.postH = 0;
  }

  private ensurePostFbos(): boolean {
    if (!this.hasHdrFboSupport) return false;
    const w = this.canvas.width;
    const h = this.canvas.height;
    if (w <= 0 || h <= 0) return false;
    if (this.hdrFbo && this.postW === w && this.postH === h) return true;

    this.disposePostFbos();
    const gl = this.gl;

    const makeHdrTex = (tw: number, th: number): WebGLTexture | null => {
      const t = gl.createTexture();
      if (!t) return null;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, tw, th, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return t;
    };

    const hdrTex = makeHdrTex(w, h);
    const hdrFbo = gl.createFramebuffer();
    const depthRbo = gl.createRenderbuffer();
    if (!hdrTex || !hdrFbo || !depthRbo) {
      this.disposePostFbos();
      return false;
    }
    gl.bindRenderbuffer(gl.RENDERBUFFER, depthRbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, hdrFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, hdrTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRbo);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.disposePostFbos();
      return false;
    }
    this.hdrFbo = hdrFbo;
    this.hdrColorTex = hdrTex;
    this.hdrDepthRbo = depthRbo;

    const bw = Math.max(1, w >> 2);
    const bh = Math.max(1, h >> 2);
    for (let i = 0; i < 2; i++) {
      const bt = makeHdrTex(bw, bh);
      const bf = gl.createFramebuffer();
      if (!bt || !bf) continue;
      gl.bindFramebuffer(gl.FRAMEBUFFER, bf);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, bt, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) {
        this.bloomFbos[i] = bf;
        this.bloomTexs[i] = bt;
      } else {
        gl.deleteFramebuffer(bf);
        gl.deleteTexture(bt);
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
    this.postW = w;
    this.postH = h;
    return true;
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.clearGpuScene();
    this.disposePostFbos();
    const gl = this.gl;
    if (this.gridVao) gl.deleteVertexArray(this.gridVao);
    if (this.gridVbo) gl.deleteBuffer(this.gridVbo);
    for (let i = 0; i < 2; i++) {
      if (this.shadowFbos[i]) gl.deleteFramebuffer(this.shadowFbos[i]);
      if (this.shadowTexs[i]) gl.deleteTexture(this.shadowTexs[i]);
    }
    gl.deleteProgram(this.clayProg.program);
    gl.deleteProgram(this.pbrProg.program);
    gl.deleteProgram(this.shadowProg.program);
    gl.deleteProgram(this.skyProg.program);
    gl.deleteProgram(this.bloomExtractProg.program);
    gl.deleteProgram(this.bloomBlurProg.program);
    gl.deleteProgram(this.postProg.program);
    gl.deleteProgram(this.silhouetteProg.program);
    gl.deleteProgram(this.wireProg.program);
    gl.deleteProgram(this.gridProg.program);
    gl.deleteProgram(this.pickProg.program);
    gl.deleteBuffer(this.instanceVbo);
    if (this.pickFbo) gl.deleteFramebuffer(this.pickFbo);
    for (const rb of this.pickRbos) gl.deleteRenderbuffer(rb);
    if (this.whiteTex) gl.deleteTexture(this.whiteTex);
    // Free the context now rather than at GC: browsers cap live WebGL contexts (~16).
    gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  private initShadowMap(): void {
    const gl = this.gl;
    for (let slot = 0; slot < 2; slot++) {
      const tex = gl.createTexture();
      const fbo = gl.createFramebuffer();
      if (!tex || !fbo) continue;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.DEPTH_COMPONENT24,
        SHADOW_SIZE,
        SHADOW_SIZE,
        0,
        gl.DEPTH_COMPONENT,
        gl.UNSIGNED_INT,
        null
      );
      // Compare mode + LINEAR: each lookup is a bilinear-filtered depth test (hardware PCF).
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, tex, 0);
      gl.drawBuffers([gl.NONE]);
      gl.readBuffer(gl.NONE);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) {
        this.shadowFbos[slot] = fbo;
        this.shadowTexs[slot] = tex;
      } else {
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(tex);
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private uploadGeometry(
    pos: Float32Array,
    norm: Float32Array,
    uv: Float32Array,
    color: Float32Array | null,
    joints: Float32Array | null,
    weights: Float32Array | null,
    idx: Uint32Array,
    wireIdx: Uint32Array
  ): GpuGeometry {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);

    const vboPos = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
    gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const vboNorm = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vboNorm);
    gl.bufferData(gl.ARRAY_BUFFER, norm, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const vboUv = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vboUv);
    gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

    let vboJoints: WebGLBuffer | null = null;
    let vboWeights: WebGLBuffer | null = null;
    if (joints && weights) {
      vboJoints = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vboJoints);
      gl.bufferData(gl.ARRAY_BUFFER, joints, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);

      vboWeights = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vboWeights);
      gl.bufferData(gl.ARRAY_BUFFER, weights, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(3);
      gl.disableVertexAttribArray(4);
      gl.vertexAttrib4f(3, 0, 0, 0, 0);
      gl.vertexAttrib4f(4, 1, 0, 0, 0);
    }

    let vboColor: WebGLBuffer | null = null;
    if (color) {
      vboColor = gl.createBuffer()!;
      gl.bindBuffer(gl.ARRAY_BUFFER, vboColor);
      gl.bufferData(gl.ARRAY_BUFFER, color, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(5);
      gl.vertexAttribPointer(5, 4, gl.FLOAT, false, 0, 0);
    } else {
      gl.disableVertexAttribArray(5);
      gl.vertexAttrib4f(5, 1, 1, 1, 1);
    }

    const eboTri = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboTri);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    this.enableInstanceAttribs();

    gl.bindVertexArray(null);

    // Separate lightweight VAO for polygon-boundary wireframe lines
    const wireVao = gl.createVertexArray()!;
    gl.bindVertexArray(wireVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vboPos);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    if (vboJoints && vboWeights) {
      gl.bindBuffer(gl.ARRAY_BUFFER, vboJoints);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, vboWeights);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 0, 0);
    }
    const eboWire = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboWire);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, wireIdx, gl.STATIC_DRAW);
    this.enableInstanceAttribs();
    gl.bindVertexArray(null);

    return {
      id: this.nextGeomId++,
      vao,
      wireVao,
      vboPos,
      vboNorm,
      vboUv,
      vboColor,
      vboJoints,
      vboWeights,
      eboTri,
      eboWire,
      idxCount: idx.length,
      wireIdxCount: wireIdx.length,
    };
  }

  /** Enables the per-instance attributes (locations 6-12) on the bound VAO. */
  private enableInstanceAttribs(): void {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceVbo);
    for (let i = 0; i < 7; i++) {
      gl.enableVertexAttribArray(6 + i);
      gl.vertexAttribDivisor(6 + i, 1);
      gl.vertexAttribPointer(6 + i, 4, gl.FLOAT, false, INSTANCE_BYTES, i * 16);
    }
  }

  private clearGpuScene(): void {
    const gl = this.gl;
    this.visibleBoundsCache = undefined;
    for (const g of new Set(this.drawCalls.map((dc) => dc.geom))) {
      gl.deleteVertexArray(g.vao);
      gl.deleteVertexArray(g.wireVao);
      gl.deleteBuffer(g.vboPos);
      gl.deleteBuffer(g.vboNorm);
      gl.deleteBuffer(g.vboUv);
      if (g.vboColor) gl.deleteBuffer(g.vboColor);
      if (g.vboJoints) gl.deleteBuffer(g.vboJoints);
      if (g.vboWeights) gl.deleteBuffer(g.vboWeights);
      gl.deleteBuffer(g.eboTri);
      gl.deleteBuffer(g.eboWire);
    }
    this.drawCalls = [];
    for (const tex of this.textures.values()) {
      gl.deleteTexture(tex);
    }
    this.textures.clear();
    this.hdrTextureMaxMip.clear();
    this.loadingTextures.clear();
    this.texturesRequested = false;
    this.sceneGen++;
    // Generated shader-graph programs are per file; don't let them pile up across loads.
    for (const p of this.graphProgs.values()) {
      if (p) gl.deleteProgram(p.program);
    }
    this.graphProgs.clear();
  }

  /** Sets an optional external asset resolver hook for unpacked texture paths. */
  setAssetResolver(
    resolver: ((filepath: string) => Promise<Blob | ArrayBuffer | Uint8Array | string | null>) | null
  ): void {
    if (resolver === this.assetResolver) return;
    this.assetResolver = resolver;
    if (resolver && this.session && this.shading === "material") {
      this.texturesRequested = false;
      this.ensureTexturesLoaded();
    }
  }

  /**
   * Lazily decodes images: packed slices from the session or baked GLB, else unpacked paths via
   * `assetResolver`. LDR goes through `createImageBitmap`; Radiance `.hdr` through the
   * clean-room half-float mip pyramid.
   */
  private ensureTexturesLoaded(): void {
    if (this.texturesRequested) return;
    this.texturesRequested = true;

    const needed = new Set<number>();
    if (this.world && this.world.envTexture !== null) {
      needed.add(this.world.envTexture);
    }
    for (const m of this.materials) {
      if (m.baseColorTexture !== null) needed.add(m.baseColorTexture);
      if (m.metallicTexture !== null) needed.add(m.metallicTexture);
      if (m.roughnessTexture !== null) needed.add(m.roughnessTexture);
      if (m.normalTexture !== null) needed.add(m.normalTexture);
      if (m.emissiveTexture !== null) needed.add(m.emissiveTexture);
      if (m.shaderGraph) {
        for (const tid of m.shaderGraph.textures) {
          needed.add(tid);
        }
      }
    }

    const gen = this.sceneGen;
    for (const id of needed) {
      if (this.textures.has(id) || this.loadingTextures.has(id)) continue;

      const meta = this.session?.manifest.packedImages[id];
      const packed = this.session
        ? this.session.getPackedImageBlob(id)
        : this.glbImageBlobs?.[id] ?? null;
      let source: Promise<Blob | null> | null = null;
      if (packed && packed.size > 0) {
        source = Promise.resolve(packed);
      } else if (this.assetResolver && meta?.filepath) {
        source = resolveAsset(this.assetResolver, meta.filepath);
      }
      if (!source) continue;

      const isHdr = meta?.mimeType === "image/vnd.radiance";
      this.loadingTextures.add(id);
      source
        .then((blob) => (blob ? decodeImage(blob, isHdr) : null))
        .then((img) => {
          if (!img) return;
          if (this.disposed || gen !== this.sceneGen) {
            // Finished after the scene changed: never upload into the new file's slot.
            if (!Array.isArray(img)) img.close();
            return;
          }
          this.uploadTexture(id, img);
        })
        .catch(() => {
          // Gracefully ignore unsupported image formats
        })
        .finally(() => {
          if (gen === this.sceneGen) this.loadingTextures.delete(id);
        });
    }
  }

  private uploadTexture(id: number, img: ImageBitmap | HalfFloatMipLevel[]): void {
    const gl = this.gl;
    const tex = gl.createTexture();
    if (!tex) {
      if (!Array.isArray(img)) img.close();
      return;
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (Array.isArray(img)) {
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      for (let lvl = 0; lvl < img.length; lvl++) {
        const m = img[lvl];
        gl.texImage2D(gl.TEXTURE_2D, lvl, gl.RGBA16F, m.width, m.height, 0, gl.RGBA, gl.HALF_FLOAT, m.data);
      }
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, img.length - 1);
      this.hdrTextureMaxMip.set(id, Math.max(img.length - 1, 1));
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      img.close();
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    this.textures.set(id, tex);
    this.dirty = true;
  }

  private buildGrid(step: number, halfCount: number): void {
    const gl = this.gl;
    if (this.gridVao) gl.deleteVertexArray(this.gridVao);
    if (this.gridVbo) gl.deleteBuffer(this.gridVbo);

    const data: number[] = [];
    const extent = step * halfCount;
    const pushLine = (
      x1: number,
      z1: number,
      x2: number,
      z2: number,
      r: number,
      g: number,
      b: number,
      a: number
    ) => {
      data.push(x1, 0, z1, r, g, b, a, x2, 0, z2, r, g, b, a);
    };

    for (let i = -halfCount; i <= halfCount; i++) {
      const p = i * step;
      if (i === 0) {
        // Red X axis, Green Z axis (Blender-inspired viewport floor axes)
        pushLine(-extent, 0, extent, 0, 0.78, 0.28, 0.28, 0.65);
        pushLine(0, -extent, 0, extent, 0.34, 0.68, 0.32, 0.65);
      } else {
        const major = i % 5 === 0;
        const c = major ? 0.34 : 0.24;
        const a = major ? 0.42 : 0.24;
        pushLine(-extent, p, extent, p, c, c, c + 0.02, a);
        pushLine(p, -extent, p, extent, c, c, c + 0.02, a);
      }
    }

    this.gridFadeRadius = extent * 0.95;
    this.gridVertCount = data.length / 7;

    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);

    this.gridVao = vao;
    this.gridVbo = vbo;
  }

  private rebuildGridForBounds(): void {
    if (!this.sceneBounds) {
      this.buildGrid(1.0, 20);
      return;
    }
    const dx = this.sceneBounds.max[0] - this.sceneBounds.min[0];
    const dz = this.sceneBounds.max[2] - this.sceneBounds.min[2];
    const span = Math.max(dx, dz, 2.0);
    const step = Math.pow(10, Math.floor(Math.log10(span / 4)));
    this.buildGrid(Math.max(step, 0.25), 20);
  }

  private computeViewProj(): {
    view: Float32Array;
    proj: Float32Array;
    eye: Vec3;
  } {
    const aspect = this.canvas.width / Math.max(this.canvas.height, 1);

    if (this.activeSceneCamera !== null && this.cameras[this.activeSceneCamera]) {
      const cam = this.cameras[this.activeSceneCamera];
      const view = mat4InvertRigidOrAffine(cam.matrixWorld);
      const eye: Vec3 = [cam.matrixWorld[12], cam.matrixWorld[13], cam.matrixWorld[14]];
      let proj: Float32Array;
      if (cam.projection === "orthographic") {
        const halfW = cam.orthoScale * 0.5;
        const halfH = halfW / Math.max(aspect, 1e-4);
        proj = mat4Ortho(-halfW, halfW, -halfH, halfH, cam.clipStart, cam.clipEnd);
      } else {
        proj = mat4Perspective(sceneCameraFovY(cam, aspect), aspect, cam.clipStart, cam.clipEnd);
      }
      return { view, proj, eye };
    }

    const { eye } = this.orbitEye();
    const view = mat4LookAt(eye, this.target, [0, 1, 0]);
    let proj: Float32Array;
    if (this.projection === "orthographic") {
      const halfW = this.distance * this.orthoRatio * 0.5;
      const halfH = halfW / Math.max(aspect, 1e-4);
      proj = mat4Ortho(-halfW, halfW, -halfH, halfH, this.near, this.far);
    } else {
      proj = mat4Perspective(this.fovY, aspect, this.near, this.far);
    }
    return { view, proj, eye };
  }

  private orbitEye(): { eye: Vec3 } {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const eye: Vec3 = [
      this.target[0] + this.distance * cp * sy,
      this.target[1] + this.distance * sp,
      this.target[2] + this.distance * cp * cy,
    ];
    return { eye };
  }

  private renderShadowMap(): void {
    this.shadowLightIdxs = [-1, -1];
    if (this.drawCalls.length === 0) return;
    const gl = this.gl;

    let cx = 0, cy = 0.5, cz = 0, radius = 4.0;
    const bounds = this.visibleBounds();
    if (bounds) {
      const { min, max } = bounds;
      cx = (min[0] + max[0]) * 0.5;
      cy = (min[1] + max[1]) * 0.5;
      cz = (min[2] + max[2]) * 0.5;
      radius = Math.max(
        Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) * 0.6,
        1.5
      );
    }

    // Pick up to 2 shadow-casting lights (prioritize Sun & Spot, then Point/Area, else studio key)
    const count = Math.min(this.lights.length, 4);
    const chosen: Array<{ lightIdx: number; mat: Float32Array; texel?: number; depthRange?: number }> = [];
    const box = bounds ?? { min: [-4, -3.5, -4], max: [4, 4.5, 4] };
    // Skinning and shape keys move vertices outside their rest-pose boxes: leave room for that.
    const slack = this.drawCalls.some((dc) => dc.visible && (dc.skinArmatureObjectIndex !== null || dc.morphTargets))
      ? 0.25
      : 0;
    if (count === 0) {
      chosen.push({ lightIdx: -2, ...fitOrthoLight([0.52, 0.78, 0.45], box, slack) });
    } else {
      for (let i = 0; i < count && chosen.length < 2; i++) {
        const l = this.lights[i];
        const m = l.matrixWorld;
        if (l.kind === "sun") {
          chosen.push({ lightIdx: i, ...fitOrthoLight([m[8], m[9], m[10]], box, slack) });
        } else if (l.kind === "spot") {
          const eye: Vec3 = [m[12], m[13], m[14]];
          const fwd: Vec3 = [-m[8], -m[9], -m[10]];
          const flen = Math.hypot(fwd[0], fwd[1], fwd[2]) || 1;
          const target: Vec3 = [eye[0] + fwd[0] / flen, eye[1] + fwd[1] / flen, eye[2] + fwd[2] / flen];
          const up: Vec3 = Math.abs(fwd[1] / flen) > 0.96 ? [0, 0, 1] : [0, 1, 0];
          const lView = mat4LookAt(eye, target, up);
          const fov = Math.min(Math.max(l.spotSizeRad, 0.2), 2.5);
          const far = Math.max(Math.hypot(eye[0] - cx, eye[1] - cy, eye[2] - cz) + radius * 2.5, 10.0);
          const lProj = mat4Perspective(fov, 1.0, 0.2, far);
          chosen.push({ lightIdx: i, mat: mat4Mul(lProj, lView) });
        } else {
          // Point / Area light: perspective frustum aimed at scene center
          const eye: Vec3 = [m[12], m[13], m[14]];
          const dist = Math.hypot(cx - eye[0], cy - eye[1], cz - eye[2]);
          if (dist > 0.2) {
            const dy = (cy - eye[1]) / dist;
            const up: Vec3 = Math.abs(dy) > 0.96 ? [0, 0, 1] : [0, 1, 0];
            const lView = mat4LookAt(eye, [cx, cy, cz], up);
            const lProj = mat4Perspective(1.65, 1.0, 0.2, dist + radius * 2.5);
            chosen.push({ lightIdx: i, mat: mat4Mul(lProj, lView) });
          }
        }
      }
    }

    // Casters: materials at least 15% opaque, minus objects ghosted below half opacity. Materials
    // don't matter here, so every object that shares a mesh goes in one instanced draw.
    const casters: DrawItem[] = [];
    for (const dc of this.drawCalls) {
      if (!dc.visible) continue;
      const mat = this.materialOf(dc);
      if (mat.isVolume || mat.alpha < 0.15 || this.opacityOf(dc) < 0.5) continue;
      casters.push({ dc, mat: DEFAULT_MAT, matKey: -1, blend: false });
    }
    const batches = this.uploadBatches(casters.sort(byBatchKey));

    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.shadowProg.program);
    this.setClipUniforms(this.shadowProg);

    for (let slot = 0; slot < chosen.length; slot++) {
      const fbo = this.shadowFbos[slot];
      if (!fbo) continue;
      this.shadowLightIdxs[slot] = chosen[slot].lightIdx;
      this.lightSpaceMats[slot].set(chosen[slot].mat);
      const { texel = 0, depthRange = 1 } = chosen[slot];
      this.shadowParams[slot][0] = texel;
      this.shadowParams[slot][1] = 1 / depthRange;

      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix4fv(this.shadowProg.uniforms["uLightSpaceMat"], false, this.lightSpaceMats[slot]);

      for (const b of batches) {
        this.uploadSkinUniforms(this.shadowProg, b.dc);
        this.drawBatch(b);
      }
    }

    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  private noteCameraChange(view: Float32Array, proj: Float32Array): void {
    const last = this.lastViewProj;
    let changed = false;
    for (let i = 0; i < 16; i++) {
      if (last[i] !== view[i] || last[16 + i] !== proj[i]) changed = true;
      last[i] = view[i];
      last[16 + i] = proj[i];
    }
    const quiet = this.quietCameraChange;
    this.quietCameraChange = false;
    if (changed && !quiet) this.onCameraChange?.();
  }

  /** Synchronously renders a frame (useful right before `canvas.toBlob()` screenshots). */
  renderNow(): void {
    this.render();
  }

  private render(): void {
    const gl = this.gl;
    this.resize();

    const useHdrPost = this.shading === "material" && this.ensurePostFbos();

    this.drawCount = 0;
    if (this.shading === "material") {
      this.renderShadowMap();
    } else {
      this.shadowLightIdxs = [-1, -1];
    }
    const shadowDrawCalls = this.drawCount;
    this.drawCount = 0;

    if (useHdrPost && this.hdrFbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdrFbo);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    if (this.shading === "material" && this.world) {
      const st = Math.min(this.world.strength, 2.5);
      if (useHdrPost) {
        gl.clearColor(
          this.world.color[0] * st * 0.45 + 0.015,
          this.world.color[1] * st * 0.45 + 0.017,
          this.world.color[2] * st * 0.45 + 0.022,
          1.0
        );
      } else {
        const r = Math.min(1, Math.pow(Math.max(this.world.color[0] * st, 0.012), 1 / 2.2));
        const g = Math.min(1, Math.pow(Math.max(this.world.color[1] * st, 0.013), 1 / 2.2));
        const b = Math.min(1, Math.pow(Math.max(this.world.color[2] * st, 0.016), 1 / 2.2));
        gl.clearColor(r * 0.55 + 0.06, g * 0.55 + 0.065, b * 0.55 + 0.075, 1.0);
      }
    } else {
      gl.clearColor(0.145, 0.153, 0.169, 1.0);
    }
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const { view, proj, eye } = this.computeViewProj();

    // 0. Render Equirectangular HDRI Skybox or Procedural Nishita Sky Dome backdrop
    const envId = this.world?.envTexture ?? null;
    const envTex = envId !== null ? this.textures.get(envId) ?? null : null;
    if (this.shading === "material" && (envTex || this.world?.hasSky)) {
      const vp = mat4Mul(proj, view);
      const invVp = mat4InvertRigidOrAffine(vp);
      const el = this.world?.sunElevation ?? 0.45;
      const rot = this.world?.sunRotation ?? 0.5;
      const sunDir: [number, number, number] = [
        Math.cos(el) * Math.sin(rot),
        Math.sin(el),
        Math.cos(el) * Math.cos(rot),
      ];
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.useProgram(this.skyProg.program);
      gl.uniformMatrix4fv(this.skyProg.uniforms["uInvViewProj"], false, invVp);
      gl.uniform3fv(this.skyProg.uniforms["uCameraPos"], eye);
      gl.uniform3fv(this.skyProg.uniforms["uSunDir"], sunDir);
      gl.uniform1f(this.skyProg.uniforms["uStrength"], this.world?.strength ?? 1.0);
      gl.uniform1i(this.skyProg.uniforms["uHasEnvMap"], envTex ? 1 : 0);
      gl.uniform1i(
        this.skyProg.uniforms["uEnvIsHdr"],
        envId !== null && this.hdrTextureMaxMip.has(envId) ? 1 : 0
      );
      if (envTex) {
        gl.activeTexture(gl.TEXTURE7);
        gl.bindTexture(gl.TEXTURE_2D, envTex);
        gl.uniform1i(this.skyProg.uniforms["uEnvMap"], 7);
      }
      gl.uniform1i(this.skyProg.uniforms["uOutputLinear"], useHdrPost ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.depthMask(true);
    }

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);

    // 1. Render scene meshes according to active shading mode
    if (this.shading === "wireframe") {
      this.renderWireframe(view, proj);
    } else if (this.shading === "clay") {
      this.renderClay(view, proj, eye);
    } else {
      this.renderPbr(view, proj, eye, useHdrPost);
    }

    this.stats = { drawCalls: this.drawCount, shadowDrawCalls };
    // After the passes: a handler may call pick(), which rebinds the framebuffer and viewport.
    this.noteCameraChange(view, proj);

    // 2. Render transparent ground grid
    if (this.gridVisible && this.gridVao) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(this.gridProg.program);
      gl.uniformMatrix4fv(this.gridProg.uniforms["uView"], false, view);
      gl.uniformMatrix4fv(this.gridProg.uniforms["uProj"], false, proj);
      gl.uniform3fv(this.gridProg.uniforms["uCameraPos"], eye);
      gl.uniform1f(this.gridProg.uniforms["uGridFadeRadius"], this.gridFadeRadius);
      gl.bindVertexArray(this.gridVao);
      gl.drawArrays(gl.LINES, 0, this.gridVertCount);
      gl.bindVertexArray(null);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 3. HDR Post-Processing: Quarter-res Separable Bloom + AgX/ACES/Filmic Tone Mapping
    if (useHdrPost && this.hdrColorTex) {
      const bw = Math.max(1, this.canvas.width >> 2);
      const bh = Math.max(1, this.canvas.height >> 2);
      const hasBloom = Boolean(
        this.bloomEnabled && this.bloomFbos[0] && this.bloomFbos[1] && this.bloomTexs[0] && this.bloomTexs[1]
      );

      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.BLEND);

      if (hasBloom) {
        // Extract bright HDR pixels
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFbos[0]);
        gl.viewport(0, 0, bw, bh);
        gl.useProgram(this.bloomExtractProg.program);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.hdrColorTex);
        gl.uniform1i(this.bloomExtractProg.uniforms["uSceneTex"], 0);
        gl.uniform1f(this.bloomExtractProg.uniforms["uThreshold"], 1.05);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // Separable Gaussian blur (2 iterations: H -> V -> H -> V for smooth halo)
        gl.useProgram(this.bloomBlurProg.program);
        for (let pass = 0; pass < 2; pass++) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFbos[1]);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this.bloomTexs[0]);
          gl.uniform1i(this.bloomBlurProg.uniforms["uTex"], 0);
          gl.uniform2f(this.bloomBlurProg.uniforms["uDir"], 1.0, 0.0);
          gl.drawArrays(gl.TRIANGLES, 0, 3);

          gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFbos[0]);
          gl.activeTexture(gl.TEXTURE0);
          gl.bindTexture(gl.TEXTURE_2D, this.bloomTexs[1]);
          gl.uniform1i(this.bloomBlurProg.uniforms["uTex"], 0);
          gl.uniform2f(this.bloomBlurProg.uniforms["uDir"], 0.0, 1.0);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
      }

      // Composite HDR scene + bloom + tone mapping to default canvas framebuffer
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.useProgram(this.postProg.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.hdrColorTex);
      gl.uniform1i(this.postProg.uniforms["uSceneTex"], 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, hasBloom ? this.bloomTexs[0] : this.hdrColorTex);
      gl.uniform1i(this.postProg.uniforms["uBloomTex"], 1);
      gl.uniform1f(this.postProg.uniforms["uBloomIntensity"], hasBloom ? 0.42 : 0.0);
      gl.uniform1f(this.postProg.uniforms["uExposure"], this.world?.exposure ?? 0.0);
      const tmIdx =
        this.toneMapping === "agx"
          ? 0
          : this.toneMapping === "aces"
            ? 1
            : this.toneMapping === "filmic"
              ? 2
              : 3;
      gl.uniform1i(this.postProg.uniforms["uToneMap"], tmIdx);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      // Unbind FBO color textures from sampler units so the next frame's HDR FBO
      // pass cannot hit a WebGL2 framebuffer-texture feedback loop on unit 0/1.
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.depthMask(true);
      gl.enable(gl.DEPTH_TEST);
    }
  }

  private getGraphProgram(mat: MaterialData): ProgramBundle {
    const g = mat.shaderGraph;
    if (!g || !g.glsl) return this.pbrProg;
    const key = `${g.textures.length}:${g.glsl}`;
    if (this.graphProgs.has(key)) {
      return this.graphProgs.get(key) ?? this.pbrProg;
    }
    const fragSrc = buildGraphPbrFragmentShader(g.glsl, g.textures.length);
    const uniformNames = [...PBR_UNIFORMS];
    for (let i = 0; i < g.textures.length; i++) {
      uniformNames.push(`uGTex${i}`);
    }
    try {
      const bundle = compileProgram(this.gl, MESH_VERT, fragSrc, uniformNames);
      this.graphProgs.set(key, bundle);
      return bundle;
    } catch {
      // Safe fallback to standard PBR if a GPU driver rejects a generated shader
      this.graphProgs.set(key, null);
      return this.pbrProg;
    }
  }

  private uploadSkinUniforms(prog: ProgramBundle, dc: GpuDrawCall): void {
    const gl = this.gl;
    if (dc.bonePalette && dc.geom.vboJoints && dc.geom.vboWeights) {
      gl.uniform1i(prog.uniforms["uSkinned"], dc.preserveVolume ? 2 : 1);
      gl.uniformMatrix4fv(prog.uniforms["uBoneMatrices"], false, dc.bonePalette);
    } else {
      gl.uniform1i(prog.uniforms["uSkinned"], 0);
    }
  }

  private materialOf(dc: GpuDrawCall): MaterialData {
    return (dc.materialIndex !== null && this.materials[dc.materialIndex]) || DEFAULT_MAT;
  }

  private opacityOf(dc: GpuDrawCall): number {
    return this.styles.get(dc.objectIndex)?.opacity ?? 1;
  }

  /** Whether the material itself draws blended (glass, alpha, volumes), styles aside. */
  private static materialBlended(mat: MaterialData): boolean {
    return (
      Boolean(mat.isTransparent) ||
      Boolean(mat.isVolume) ||
      mat.alpha < 0.999 ||
      (mat.transmission ?? 0) > 0.01
    );
  }

  /**
   * How opaque an object looks in the current shading: style opacity, and in material shading
   * also material alpha and glass transmission (volumes count as fully see-through).
   */
  private seeThroughAlpha(dc: GpuDrawCall): number {
    const opacity = this.opacityOf(dc);
    if (this.shading !== "material") return opacity;
    const mat = this.materialOf(dc);
    return mat.isVolume ? 0 : mat.alpha * (1 - (mat.transmission ?? 0)) * opacity;
  }

  /** Visible draw calls: opaque ones grouped for instancing, then blended ones back to front. */
  private sortedItems(
    eye: Vec3,
    matOf: (dc: GpuDrawCall) => MaterialData,
    isBlended: (dc: GpuDrawCall, mat: MaterialData) => boolean
  ): DrawItem[] {
    const opaque: DrawItem[] = [];
    const blended: Array<DrawItem & { dist2: number }> = [];
    for (const dc of this.drawCalls) {
      if (!dc.visible) continue;
      const mat = matOf(dc);
      const matKey = mat === DEFAULT_MAT ? -1 : dc.materialIndex ?? -1;
      if (isBlended(dc, mat)) {
        const d = [0, 1, 2].map((i) => dc.worldCenter[i] - eye[i]);
        blended.push({ dc, mat, matKey, blend: true, dist2: d[0] * d[0] + d[1] * d[1] + d[2] * d[2] });
      } else {
        opaque.push({ dc, mat, matKey, blend: false });
      }
    }
    opaque.sort(byBatchKey);
    blended.sort((a, b) => b.dist2 - a.dist2);
    return [...opaque, ...blended];
  }

  /**
   * Writes the items' instance data, in order, to the instance buffer and merges runs of items
   * that can share one instanced draw (same geometry, material, winding and blending; skinned
   * meshes draw alone because their bones are uniforms).
   */
  private uploadBatches(items: DrawItem[]): DrawBatch[] {
    const gl = this.gl;
    const need = items.length * INSTANCE_FLOATS;
    if (this.instanceData.length < need) {
      this.instanceData = new Float32Array(Math.max(need, this.instanceData.length * 2));
    }
    const data = this.instanceData;
    const batches: DrawBatch[] = [];
    let last: DrawBatch | undefined;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const dc = it.dc;
      const st = this.styles.get(dc.objectIndex);
      const o = i * INSTANCE_FLOATS;
      data.set(dc.matrixWorld, o);
      const c = st?.color;
      const h = st?.highlight;
      data[o + 16] = c ? c[0] : 0;
      data[o + 17] = c ? c[1] : 0;
      data[o + 18] = c ? c[2] : 0;
      data[o + 19] = c ? 1 : 0;
      data[o + 20] = st?.opacity ?? 1;
      data[o + 21] = dc.id + 1;
      data[o + 22] = this.fillsCut(dc) ? 1 : 0;
      data[o + 23] = 0;
      data[o + 24] = h ? h[0] : 0;
      data[o + 25] = h ? h[1] : 0;
      data[o + 26] = h ? h[2] : 0;
      data[o + 27] = h ? 1 : 0;
      if (
        last &&
        last.dc.geom === dc.geom &&
        last.mat === it.mat &&
        last.blend === it.blend &&
        last.dc.negativeScale === dc.negativeScale &&
        last.dc.skinArmatureObjectIndex === null &&
        dc.skinArmatureObjectIndex === null
      ) {
        last.count++;
      } else {
        last = { ...it, first: i, count: 1 };
        batches.push(last);
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, data.subarray(0, need), gl.DYNAMIC_DRAW);
    return batches;
  }

  /** One instanced draw of a batch, with the current program and uniforms. */
  private drawBatch(b: DrawBatch, wire = false): void {
    const gl = this.gl;
    const g = b.dc.geom;
    const count = wire ? g.wireIdxCount : g.idxCount;
    if (count === 0) return;
    gl.bindVertexArray(wire ? g.wireVao : g.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.instanceVbo);
    for (let i = 0; i < 7; i++) {
      gl.vertexAttribPointer(6 + i, 4, gl.FLOAT, false, INSTANCE_BYTES, b.first * INSTANCE_BYTES + i * 16);
    }
    gl.drawElementsInstanced(wire ? gl.LINES : gl.TRIANGLES, count, gl.UNSIGNED_INT, 0, b.count);
    this.drawCount++;
  }

  private setBlend(on: boolean): void {
    const gl = this.gl;
    if (on) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    } else {
      gl.disable(gl.BLEND);
    }
    gl.depthMask(!on);
  }

  /**
   * Sets per-object styles, keyed by index into `manifest.objects`; `null` restores the file's
   * look. Colours are sRGB in 0..1. One redraw however many entries.
   */
  setObjectStyles(entries: Iterable<readonly [number, ObjectStyle | null]>): void {
    for (const [index, style] of entries) {
      const opacity =
        typeof style?.opacity === "number" && Number.isFinite(style.opacity)
          ? Math.min(Math.max(style.opacity, 0), 1)
          : 1;
      const color = linearColor(style?.color);
      const highlight = linearColor(style?.highlight === true ? DEFAULT_HIGHLIGHT : style?.highlight);
      if (!color && !highlight && opacity === 1) this.styles.delete(index);
      else this.styles.set(index, { color, opacity, highlight });
    }
    this.dirty = true;
  }

  clearObjectStyles(): void {
    this.styles.clear();
    this.dirty = true;
  }

  /**
   * Section planes in Blender's Z-up world space, at most 6. A plane keeps the points with
   * dot(normal, p) <= offset (the normal points at the part cut away); with several planes only
   * what all of them keep is drawn. An empty list removes the cut.
   */
  setClipPlanes(planes: readonly ClipPlane[]): void {
    this.clipPlanes = normalizeClipPlanes(planes);
    this.clipCount = planes.length;
    this.dirty = true;
  }

  /** Colour (sRGB, 0..1) for the faces cut by the clip planes, or null to leave cuts hollow. */
  setSectionFill(color: readonly [number, number, number] | null): void {
    this.sectionFill = color ? [color[0], color[1], color[2]] : null;
    this.dirty = true;
  }

  private fillOn(): boolean {
    return this.sectionFill !== null && this.clipCount > 0 && this.shading !== "wireframe";
  }

  /** Whether this object's cut is filled: opaque and not faded, in clay or material shading. */
  private fillsCut(dc: GpuDrawCall): boolean {
    if (!this.fillOn() || this.opacityOf(dc) < 0.999) return false;
    return this.shading !== "material" || !WebGL2Renderer.materialBlended(this.materialOf(dc));
  }

  /**
   * With a filled cut, front faces draw first and back faces (the fill) second, pulled slightly
   * toward the camera: the fill of a wall then beats the slab top it stands on, coplanar with its
   * bottom face. Without a fill both sides draw in one pass, as always.
   */
  private drawFilling(filled: boolean, draw: () => void): void {
    if (!filled) {
      draw();
      return;
    }
    const gl = this.gl;
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    draw();
    gl.cullFace(gl.FRONT);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(-1, -1);
    draw();
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.disable(gl.CULL_FACE);
  }

  private setClipUniforms(prog: ProgramBundle): void {
    const gl = this.gl;
    gl.uniform4fv(prog.uniforms["uClipPlanes"], this.clipPlanes);
    gl.uniform1i(prog.uniforms["uClipCount"], this.clipCount);
    gl.uniform3fv(prog.uniforms["uSectionFill"], this.sectionFill ?? [0, 0, 0]);
  }

  /** Draw calls issued for the last frame: the main pass, and the shadow maps. */
  getRenderStats(): RenderStats {
    return { ...this.stats };
  }

  /**
   * The visible surface under a point in client (CSS) pixels, or `null` for empty space. The
   * scene is drawn into a 1x1 target through a projection zoomed onto that pixel, so the answer
   * matches the picture (skinning, shape keys, instancing). Objects less opaque than
   * `pickThrough` are skipped.
   */
  pick(clientX: number, clientY: number, options: PickOptions = {}): PickResult | null {
    if (this.contextLost || this.drawCalls.length === 0 || !this.ensurePickFbo()) return null;
    const gl = this.gl;
    this.resize();
    const rect = this.canvas.getBoundingClientRect();
    const W = this.canvas.width;
    const H = this.canvas.height;
    const px = ((clientX - rect.left) / Math.max(rect.width, 1)) * W;
    const py = ((clientY - rect.top) / Math.max(rect.height, 1)) * H;
    if (!(px >= 0 && px < W && py >= 0 && py < H)) return null;
    const nx = ((Math.floor(px) + 0.5) / W) * 2 - 1;
    const ny = 1 - ((Math.floor(py) + 0.5) / H) * 2;
    const { view, proj, eye } = this.computeViewProj();
    const zoom = new Float32Array([W, 0, 0, 0, 0, H, 0, 0, 0, 0, 1, 0, -W * nx, -H * ny, 0, 1]);

    const through = options.pickThrough ?? 0;
    const items: DrawItem[] = [];
    for (const dc of this.drawCalls) {
      const alpha = this.seeThroughAlpha(dc);
      if (dc.visible && alpha > 0 && !(alpha < through)) {
        items.push({ dc, mat: DEFAULT_MAT, matKey: -1, blend: false });
      }
    }
    const batches = this.uploadBatches(items.sort(byBatchKey));

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
    gl.viewport(0, 0, 1, 1);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    for (let i = 0; i < 3; i++) gl.clearBufferfv(gl.COLOR, i, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.useProgram(this.pickProg.program);
    gl.uniformMatrix4fv(this.pickProg.uniforms["uView"], false, view);
    gl.uniformMatrix4fv(this.pickProg.uniforms["uProj"], false, mat4Mul(zoom, proj));
    gl.uniform3fv(this.pickProg.uniforms["uCameraPos"], eye);
    this.setClipUniforms(this.pickProg);
    const fill = this.fillOn();
    for (const b of batches) {
      gl.frontFace(b.dc.negativeScale ? gl.CW : gl.CCW);
      this.uploadSkinUniforms(this.pickProg, b.dc);
      this.drawFilling(fill, () => this.drawBatch(b));
    }
    const out = new Uint8Array(12);
    for (let i = 0; i < 3; i++) {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, out.subarray(i * 4, i * 4 + 4));
    }
    gl.bindVertexArray(null);
    gl.frontFace(gl.CCW);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const dc = this.drawCalls[(out[0] | (out[1] << 8) | (out[2] << 16)) - 1];
    if (!dc) return null;
    const depth = out[8] / 255 + out[9] / 65025 + out[10] / 16581375 + out[11] / 4228250625;
    // eps 0: proj·view of a huge orthographic view has a tiny determinant but inverts fine.
    const inv = mat4InvertRigidOrAffine(mat4Mul(proj, view), 0);
    const ndc = [nx, ny, depth * 2 - 1, 1];
    const w = [0, 1, 2, 3].map((r) => inv[r] * ndc[0] + inv[4 + r] * ndc[1] + inv[8 + r] * ndc[2] + inv[12 + r]);
    const p: Vec3 = [w[0] / w[3], w[1] / w[3], w[2] / w[3]];
    const n = [4, 5, 6].map((i) => (out[i] / 255) * 2 - 1);
    const nl = Math.hypot(n[0], n[1], n[2]) || 1;
    return {
      objectIndex: dc.objectIndex,
      objectName: this.session?.manifest.objects[dc.objectIndex]?.name ?? dc.objectName,
      drawCallIndex: dc.drawCallIndex,
      point: yupToZup(p),
      normal: yupToZup(n.map((v) => v / nl)),
      distance: Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]),
    };
  }

  /** 1x1 target for `pick`: draw call id, normal and packed depth (RGBA8 each) plus depth. */
  private ensurePickFbo(): boolean {
    if (this.pickFbo) return true;
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    if (!fbo) return false;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    const parts: Array<[number, number]> = [
      [gl.RGBA8, gl.COLOR_ATTACHMENT0],
      [gl.RGBA8, gl.COLOR_ATTACHMENT1],
      [gl.RGBA8, gl.COLOR_ATTACHMENT2],
      [gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT],
    ];
    for (const [format, attachment] of parts) {
      const rb = gl.createRenderbuffer();
      if (!rb) continue;
      gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
      gl.renderbufferStorage(gl.RENDERBUFFER, format, 1, 1);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, attachment, gl.RENDERBUFFER, rb);
      this.pickRbos.push(rb);
    }
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2]);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, null);
    if (ok) {
      this.pickFbo = fbo;
    } else {
      gl.deleteFramebuffer(fbo);
      for (const rb of this.pickRbos) gl.deleteRenderbuffer(rb);
      this.pickRbos = [];
    }
    return ok;
  }

  private renderClay(view: Float32Array, proj: Float32Array, eye: Vec3): void {
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.clayProg.program);
    gl.uniformMatrix4fv(this.clayProg.uniforms["uView"], false, view);
    gl.uniformMatrix4fv(this.clayProg.uniforms["uProj"], false, proj);
    gl.uniform3fv(this.clayProg.uniforms["uCameraPos"], eye);
    gl.uniform3f(this.clayProg.uniforms["uBaseTint"], 0.84, 0.80, 0.76);
    this.setClipUniforms(this.clayProg);
    const fill = this.fillOn();

    const batches = this.uploadBatches(this.sortedItems(eye, () => DEFAULT_MAT, (dc) => this.opacityOf(dc) < 0.999));
    for (const b of batches) {
      this.setBlend(b.blend);
      gl.frontFace(b.dc.negativeScale ? gl.CW : gl.CCW);
      this.uploadSkinUniforms(this.clayProg, b.dc);
      this.drawFilling(fill && !b.blend, () => this.drawBatch(b));
    }
    this.setBlend(false);
    gl.bindVertexArray(null);
    gl.frontFace(gl.CCW);
  }

  private renderPbr(
    view: Float32Array,
    proj: Float32Array,
    eye: Vec3,
    outputLinear: boolean
  ): void {
    const gl = this.gl;
    gl.disable(gl.CULL_FACE);

    const worldColor: [number, number, number] = this.world
      ? [
          Math.min(this.world.color[0] * this.world.strength, 3.0),
          Math.min(this.world.color[1] * this.world.strength, 3.0),
          Math.min(this.world.color[2] * this.world.strength, 3.0),
        ]
      : [0.35, 0.37, 0.42];

    if (this.shadowTexs[0]) {
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTexs[0]);
    }
    if (this.shadowTexs[1]) {
      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTexs[1]);
    }

    const envId = this.world?.envTexture ?? null;
    const envTex = envId !== null ? this.textures.get(envId) ?? null : null;
    const envIsHdr = envId !== null && this.hdrTextureMaxMip.has(envId);
    const envMaxMip = envId !== null ? this.hdrTextureMaxMip.get(envId) ?? 5.0 : 5.0;
    if (envTex) {
      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, envTex);
    }

    // Prepare up to 4 scene lights once per frame (0=point, 1=sun, 2=spot, 3=area)
    const count = Math.min(this.lights.length, 4);
    const posDir = new Float32Array(16);
    const colEnergy = new Float32Array(16);
    const spotDirCos = new Float32Array(16);
    const spotInner = new Float32Array(4);
    for (let i = 0; i < count; i++) {
      const l = this.lights[i];
      const m = l.matrixWorld;
      if (l.kind === "sun") {
        posDir[i * 4] = m[8];
        posDir[i * 4 + 1] = m[9];
        posDir[i * 4 + 2] = m[10];
        posDir[i * 4 + 3] = 1.0;
      } else {
        posDir[i * 4] = m[12];
        posDir[i * 4 + 1] = m[13];
        posDir[i * 4 + 2] = m[14];
        posDir[i * 4 + 3] = l.kind === "spot" ? 2.0 : l.kind === "area" ? 3.0 : 0.0;
      }
      spotDirCos[i * 4] = -m[8];
      spotDirCos[i * 4 + 1] = -m[9];
      spotDirCos[i * 4 + 2] = -m[10];
      const halfCone = Math.min(Math.max(l.spotSizeRad * 0.5, 0.05), 1.55);
      const blend = Math.min(Math.max(l.spotBlend ?? 0.15, 0.01), 0.99);
      spotDirCos[i * 4 + 3] = Math.cos(halfCone);
      spotInner[i] = Math.cos(halfCone * (1.0 - blend));

      colEnergy[i * 4] = l.color[0];
      colEnergy[i * 4 + 1] = l.color[1];
      colEnergy[i * 4 + 2] = l.color[2];
      colEnergy[i * 4 + 3] = l.energy;
    }

    let activeProg: ProgramBundle | null = null;
    const bindTex = (
      prog: ProgramBundle,
      unit: number,
      texId: number | null,
      hasLoc: string,
      samplerLoc: string
    ) => {
      const tex = texId !== null ? this.textures.get(texId) : undefined;
      if (tex) {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.uniform1i(prog.uniforms[samplerLoc], unit);
        gl.uniform1i(prog.uniforms[hasLoc], 1);
      } else {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, null);
        gl.uniform1i(prog.uniforms[samplerLoc], unit);
        gl.uniform1i(prog.uniforms[hasLoc], 0);
      }
    };

    const batches = this.uploadBatches(
      this.sortedItems(
        eye,
        (dc) => this.materialOf(dc),
        (dc, mat) => WebGL2Renderer.materialBlended(mat) || this.opacityOf(dc) < 0.999
      )
    );

    const fill = this.fillOn();
    const drawOne = (b: DrawBatch) => {
      const { dc, mat } = b;
      const prog = this.getGraphProgram(mat);
      if (prog !== activeProg) {
        activeProg = prog;
        gl.useProgram(prog.program);
        gl.uniformMatrix4fv(prog.uniforms["uView"], false, view);
        gl.uniformMatrix4fv(prog.uniforms["uProj"], false, proj);
        gl.uniformMatrix4fv(prog.uniforms["uLightSpaceMat0"], false, this.lightSpaceMats[0]);
        gl.uniformMatrix4fv(prog.uniforms["uLightSpaceMat1"], false, this.lightSpaceMats[1]);
        gl.uniform4fv(prog.uniforms["uShadowParams0"], this.shadowParams[0]);
        gl.uniform4fv(prog.uniforms["uShadowParams1"], this.shadowParams[1]);
        gl.uniform3fv(prog.uniforms["uCameraPos"], eye);
        gl.uniform3fv(prog.uniforms["uWorldColor"], worldColor);
        gl.uniform1i(prog.uniforms["uShadowLightIdx0"], this.shadowLightIdxs[0]);
        gl.uniform1i(prog.uniforms["uShadowLightIdx1"], this.shadowLightIdxs[1]);
        gl.uniform1i(prog.uniforms["uShadowMap0"], 5);
        gl.uniform1i(prog.uniforms["uShadowMap1"], 6);
        gl.uniform1i(prog.uniforms["uHasEnvMap"], envTex ? 1 : 0);
        gl.uniform1i(prog.uniforms["uEnvIsHdr"], envIsHdr ? 1 : 0);
        gl.uniform1f(prog.uniforms["uEnvStrength"], this.world?.strength ?? 1.0);
        gl.uniform1f(prog.uniforms["uEnvMaxMip"], envMaxMip);
        gl.uniform1i(prog.uniforms["uEnvMap"], 7);
        gl.uniform1i(prog.uniforms["uOutputLinear"], outputLinear ? 1 : 0);
        gl.uniform1i(prog.uniforms["uLightCount"], count);
        gl.uniform4fv(prog.uniforms["uLightPosDir"], posDir);
        gl.uniform4fv(prog.uniforms["uLightColorEnergy"], colEnergy);
        gl.uniform4fv(prog.uniforms["uLightSpotDirCos"], spotDirCos);
        gl.uniform1fv(prog.uniforms["uLightSpotInner"], spotInner);
        this.setClipUniforms(prog);
      }

      gl.frontFace(dc.negativeScale ? gl.CW : gl.CCW);
      gl.uniform3fv(prog.uniforms["uLocalMin"], dc.localMin);
      gl.uniform3fv(prog.uniforms["uLocalSize"], dc.localSize);
      this.uploadSkinUniforms(prog, dc);
      gl.uniform4fv(prog.uniforms["uBaseColor"], mat.baseColor);
      gl.uniform1i(prog.uniforms["uMatBlended"], WebGL2Renderer.materialBlended(mat) ? 1 : 0);
      gl.uniform1f(prog.uniforms["uMetallic"], mat.metallic);
      gl.uniform1f(prog.uniforms["uRoughness"], mat.roughness);
      gl.uniform3fv(prog.uniforms["uEmissive"], mat.emissive);
      gl.uniform1f(prog.uniforms["uCoatWeight"], mat.coatWeight ?? 0.0);
      gl.uniform1f(prog.uniforms["uCoatRoughness"], mat.coatRoughness ?? 0.03);
      gl.uniform1f(prog.uniforms["uTransmission"], mat.transmission ?? 0.0);
      gl.uniform1f(prog.uniforms["uIor"], mat.ior ?? 1.5);
      gl.uniform1f(prog.uniforms["uSubsurfaceWeight"], mat.subsurfaceWeight ?? 0.0);
      gl.uniform3fv(prog.uniforms["uSubsurfaceRadius"], mat.subsurfaceRadius ?? [1.0, 0.2, 0.1]);
      gl.uniform1f(prog.uniforms["uSubsurfaceScale"], mat.subsurfaceScale ?? 0.05);
      gl.uniform1f(prog.uniforms["uSheenWeight"], mat.sheenWeight ?? 0.0);
      gl.uniform1f(prog.uniforms["uIsVolume"], mat.isVolume ? 1.0 : 0.0);
      gl.uniform1f(prog.uniforms["uVolumeDensity"], mat.volumeDensity ?? 0.0);
      gl.uniform3fv(prog.uniforms["uVolumeColor"], mat.volumeColor ?? [0.8, 0.8, 0.8]);
      gl.uniform3fv(prog.uniforms["uVolumeEmission"], mat.volumeEmission ?? [0.0, 0.0, 0.0]);
      gl.uniform1f(prog.uniforms["uVolumeAnisotropy"], mat.volumeAnisotropy ?? 0.0);

      bindTex(prog, 0, mat.baseColorTexture, "uHasBaseColorTex", "uBaseColorTex");
      bindTex(prog, 1, mat.metallicTexture, "uHasMetallicTex", "uMetallicTex");
      bindTex(prog, 2, mat.roughnessTexture, "uHasRoughnessTex", "uRoughnessTex");
      bindTex(prog, 3, mat.normalTexture, "uHasNormalTex", "uNormalTex");
      bindTex(prog, 4, mat.emissiveTexture, "uHasEmissiveTex", "uEmissiveTex");

      if (mat.shaderGraph && mat.shaderGraph.textures.length > 0) {
        for (let gi = 0; gi < mat.shaderGraph.textures.length; gi++) {
          const tid = mat.shaderGraph.textures[gi];
          const tex = this.textures.get(tid);
          const unit = 8 + gi;
          gl.activeTexture(gl.TEXTURE0 + unit);
          gl.bindTexture(gl.TEXTURE_2D, tex ?? this.whiteTex);
          gl.uniform1i(prog.uniforms[`uGTex${gi}`], unit);
        }
      }

      this.drawFilling(fill && !b.blend, () => this.drawBatch(b));
    };

    // Opaque batches first, then transparent ones back to front
    for (const b of batches) {
      this.setBlend(b.blend);
      drawOne(b);
    }
    this.setBlend(false);
    gl.bindVertexArray(null);
    gl.frontFace(gl.CCW);
  }

  private renderWireframe(view: Float32Array, proj: Float32Array): void {
    const gl = this.gl;
    // Pass 1: depth-tested subtle dark silhouette so back-side wires are cleanly occluded
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.silhouetteProg.program);
    gl.uniformMatrix4fv(this.silhouetteProg.uniforms["uView"], false, view);
    gl.uniformMatrix4fv(this.silhouetteProg.uniforms["uProj"], false, proj);
    this.setClipUniforms(this.silhouetteProg);

    // Ghosted objects (style opacity < 1) draw faded wires and no silhouette, so they hide nothing.
    const items: DrawItem[] = [];
    for (const dc of this.drawCalls) {
      if (dc.visible) items.push({ dc, mat: DEFAULT_MAT, matKey: -1, blend: this.opacityOf(dc) < 0.999 });
    }
    const batches = this.uploadBatches(items.sort(byBatchKey));
    for (const b of batches) {
      if (b.blend) continue;
      gl.frontFace(b.dc.negativeScale ? gl.CW : gl.CCW);
      this.uploadSkinUniforms(this.silhouetteProg, b.dc);
      this.drawBatch(b);
    }

    // Pass 2: crisp polygon-boundary wireframe lines
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.wireProg.program);
    gl.uniformMatrix4fv(this.wireProg.uniforms["uView"], false, view);
    gl.uniformMatrix4fv(this.wireProg.uniforms["uProj"], false, proj);
    gl.uniform4f(this.wireProg.uniforms["uWireColor"], 0.96, 0.62, 0.24, 0.92);
    this.setClipUniforms(this.wireProg);

    for (const b of batches) {
      this.uploadSkinUniforms(this.wireProg, b.dc);
      this.drawBatch(b, true);
    }

    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.frontFace(gl.CCW);
  }

  private startLoop(): void {
    const tick = (now: number) => {
      if (this.disposed) return;
      // Schedule first: an exception below must not stop the viewer for good.
      this.rafId = requestAnimationFrame(tick);
      if (this.contextLost) return;
      try {
        this.frame(now);
      } catch (err) {
        this.isPlaying = false; // don't rethrow the same animation error 60x per second
        console.error("blend-viewer: frame failed", err);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private frame(now: number): void {
    if (this.isPlaying && this.animator && this.animator.hasAnimation) {
      const dt = Math.min((now - (this.lastTickMs || now)) * 0.001, 0.1);
      this.lastTickMs = now;
      const span = Math.max(1, this.animator.frameEnd - this.animator.frameStart);
      let next = this.currentFrame + dt * this.animator.fps;
      if (next > this.animator.frameEnd) {
        next = this.animator.frameStart + ((next - this.animator.frameStart) % span);
      }
      this.currentFrame = next;
      this.applyAnimationFrame(next);
      this.onFrameChange?.(next);
      this.dirty = true;
    } else {
      this.lastTickMs = now;
    }
    if (this.dirty) {
      this.dirty = false;
      this.render();
    }
  }

  private bindInputEvents(): void {
    const c = this.canvas;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("webglcontextlost", (e) => {
      e.preventDefault(); // opt in to webglcontextrestored
      this.contextLost = true;
    });
    c.addEventListener("webglcontextrestored", () => {
      if (!this.disposed) this.onContextRestored?.();
    });

    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture(e.pointerId);
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.clickStart =
        this.activePointers.size === 1 && e.button === 0 ? { id: e.pointerId, x: e.clientX, y: e.clientY } : null;
      if (this.activePointers.size === 1) {
        this.dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
        this.lastX = e.clientX;
        this.lastY = e.clientY;
      } else if (this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        this.lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      }
    });

    c.addEventListener("pointermove", (e) => {
      if (!this.activePointers.has(e.pointerId)) return;
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      const cs = this.clickStart;
      if (cs && Math.hypot(e.clientX - cs.x, e.clientY - cs.y) > 4) this.clickStart = null;

      if (this.activePointers.size === 2) {
        const pts = [...this.activePointers.values()];
        const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
        if (this.lastPinchDist > 0) {
          this.distance = Math.max(0.2, this.distance * (this.lastPinchDist / Math.max(dist, 1)));
          this.activeSceneCamera = null;
          this.dirty = true;
        }
        this.lastPinchDist = dist;
        return;
      }

      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      if (dx === 0 && dy === 0) return;

      this.activeSceneCamera = null;
      if (this.dragMode === "orbit") {
        this.yaw -= dx * 0.0075;
        this.pitch = Math.max(-Math.PI * 0.49, Math.min(Math.PI * 0.49, this.pitch + dy * 0.0075));
      } else if (this.dragMode === "pan") {
        const panScale = this.distance * 0.0018;
        const rightX = Math.cos(this.yaw);
        const rightZ = -Math.sin(this.yaw);
        const upX = -Math.sin(this.pitch) * Math.sin(this.yaw);
        const upY = Math.cos(this.pitch);
        const upZ = -Math.sin(this.pitch) * Math.cos(this.yaw);
        this.target[0] -= (rightX * dx - upX * dy) * panScale;
        this.target[1] += upY * dy * panScale;
        this.target[2] -= (rightZ * dx - upZ * dy) * panScale;
      }
      this.dirty = true;
    });

    const endPointer = (e: PointerEvent) => {
      this.activePointers.delete(e.pointerId);
      if (this.activePointers.size === 0) {
        this.dragMode = "none";
      }
    };
    c.addEventListener("pointerup", (e) => {
      endPointer(e);
      const click = this.clickStart?.id === e.pointerId && this.activePointers.size === 0;
      this.clickStart = null;
      if (click) this.onClick?.(e);
    });
    c.addEventListener("pointercancel", (e) => {
      endPointer(e);
      this.clickStart = null;
    });

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.distance = Math.max(0.15, Math.min(this.far * 0.6, this.distance * factor));
        this.activeSceneCamera = null;
        this.dirty = true;
      },
      { passive: false }
    );

    c.addEventListener("dblclick", () => {
      this.frameBounds(false);
    });
  }
}

/** Vertical field of view (radians) of a perspective scene camera at this aspect ratio. */
function sceneCameraFovY(cam: ManifestCamera, aspect: number): number {
  const fovX = 2 * Math.atan(cam.sensorWidthMm / (2 * cam.lensMm));
  return 2 * Math.atan(Math.tan(fovX * 0.5) / Math.max(aspect, 1e-4));
}

/**
 * Orthographic shadow frustum for a light shining from `dir` (toward the light), fitted to the
 * box's corners in light space: x/y to the map, near/far to its depth range. The texel size in
 * world units lets the shader set bias in world units rather than in normalised depth.
 */
function fitOrthoLight(dir: Vec3, box: Aabb, slack: number): { mat: Float32Array; texel: number; depthRange: number } {
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const d: Vec3 = [dir[0] / len, dir[1] / len, dir[2] / len];
  const c: Vec3 = [0, 1, 2].map((i) => (box.min[i] + box.max[i]) * 0.5) as Vec3;
  const up: Vec3 = Math.abs(d[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
  const view = mat4LookAt([c[0] + d[0], c[1] + d[1], c[2] + d[2]], c, up);
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (let k = 0; k < 8; k++) {
    const p = [k & 1 ? box.max[0] : box.min[0], k & 2 ? box.max[1] : box.min[1], k & 4 ? box.max[2] : box.min[2]];
    for (let i = 0; i < 3; i++) {
      const v = view[i] * p[0] + view[4 + i] * p[1] + view[8 + i] * p[2] + view[12 + i];
      lo[i] = Math.min(lo[i], v);
      hi[i] = Math.max(hi[i], v);
    }
  }
  // A few texels of margin keep the PCF taps and normal offsets on the map at its edges. The near
  // plane goes further toward the light, so casters the box misses still write depth (which needs
  // no resolution; the bias follows the range).
  const extent = Math.max(hi[0] - lo[0], hi[1] - lo[1]);
  const pad = Math.max(extent, 0.01) * (4 / SHADOW_SIZE + slack);
  const near = -hi[2] - Math.max(pad, extent);
  const far = -lo[2] + pad;
  const proj = mat4Ortho(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, near, far);
  return { mat: mat4Mul(proj, view), texel: (extent + 2 * pad) / SHADOW_SIZE, depthRange: far - near };
}

function compileProgram(
  gl: WebGL2RenderingContext,
  vertSrc: string,
  fragSrc: string,
  uniformNames: string[]
): ProgramBundle {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  const program = gl.createProgram()!;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`WebGL2 program link error: ${info}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  for (const name of uniformNames) {
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  return { program, uniforms };
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error(`WebGL2 shader compile error: ${info}`);
  }
  return sh;
}

function transformCenter(
  m: Float32Array,
  aabb: Aabb
): { center: Vec3; radius: number } {
  const lx = (aabb.min[0] + aabb.max[0]) * 0.5;
  const ly = (aabb.min[1] + aabb.max[1]) * 0.5;
  const lz = (aabb.min[2] + aabb.max[2]) * 0.5;
  const cx = m[0] * lx + m[4] * ly + m[8] * lz + m[12];
  const cy = m[1] * lx + m[5] * ly + m[9] * lz + m[13];
  const cz = m[2] * lx + m[6] * ly + m[10] * lz + m[14];
  const sx = Math.hypot(m[0], m[1], m[2]);
  const sy = Math.hypot(m[4], m[5], m[6]);
  const sz = Math.hypot(m[8], m[9], m[10]);
  const dx = (aabb.max[0] - aabb.min[0]) * sx;
  const dy = (aabb.max[1] - aabb.min[1]) * sy;
  const dz = (aabb.max[2] - aabb.min[2]) * sz;
  return {
    center: [cx, cy, cz],
    radius: Math.max(Math.hypot(dx, dy, dz) * 0.5, 0.25),
  };
}

/** Runs a user `assetResolver` and normalizes its result to a Blob (`null` on any failure). */
async function resolveAsset(
  resolver: (filepath: string) => Promise<Blob | ArrayBuffer | Uint8Array | string | null>,
  filepath: string
): Promise<Blob | null> {
  try {
    const res = await resolver(filepath);
    if (!res) return null;
    if (res instanceof Blob) return res;
    if (typeof res === "string") {
      const r = await fetch(res);
      return r.ok ? r.blob() : null;
    }
    return new Blob([new Uint8Array(res instanceof Uint8Array ? res : new Uint8Array(res))]);
  } catch {
    return null;
  }
}

async function decodeImage(blob: Blob, isHdr: boolean): Promise<ImageBitmap | HalfFloatMipLevel[] | null> {
  if (!isHdr) return createImageBitmap(blob);
  const hdr = decodeRadianceHdr(new Uint8Array(await blob.arrayBuffer()));
  return hdr ? buildHdrHalfFloatMips(hdr) : null;
}
