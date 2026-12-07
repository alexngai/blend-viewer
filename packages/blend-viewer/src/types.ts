export type CompressionKind = "none" | "gzip" | "zstd";
export type FidelityLevel = "full" | "partial" | "base-only";
export type ShadingMode = "auto" | "wireframe" | "clay" | "material";
export type ResolvedShadingMode = "wireframe" | "clay" | "material";

export interface SceneDiagnostics {
  blenderVersion: string;
  fileFormatVersion: 0 | 1;
  compression: CompressionKind;
  fidelity: FidelityLevel;
  stats: {
    objects: number;
    meshes: number;
    triangles: number;
    materials: number;
    packedImages: number;
    parseMs: number;
  };
  unsupportedModifiers: Array<{
    objectName: string;
    modifierName: string;
    modifierType: string;
    stackIndex: number;
  }>;
  unsupportedObjectTypes: Array<{
    objectName: string;
    type: string;
  }>;
  unsupportedShaderNodes: Array<{
    materialName: string;
    nodeIdname: string;
  }>;
  missingExternalFiles: string[];
  unsupportedAnimation?: Array<{
    ownerName: string;
    detail: string;
  }>;
  /** glTF only: extensions the file uses that the loader ignores (drawn without them). */
  unsupportedExtensions?: string[];
  truncatedByBudget: boolean;
  /** Custom properties left out by the untrusted-input limits (size, count per object, total). */
  skippedCustomProperties: number;
}

/** A Blender custom property value. Boolean arrays hold 0 and 1. */
export type CustomPropertyValue = string | number | boolean | number[];

/**
 * A camera view in Blender's Z-up world space. `fovY` is the vertical field of view in degrees
 * (as in three.js) for perspective views; `orthoScale` is the view width in world units for
 * orthographic ones. The orbit camera stays level: it has no roll.
 */
export interface CameraPose {
  position: [number, number, number];
  target: [number, number, number];
  projection: "perspective" | "orthographic";
  fovY?: number;
  orthoScale?: number;
  near?: number;
  far?: number;
}

/**
 * A per-object override set with `setObjectStyle`. Colours are sRGB, components 0..1.
 * - `color` replaces the base colour (textures included) and keeps the lighting.
 * - `opacity` below 1 draws the object blended, sorted with the file's transparent materials;
 *   below 0.5 it casts no shadow, and in wireframe it hides no wires behind it.
 * - `highlight` tints the object toward a colour (`true`: orange).
 */
export interface ObjectStyle {
  color?: [number, number, number];
  opacity?: number;
  highlight?: boolean | [number, number, number];
}

/** The surface under a picked pixel. `point` and `normal` are in Blender's Z-up world space. */
export interface PickResult {
  /** Index into `manifest.objects`; -1 for a baked `.glb` part that matches no object by name. */
  objectIndex: number;
  objectName: string;
  /**
   * Index into `manifest.drawCalls` (one object can have several, one per material); -1 after a
   * bake hot-swap. For a collection instance, `objectIndex` is the instancing empty and
   * `manifest.drawCalls[drawCallIndex].objectName` names the instanced object.
   */
  drawCallIndex: number;
  point: [number, number, number];
  /** Unit normal of the face, toward the camera. */
  normal: [number, number, number];
  /** From the camera position to `point`. */
  distance: number;
}

export interface PickOptions {
  /**
   * Skip objects less opaque than this, so a pick goes through glass or ghosted objects. Opacity
   * is the style opacity, times material alpha × (1 − transmission) in material shading.
   * Default 0: only fully transparent objects (opacity 0, volumes) are skipped.
   */
  pickThrough?: number;
}

/** Detail of the `blend-pick` event: a click that didn't drag. */
export interface BlendPickDetail {
  result: PickResult | null;
  shiftKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  metaKey: boolean;
}

/**
 * A section plane in Blender's Z-up world space. It keeps the points with
 * `dot(normal, p) <= offset`: the normal points at the part cut away. A plan cut 1.2 m above a
 * floor at z = 0 is `{ normal: [0, 0, 1], offset: 1.2 }`.
 */
export interface ClipPlane {
  normal: [number, number, number];
  offset: number;
}

/** Draw calls issued for the last frame. Objects sharing a mesh and material draw as one. */
export interface RenderStats {
  drawCalls: number;
  shadowDrawCalls: number;
}

export interface Aabb {
  min: [number, number, number];
  max: [number, number, number];
}

export interface CollectionNode {
  name: string;
  visible: boolean;
  objectIndices: number[];
  children: CollectionNode[];
}

export interface TransformChannels {
  location: [number, number, number];
  rotationEuler: [number, number, number];
  rotationQuaternion: [number, number, number, number];
  rotationAxisAngle: [number, number, number, number];
  rotationMode: number;
  scale: [number, number, number];
  deltaLocation: [number, number, number];
  deltaRotationEuler: [number, number, number];
  deltaScale: [number, number, number];
}

export type ConstraintKind =
  | {
      kind: "copyLocation";
      use_x: boolean;
      use_y: boolean;
      use_z: boolean;
      invert_x: boolean;
      invert_y: boolean;
      invert_z: boolean;
      use_offset: boolean;
    }
  | {
      kind: "copyRotation";
      use_x: boolean;
      use_y: boolean;
      use_z: boolean;
      invert_x: boolean;
      invert_y: boolean;
      invert_z: boolean;
    }
  | {
      kind: "copyScale";
      use_x: boolean;
      use_y: boolean;
      use_z: boolean;
      power: number;
    }
  | { kind: "copyTransforms" }
  | { kind: "trackTo"; track_axis: number; up_axis: number }
  | { kind: "dampedTrack"; track_axis: number }
  | {
      kind: "limitLocation";
      min: [number, number, number];
      max: [number, number, number];
      use_min: [boolean, boolean, boolean];
      use_max: [boolean, boolean, boolean];
    }
  | {
      kind: "limitRotation";
      min: [number, number, number];
      max: [number, number, number];
      use_limit: [boolean, boolean, boolean];
    }
  | {
      kind: "limitScale";
      min: [number, number, number];
      max: [number, number, number];
      use_min: [boolean, boolean, boolean];
      use_max: [boolean, boolean, boolean];
    }
  | {
      kind: "ik";
      chain_len: number;
      iterations: number;
      pole_target_object: number | null;
      pole_subtarget: string | null;
      pole_angle: number;
    }
  | {
      kind: "childOf";
      inv_mat: number[];
      flag: number;
    }
  | {
      kind: "stretchTo";
      org_length: number;
      bulge: number;
      vol_mode: number;
    }
  | {
      kind: "floor";
      offset: number;
      minmax_flag: number;
    };

export interface ConstraintData {
  name: string;
  influence: number;
  targetObject: number | null;
  subtarget: string | null;
  kind: ConstraintKind;
}

export interface NlaStripData {
  actionIndex: number;
  start: number;
  end: number;
  actionStart: number;
  actionEnd: number;
  repeat: number;
  scale: number;
  blendType: number;
  blendIn: number;
  blendOut: number;
  influence: number;
}

export interface DriverVarData {
  name: string;
  varType: number;
  targetObject: number | null;
  transType: number;
  targetObject2: number | null;
}

export interface DriverData {
  target: ChannelTarget;
  property: ChannelProperty;
  arrayIndex: number;
  driverType: number;
  expression: string;
  variables: DriverVarData[];
}

export interface PoseChannelData {
  name: string;
  boneIndex: number | null;
  channels: TransformChannels;
  constraints?: ConstraintData[];
}

export interface BoneData {
  name: string;
  parent: number | null;
  armMat: number[];
  length: number;
  deform: boolean;
}

export interface ArmatureData {
  name: string;
  bones: BoneData[];
}

export interface Keyframe {
  co: [number, number];
  handleLeft: [number, number];
  handleRight: [number, number];
  interpolation: number;
}

export type ChannelTarget =
  | { kind: "object" }
  | { kind: "poseBone"; bone_name: string }
  | { kind: "shapeKey"; key_name: string }
  | { kind: "data" };

export type ChannelProperty =
  | "location"
  | "rotationEuler"
  | "rotationQuaternion"
  | "rotationAxisAngle"
  | "scale"
  | "deltaLocation"
  | "deltaRotationEuler"
  | "deltaScale"
  | "value"
  | "lens"
  | "energy"
  | "color";

export interface FCurveCycles {
  beforeMode: number;
  afterMode: number;
  beforeCycles: number;
  afterCycles: number;
}

export interface FCurveData {
  target: ChannelTarget;
  property: ChannelProperty;
  arrayIndex: number;
  extend: number;
  cycles?: FCurveCycles;
  keys: Keyframe[];
}

export interface ActionData {
  name: string;
  fcurves: FCurveData[];
}

export interface Timeline {
  fps: number;
  frameStart: number;
  frameEnd: number;
  frameCurrent: number;
}

export interface ManifestObject {
  index: number;
  name: string;
  kind:
    | "MESH"
    | "CURVE"
    | "FONT"
    | "METABALL"
    | "SURFACE"
    | "POINTCLOUD"
    | "HAIRCURVES"
    | "GPENCIL"
    | "LATTICE"
    | "VOLUME"
    | "ARMATURE"
    | "CAMERA"
    | "LIGHT"
    | "EMPTY"
    | "UNSUPPORTED";
  blenderTypeName: string;
  visible: boolean;
  drawCallIndices: number[];
  instanceCollection: string | null;
  parentIndex: number | null;
  parentType: number;
  parentBone: string | null;
  parentInverse: number[];
  restMatrixZup: number[];
  transform: TransformChannels;
  actionIndex: number | null;
  dataActionIndex: number | null;
  armatureIndex: number | null;
  pose: PoseChannelData[];
  constraints?: ConstraintData[];
  nlaStrips?: NlaStripData[];
  drivers?: DriverData[];
  armaturePreserveVolume?: boolean;
  /**
   * The object's custom properties (`obj["key"]` in Blender; node `extras` after a glTF
   * import). Absent when it has none. Nested groups and datablock pointers are left out.
   */
  properties?: Record<string, CustomPropertyValue>;
}

export interface MorphTargetDesc {
  name: string;
  defaultValue: number;
  deltaPosOffset: number;
}

export interface PrimitiveBufferDesc {
  materialSlot: number;
  posOffset: number;
  normOffset: number;
  uvOffset: number;
  colorOffset: number | null;
  jointsOffset: number | null;
  weightsOffset: number | null;
  idxOffset: number;
  wireIdxOffset: number;
  vertCount: number;
  idxCount: number;
  wireIdxCount: number;
  localAabb: Aabb;
  morphTargets?: MorphTargetDesc[];
}

export interface DrawCallDesc {
  objectIndex: number;
  objectName: string;
  visible: boolean;
  matrixWorld: number[];
  negativeScale: boolean;
  materialIndex: number | null;
  skinArmatureObjectIndex: number | null;
  primitive: PrimitiveBufferDesc;
}

export interface ShaderGraphData {
  glsl: string;
  textures: number[];
  nodeCount: number;
}

export interface MaterialData {
  name: string;
  useNodes: boolean;
  baseColor: [number, number, number, number];
  metallic: number;
  roughness: number;
  emissive: [number, number, number];
  alpha: number;
  coatWeight?: number;
  coatRoughness?: number;
  transmission?: number;
  ior?: number;
  subsurfaceWeight?: number;
  subsurfaceRadius?: [number, number, number];
  subsurfaceScale?: number;
  sheenWeight?: number;
  isVolume?: boolean;
  volumeDensity?: number;
  volumeColor?: [number, number, number];
  volumeEmission?: [number, number, number];
  volumeAnisotropy?: number;
  isTransparent?: boolean;
  baseColorTexture: number | null;
  metallicTexture: number | null;
  roughnessTexture: number | null;
  emissiveTexture: number | null;
  normalTexture: number | null;
  alphaTexture: number | null;
  shaderGraph?: ShaderGraphData | null;
}

export type ToneMappingMode = "agx" | "aces" | "filmic" | "standard";

export interface WorldData {
  name: string;
  color: [number, number, number];
  strength: number;
  envTexture: number | null;
  hasSky?: boolean;
  sunElevation?: number;
  sunRotation?: number;
  viewTransform?: string;
  exposure?: number;
}

export interface ManifestImage {
  id: number;
  name: string;
  /** Path stored in the `.blend` (e.g. `//textures/albedo.png`); passed to `assetResolver`. */
  filepath: string;
  mimeType: string;
  /** `0` for unpacked (external) images: their pixels come only from `assetResolver`. */
  byteLen: number;
}

export interface ManifestCamera {
  name: string;
  objectName: string;
  projection: "perspective" | "orthographic";
  lensMm: number;
  sensorWidthMm: number;
  orthoScale: number;
  clipStart: number;
  clipEnd: number;
  matrixWorld: number[];
}

export interface ManifestLight {
  name: string;
  objectName: string;
  kind: "point" | "sun" | "spot" | "area";
  color: [number, number, number];
  energy: number;
  spotSizeRad: number;
  spotBlend?: number;
  areaSize?: number;
  matrixWorld: number[];
}

export interface ManifestThumbnail {
  width: number;
  height: number;
}

export interface ViewerManifest {
  sceneName: string;
  activeCamera: number | null;
  world?: WorldData | null;
  worldAabb: Aabb | null;
  rootCollection: CollectionNode;
  objects: ManifestObject[];
  drawCalls: DrawCallDesc[];
  materials: MaterialData[];
  packedImages: ManifestImage[];
  cameras: ManifestCamera[];
  lights: ManifestLight[];
  armatures: ArmatureData[];
  actions: ActionData[];
  timeline: Timeline | null;
  thumbnail: ManifestThumbnail | null;
  diagnostics: SceneDiagnostics;
}

/** Optional user-supplied hook to resolve unpacked external texture/asset paths (e.g. `//textures/albedo.png`). */
export type AssetResolver = (
  filepath: string
) => Promise<Blob | ArrayBuffer | Uint8Array | string | null>;

export interface LoadOptions {
  maxDecompressedBytes?: number;
  maxTriangles?: number;
  assetResolver?: AssetResolver;
}
