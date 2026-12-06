import type {
  ActionData,
  ArmatureData,
  ConstraintData,
  DriverData,
  FCurveData,
  Keyframe,
  ManifestObject,
  NlaStripData,
  TransformChannels,
  ViewerManifest,
} from "../types.js";
import { evaluateDriverExpression } from "./driver-expr.js";
import { mat3NormalFromMat4, mat4InvertRigidOrAffine } from "./math.js";

export const MAX_SKIN_BONES = 64;

/** Column-major 4x4 matrix multiplication: out = a * b. */
export function mat4Mul(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

/** Converts a column-major 4x4 matrix from Blender Z-up to WebGL Y-up via R * M * R^T. */
export function meshMatrixZupToYup(m: ArrayLike<number>): Float32Array {
  // R maps (x, y, z) -> (x, z, -y); R^T maps (x, y, z) -> (x, -z, y)
  // Row/col permutation with sign flip on index 2 (old row/col 1)
  const r = new Float32Array([
    1, 0, 0, 0,
    0, 0, -1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
  ]);
  const rt = new Float32Array([
    1, 0, 0, 0,
    0, 0, 1, 0,
    0, -1, 0, 0,
    0, 0, 0, 1,
  ]);
  return mat4Mul(mat4Mul(r, m), rt);
}

/** Evaluates a single F-Curve at `frame` with FMod_Cycles + cubic Bezier / linear / constant interpolation. */
export function evaluateFCurve(fc: FCurveData, frame: number): number {
  const keys = fc.keys;
  const n = keys.length;
  if (n === 0) return 0;
  if (n === 1) return keys[0].co[1];

  let valueOffset = 0;
  if (fc.cycles) {
    const fStart = keys[0].co[0];
    const fEnd = keys[n - 1].co[0];
    const period = fEnd - fStart;
    if (period > 1e-6) {
      if (frame < fStart && fc.cycles.beforeMode > 0) {
        const mode = fc.cycles.beforeMode;
        const rawCycles = Math.ceil((fStart - frame) / period);
        const maxC = fc.cycles.beforeCycles;
        const k = maxC > 0 ? Math.min(rawCycles, maxC) : rawCycles;
        const shifted = frame + k * period;
        if (mode === 3 && (k & 1) === 1) {
          frame = fEnd - (shifted - fStart);
        } else {
          frame = shifted;
        }
        if (mode === 2) {
          valueOffset -= k * (keys[n - 1].co[1] - keys[0].co[1]);
        }
      } else if (frame > fEnd && fc.cycles.afterMode > 0) {
        const mode = fc.cycles.afterMode;
        const rawCycles = Math.floor((frame - fStart) / period);
        const maxC = fc.cycles.afterCycles;
        const k = maxC > 0 ? Math.min(rawCycles, maxC) : rawCycles;
        const shifted = frame - k * period;
        if (mode === 3 && (k & 1) === 1) {
          frame = fEnd - (shifted - fStart);
        } else {
          frame = shifted;
        }
        if (mode === 2) {
          valueOffset += k * (keys[n - 1].co[1] - keys[0].co[1]);
        }
      }
    }
  }

  return evaluateFCurveRaw(fc, frame) + valueOffset;
}

function evaluateFCurveRaw(fc: FCurveData, frame: number): number {
  const keys = fc.keys;
  const n = keys.length;
  if (frame <= keys[0].co[0]) {
    if (fc.extend === 1) {
      const k0 = keys[0];
      const dx = k0.co[0] - k0.handleLeft[0];
      if (Math.abs(dx) > 1e-6) {
        const slope = (k0.co[1] - k0.handleLeft[1]) / dx;
        return k0.co[1] + slope * (frame - k0.co[0]);
      }
      const d = keys[1].co[0] - k0.co[0];
      if (Math.abs(d) > 1e-6) {
        return k0.co[1] + ((keys[1].co[1] - k0.co[1]) / d) * (frame - k0.co[0]);
      }
    }
    return keys[0].co[1];
  }

  const last = keys[n - 1];
  if (frame >= last.co[0]) {
    if (fc.extend === 1) {
      const dx = last.handleRight[0] - last.co[0];
      if (Math.abs(dx) > 1e-6) {
        const slope = (last.handleRight[1] - last.co[1]) / dx;
        return last.co[1] + slope * (frame - last.co[0]);
      }
      const prev = keys[n - 2];
      const d = last.co[0] - prev.co[0];
      if (Math.abs(d) > 1e-6) {
        return last.co[1] + ((last.co[1] - prev.co[1]) / d) * (frame - last.co[0]);
      }
    }
    return last.co[1];
  }

  // Binary search segment [lo, lo+1]
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (keys[mid].co[0] <= frame) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  const k0: Keyframe = keys[lo];
  const k1: Keyframe = keys[lo + 1];
  const span = k1.co[0] - k0.co[0];
  if (span <= 1e-6) return k0.co[1];

  // 0 = CONSTANT, 1 = LINEAR, 2+ = BEZIER
  if (k0.interpolation === 0) {
    return k0.co[1];
  }
  if (k0.interpolation === 1) {
    const u = (frame - k0.co[0]) / span;
    return k0.co[1] + (k1.co[1] - k0.co[1]) * u;
  }

  // Cubic Bezier segment: clamp handles to avoid x-monotonicity folds (Blender's correct_bezpart)
  let h0x = k0.handleRight[0];
  let h0y = k0.handleRight[1];
  let h1x = k1.handleLeft[0];
  let h1y = k1.handleLeft[1];

  const dx0 = h0x - k0.co[0];
  const dx1 = k1.co[0] - h1x;
  if (dx0 < 0) {
    h0x = k0.co[0];
  }
  if (dx1 < 0) {
    h1x = k1.co[0];
  }
  const sumDx = Math.max(0, h0x - k0.co[0]) + Math.max(0, k1.co[0] - h1x);
  if (sumDx > span && sumDx > 1e-6) {
    const s = span / sumDx;
    h0x = k0.co[0] + (h0x - k0.co[0]) * s;
    h0y = k0.co[1] + (h0y - k0.co[1]) * s;
    h1x = k1.co[0] + (h1x - k1.co[0]) * s;
    h1y = k1.co[1] + (h1y - k1.co[1]) * s;
  }

  const x0 = k0.co[0];
  const x3 = k1.co[0];
  const t = solveCubicBezierT(x0, h0x, h1x, x3, frame);
  const omt = 1 - t;
  return (
    omt * omt * omt * k0.co[1] +
    3 * omt * omt * t * h0y +
    3 * omt * t * t * h1y +
    t * t * t * k1.co[1]
  );
}

function solveCubicBezierT(
  x0: number,
  x1: number,
  x2: number,
  x3: number,
  targetX: number
): number {
  let lo = 0;
  let hi = 1;
  let t = (targetX - x0) / Math.max(x3 - x0, 1e-6);
  for (let i = 0; i < 8; i++) {
    const omt = 1 - t;
    const x = omt * omt * omt * x0 + 3 * omt * omt * t * x1 + 3 * omt * t * t * x2 + t * t * t * x3;
    const err = x - targetX;
    if (Math.abs(err) < 1e-5) return t;
    if (err < 0) lo = t;
    else hi = t;
    const dx =
      3 * omt * omt * (x1 - x0) + 6 * omt * t * (x2 - x1) + 3 * t * t * (x3 - x2);
    if (Math.abs(dx) > 1e-6) {
      const next = t - err / dx;
      if (next > lo && next < hi) {
        t = next;
        continue;
      }
    }
    t = 0.5 * (lo + hi);
  }
  return t;
}

function rotationMatrixFromEuler(e: [number, number, number], mode: number): Float32Array {
  const cx = Math.cos(e[0]), sx = Math.sin(e[0]);
  const cy = Math.cos(e[1]), sy = Math.sin(e[1]);
  const cz = Math.cos(e[2]), sz = Math.sin(e[2]);
  const rx = new Float32Array([1, 0, 0, 0, 0, cx, sx, 0, 0, -sx, cx, 0, 0, 0, 0, 1]);
  const ry = new Float32Array([cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1]);
  const rz = new Float32Array([cz, sz, 0, 0, -sz, cz, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  // Blender rotmode: 1=XYZ (Rz*Ry*Rx), 2=XZY, 3=YXZ, 4=YZX, 5=ZXY, 6=ZYX
  switch (mode) {
    case 2: return mat4Mul(mat4Mul(ry, rz), rx);
    case 3: return mat4Mul(mat4Mul(rz, rx), ry);
    case 4: return mat4Mul(mat4Mul(rx, rz), ry);
    case 5: return mat4Mul(mat4Mul(ry, rx), rz);
    case 6: return mat4Mul(mat4Mul(rx, ry), rz);
    default: return mat4Mul(mat4Mul(rz, ry), rx);
  }
}

function rotationMatrixFromQuat(q: [number, number, number, number]): Float32Array {
  let [w, x, y, z] = q;
  const len = Math.hypot(w, x, y, z);
  if (len > 1e-6) {
    w /= len; x /= len; y /= len; z /= len;
  } else {
    w = 1; x = 0; y = 0; z = 0;
  }
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return new Float32Array([
    1 - 2 * (yy + zz), 2 * (xy + wz), 2 * (xz - wy), 0,
    2 * (xy - wz), 1 - 2 * (xx + zz), 2 * (yz + wx), 0,
    2 * (xz + wy), 2 * (yz - wx), 1 - 2 * (xx + yy), 0,
    0, 0, 0, 1,
  ]);
}

function rotationMatrixFromAxisAngle(aa: [number, number, number, number]): Float32Array {
  const [angle, ax, ay, az] = aa;
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-6) return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const half = angle * 0.5;
  const s = Math.sin(half) / len;
  return rotationMatrixFromQuat([Math.cos(half), ax * s, ay * s, az * s]);
}

/** Composes a Blender column-major 4x4 local transform matrix in Z-up space. */
export function composeBlenderMatrix(ch: TransformChannels): Float32Array {
  let rot: Float32Array;
  if (ch.rotationMode === 0) {
    rot = rotationMatrixFromQuat(ch.rotationQuaternion);
  } else if (ch.rotationMode === -1) {
    rot = rotationMatrixFromAxisAngle(ch.rotationAxisAngle);
  } else {
    rot = rotationMatrixFromEuler(ch.rotationEuler, ch.rotationMode);
  }
  if (
    ch.deltaRotationEuler[0] !== 0 ||
    ch.deltaRotationEuler[1] !== 0 ||
    ch.deltaRotationEuler[2] !== 0
  ) {
    rot = mat4Mul(rotationMatrixFromEuler(ch.deltaRotationEuler, 1), rot);
  }
  const sx = ch.scale[0] * ch.deltaScale[0];
  const sy = ch.scale[1] * ch.deltaScale[1];
  const sz = ch.scale[2] * ch.deltaScale[2];
  const out = new Float32Array(rot);
  out[0] *= sx; out[1] *= sx; out[2] *= sx;
  out[4] *= sy; out[5] *= sy; out[6] *= sy;
  out[8] *= sz; out[9] *= sz; out[10] *= sz;
  out[12] = ch.location[0] + ch.deltaLocation[0];
  out[13] = ch.location[1] + ch.deltaLocation[1];
  out[14] = ch.location[2] + ch.deltaLocation[2];
  out[15] = 1;
  return out;
}

function cloneChannels(c: TransformChannels): TransformChannels {
  return {
    location: [...c.location],
    rotationEuler: [...c.rotationEuler],
    rotationQuaternion: [...c.rotationQuaternion],
    rotationAxisAngle: [...c.rotationAxisAngle],
    rotationMode: c.rotationMode,
    scale: [...c.scale],
    deltaLocation: [...c.deltaLocation],
    deltaRotationEuler: [...c.deltaRotationEuler],
    deltaScale: [...c.deltaScale],
  };
}

function applyFCurveValue(ch: TransformChannels, fc: FCurveData, val: number): void {
  const i = fc.arrayIndex;
  switch (fc.property) {
    case "location": if (i < 3) ch.location[i] = val; break;
    case "rotationEuler": if (i < 3) ch.rotationEuler[i] = val; break;
    case "rotationQuaternion": if (i < 4) ch.rotationQuaternion[i] = val; break;
    case "rotationAxisAngle": if (i < 4) ch.rotationAxisAngle[i] = val; break;
    case "scale": if (i < 3) ch.scale[i] = val; break;
    case "deltaLocation": if (i < 3) ch.deltaLocation[i] = val; break;
    case "deltaRotationEuler": if (i < 3) ch.deltaRotationEuler[i] = val; break;
    case "deltaScale": if (i < 3) ch.deltaScale[i] = val; break;
  }
}

export interface EvaluatedFrame {
  /** Per-object world matrix in WebGL Y-up space. */
  objectWorldYup: Float32Array[];
  /** Per-object normal matrix (3x3) in WebGL Y-up space. */
  objectNormalMat: Float32Array[];
  /** Per-armature-object bone skinning matrices in armature Z-up space (`M_pose * M_rest^-1`). */
  armatureDeformZup: Map<number, Float32Array[]>;
  /** Per-armature-object animated bone pose matrices in armature Z-up space. */
  armaturePoseZup: Map<number, Float32Array[]>;
  /** Per-object world matrix in Blender Z-up space (for mesh-to-armature conversion). */
  objectWorldZup: Float32Array[];
  /** Per-object animated Shape Key weights (`objectIndex -> (keyName -> value)`). */
  shapeKeyWeights: Map<number, Map<string, number>>;
  /** Animated camera focal length in mm (`objectName -> lens_mm`). */
  cameraLens: Map<string, number>;
  /** Animated light energy (`objectName -> energy`). */
  lightEnergy: Map<string, number>;
  /** Animated light RGB color (`objectName -> [r, g, b]`). */
  lightColor: Map<string, [number, number, number]>;
}

/**
 * Evaluates object transforms, constraints, CCD IK, bone parenting, shape keys,
 * and armature skinning palettes for any frame of a `ViewerManifest`.
 */
export class SceneAnimator {
  private readonly objects: ManifestObject[];
  private readonly actions: ActionData[];
  private readonly armatures: ArmatureData[];
  private readonly restArmInv: Map<number, Float32Array[]> = new Map();
  private readonly relRest: Map<number, Float32Array[]> = new Map();

  readonly hasAnimation: boolean;
  readonly fps: number;
  readonly frameStart: number;
  readonly frameEnd: number;

  constructor(manifest: ViewerManifest) {
    this.objects = manifest.objects;
    this.actions = manifest.actions ?? [];
    this.armatures = manifest.armatures ?? [];
    const hasConstraints = this.objects.some(
      (o) => (o.constraints?.length ?? 0) > 0 || o.pose.some((p) => (p.constraints?.length ?? 0) > 0)
    );
    const hasNlaOrDrivers = this.objects.some(
      (o) => (o.nlaStrips?.length ?? 0) > 0 || (o.drivers?.length ?? 0) > 0
    );
    this.hasAnimation = this.actions.length > 0 || hasConstraints || hasNlaOrDrivers;
    this.fps = manifest.timeline?.fps ?? 24;
    this.frameStart = manifest.timeline?.frameStart ?? 1;
    this.frameEnd = Math.max(this.frameStart + 1, manifest.timeline?.frameEnd ?? 60);

    // Precompute rest inverse matrices and parent-relative rest matrices per armature
    for (let ai = 0; ai < this.armatures.length; ai++) {
      const arm = this.armatures[ai];
      const invs: Float32Array[] = [];
      const rels: Float32Array[] = [];
      for (let bi = 0; bi < arm.bones.length; bi++) {
        const b = arm.bones[bi];
        const m = new Float32Array(b.armMat);
        invs.push(mat4InvertRigidOrAffine(m));
        if (b.parent !== null && b.parent >= 0 && b.parent < invs.length) {
          rels.push(mat4Mul(invs[b.parent], m));
        } else {
          rels.push(m);
        }
      }
      this.restArmInv.set(ai, invs);
      this.relRest.set(ai, rels);
    }
  }

  evaluate(frame: number): EvaluatedFrame {
    const n = this.objects.length;
    const objChannels: TransformChannels[] = new Array(n);
    const localZup: Float32Array[] = new Array(n);
    const hasAnimatedTransform = new Uint8Array(n);

    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      const ch = cloneChannels(obj.transform);
      let animated = false;

      // Multi-track NLA strip blending (evaluated in track order)
      if (obj.nlaStrips && obj.nlaStrips.length > 0) {
        if (applyNlaStripsToChannels(ch, obj.nlaStrips, this.actions, frame, "object")) {
          animated = true;
        }
      }

      if (obj.actionIndex !== null && this.actions[obj.actionIndex]) {
        const act = this.actions[obj.actionIndex];
        for (const fc of act.fcurves) {
          if (fc.target.kind === "object") {
            applyFCurveValue(ch, fc, evaluateFCurve(fc, frame));
            animated = true;
          }
        }
      }
      objChannels[i] = ch;
      hasAnimatedTransform[i] = animated ? 1 : 0;
      localZup[i] = composeBlenderMatrix(ch);
    }

    // Pass 1: Resolve non-bone-parented world matrices in Z-up space
    const worldZup: Array<Float32Array | null> = new Array(n).fill(null);
    const visiting = new Uint8Array(n);

    const resolveWorldPass1 = (idx: number): Float32Array => {
      if (worldZup[idx]) return worldZup[idx]!;
      const obj = this.objects[idx];
      if (visiting[idx]) return new Float32Array(obj.restMatrixZup);
      visiting[idx] = 1;
      let w: Float32Array;
      if (
        obj.parentIndex !== null &&
        obj.parentIndex >= 0 &&
        obj.parentIndex < n &&
        !(obj.parentType === 7 && obj.parentBone)
      ) {
        const pw = resolveWorldPass1(obj.parentIndex);
        const pinv = new Float32Array(obj.parentInverse);
        w = mat4Mul(mat4Mul(pw, pinv), localZup[idx]);
      } else if (
        hasAnimatedTransform[idx] ||
        (obj.constraints && obj.constraints.length > 0) ||
        (obj.drivers && obj.drivers.length > 0)
      ) {
        w = localZup[idx];
      } else {
        w = new Float32Array(obj.restMatrixZup);
      }
      visiting[idx] = 0;
      worldZup[idx] = w;
      return w;
    };

    const objectWorldZup: Float32Array[] = new Array(n);
    for (let i = 0; i < n; i++) {
      objectWorldZup[i] = resolveWorldPass1(i);
    }

    // Pass 1b: Evaluate sandboxed arithmetic expression drivers (reading Pass-1 transforms)
    let anyDriverApplied = false;
    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      if (!obj.drivers || obj.drivers.length === 0) continue;
      let touched = false;
      for (const drv of obj.drivers) {
        if (drv.target.kind === "object") {
          const val = evalDriver(drv, frame, objectWorldZup);
          applyDriverValue(objChannels[i], drv.property, drv.arrayIndex, val);
          touched = true;
        }
      }
      if (touched) {
        localZup[i] = composeBlenderMatrix(objChannels[i]);
        hasAnimatedTransform[i] = 1;
        anyDriverApplied = true;
      }
    }
    if (anyDriverApplied) {
      worldZup.fill(null);
      for (let i = 0; i < n; i++) {
        objectWorldZup[i] = resolveWorldPass1(i);
      }
    }

    // Pass 2: Evaluate Armature poses + Bone Constraints + CCD IK
    const armatureDeformZup = new Map<number, Float32Array[]>();
    const armaturePoseZup = new Map<number, Float32Array[]>();

    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      if (obj.armatureIndex === null || !this.armatures[obj.armatureIndex]) continue;
      const arm = this.armatures[obj.armatureIndex];
      const invs = this.restArmInv.get(obj.armatureIndex)!;
      const rels = this.relRest.get(obj.armatureIndex)!;

      const boneChannels = new Map<string, TransformChannels>();
      const boneConstraints = new Map<string, ConstraintData[]>();
      for (const pc of obj.pose) {
        boneChannels.set(pc.name, cloneChannels(pc.channels));
        if (pc.constraints && pc.constraints.length > 0) {
          boneConstraints.set(pc.name, pc.constraints);
        }
      }

      if (obj.actionIndex !== null && this.actions[obj.actionIndex]) {
        const act = this.actions[obj.actionIndex];
        for (const fc of act.fcurves) {
          if (fc.target.kind === "poseBone") {
            let ch = boneChannels.get(fc.target.bone_name);
            if (!ch) {
              ch = {
                location: [0, 0, 0],
                rotationEuler: [0, 0, 0],
                rotationQuaternion: [1, 0, 0, 0],
                rotationAxisAngle: [0, 0, 1, 0],
                rotationMode: 0,
                scale: [1, 1, 1],
                deltaLocation: [0, 0, 0],
                deltaRotationEuler: [0, 0, 0],
                deltaScale: [1, 1, 1],
              };
              boneChannels.set(fc.target.bone_name, ch);
            }
            applyFCurveValue(ch, fc, evaluateFCurve(fc, frame));
          }
        }
      }

      const boneCount = Math.min(arm.bones.length, MAX_SKIN_BONES);
      const poseMats: Float32Array[] = new Array(boneCount);
      for (let bi = 0; bi < boneCount; bi++) {
        const b = arm.bones[bi];
        const ch = boneChannels.get(b.name);
        const chanMat = ch
          ? composeBlenderMatrix(ch)
          : new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
        const localMat = mat4Mul(rels[bi], chanMat);
        if (b.parent !== null && b.parent >= 0 && b.parent < bi) {
          poseMats[bi] = mat4Mul(poseMats[b.parent], localMat);
        } else {
          poseMats[bi] = localMat;
        }
      }

      // Apply pose-bone constraints (including CCD IK)
      const armWorldInv = mat4InvertRigidOrAffine(objectWorldZup[i]);
      for (let bi = 0; bi < boneCount; bi++) {
        const b = arm.bones[bi];
        const clist = boneConstraints.get(b.name);
        if (!clist || clist.length === 0) continue;
        for (const c of clist) {
          if (c.kind.kind === "ik") {
            if (c.targetObject === null || c.targetObject < 0 || c.targetObject >= n) continue;
            const tarWorld = objectWorldZup[c.targetObject];
            const tarArm = mat4TransformPoint(armWorldInv, [tarWorld[12], tarWorld[13], tarWorld[14]]);
            let poleArm: [number, number, number] | null = null;
            const pIdx = c.kind.pole_target_object;
            if (pIdx !== null && pIdx >= 0 && pIdx < n) {
              const pWorld = objectWorldZup[pIdx];
              poleArm = mat4TransformPoint(armWorldInv, [pWorld[12], pWorld[13], pWorld[14]]);
            }
            solveCcdIk(
              arm,
              poseMats,
              bi,
              tarArm,
              c.kind.chain_len,
              c.kind.iterations,
              c.influence,
              poleArm,
              c.kind.pole_angle
            );
          } else {
            const tarMat = resolveConstraintTarget(c, objectWorldZup, armaturePoseZup, this.objects, this.armatures);
            const tarArmMat = tarMat ? mat4Mul(armWorldInv, tarMat) : null;
            poseMats[bi] = applySingleConstraint(poseMats[bi], tarArmMat, c);
          }
        }
      }

      const deformMats: Float32Array[] = new Array(boneCount);
      for (let bi = 0; bi < boneCount; bi++) {
        deformMats[bi] = mat4Mul(poseMats[bi], invs[bi]);
      }

      armaturePoseZup.set(i, poseMats);
      armatureDeformZup.set(i, deformMats);
    }

    // Pass 3: Resolve bone-parented objects (`parentType === 7 && parentBone`)
    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      if (obj.parentType === 7 && obj.parentBone && obj.parentIndex !== null) {
        const pIdx = obj.parentIndex;
        const pObj = this.objects[pIdx];
        const poseMats = armaturePoseZup.get(pIdx);
        if (pObj && pObj.armatureIndex !== null && poseMats && this.armatures[pObj.armatureIndex]) {
          const arm = this.armatures[pObj.armatureIndex];
          const bi = arm.bones.findIndex((b) => b.name === obj.parentBone);
          if (bi >= 0 && bi < poseMats.length) {
            const boneLen = arm.bones[bi].length;
            const tailMat = new Float32Array([
              1, 0, 0, 0,
              0, 1, 0, 0,
              0, 0, 1, 0,
              0, boneLen, 0, 1,
            ]);
            const boneTailWorld = mat4Mul(mat4Mul(objectWorldZup[pIdx], poseMats[bi]), tailMat);
            const pinv = new Float32Array(obj.parentInverse);
            objectWorldZup[i] = mat4Mul(mat4Mul(boneTailWorld, pinv), localZup[i]);
          }
        }
      }
    }

    // Pass 4: Apply Object-level constraints in Z-up world space
    for (let i = 0; i < n; i++) {
      const clist = this.objects[i].constraints;
      if (!clist || clist.length === 0) continue;
      let cur = objectWorldZup[i];
      for (const c of clist) {
        const tarMat = resolveConstraintTarget(c, objectWorldZup, armaturePoseZup, this.objects, this.armatures);
        cur = applySingleConstraint(cur, tarMat, c);
      }
      objectWorldZup[i] = cur;
    }

    // Pass 5: Convert to Y-up + evaluate Shape Keys and Camera/Light data F-Curves
    const objectWorldYup: Float32Array[] = new Array(n);
    const objectNormalMat: Float32Array[] = new Array(n);
    const shapeKeyWeights = new Map<number, Map<string, number>>();
    const cameraLens = new Map<string, number>();
    const lightEnergy = new Map<string, number>();
    const lightColor = new Map<string, [number, number, number]>();

    for (let i = 0; i < n; i++) {
      const wy = meshMatrixZupToYup(objectWorldZup[i]);
      objectWorldYup[i] = wy;
      objectNormalMat[i] = mat3NormalFromMat4(wy);

      const obj = this.objects[i];
      if (obj.dataActionIndex !== null && this.actions[obj.dataActionIndex]) {
        const act = this.actions[obj.dataActionIndex];
        for (const fc of act.fcurves) {
          const val = evaluateFCurve(fc, frame);
          if (fc.target.kind === "shapeKey" && fc.property === "value") {
            let map = shapeKeyWeights.get(i);
            if (!map) {
              map = new Map<string, number>();
              shapeKeyWeights.set(i, map);
            }
            map.set(fc.target.key_name, val);
          } else if (fc.target.kind === "data") {
            if (fc.property === "lens") {
              cameraLens.set(obj.name, Math.max(1.0, val));
            } else if (fc.property === "energy") {
              lightEnergy.set(obj.name, Math.max(0.0, val));
            } else if (fc.property === "color" && fc.arrayIndex < 3) {
              const cur: [number, number, number] = lightColor.get(obj.name) ?? [1, 1, 1];
              cur[fc.arrayIndex] = Math.max(0, val);
              lightColor.set(obj.name, cur);
            }
          }
        }
      }
    }

    return {
      objectWorldYup,
      objectNormalMat,
      armatureDeformZup,
      armaturePoseZup,
      objectWorldZup,
      shapeKeyWeights,
      cameraLens,
      lightEnergy,
      lightColor,
    };
  }

  /**
   * Computes a flat `Float32Array(boneCount * 16)` of skinning matrices in the mesh's
   * local WebGL Y-up space, ready to upload to `uBoneMatrices`.
   */
  buildMeshSkinPalette(
    evalFrame: EvaluatedFrame,
    meshObjIdx: number,
    armObjIdx: number
  ): Float32Array | null {
    const deformArm = evalFrame.armatureDeformZup.get(armObjIdx);
    if (!deformArm || deformArm.length === 0) return null;

    const meshRestZup = new Float32Array(this.objects[meshObjIdx].restMatrixZup);
    const armRestZup = new Float32Array(this.objects[armObjIdx].restMatrixZup);
    const armRestInv = mat4InvertRigidOrAffine(armRestZup);
    const meshToArm = mat4Mul(armRestInv, meshRestZup);
    const armToMesh = mat4InvertRigidOrAffine(meshToArm);

    const out = new Float32Array(deformArm.length * 16);
    for (let i = 0; i < deformArm.length; i++) {
      const mZup = mat4Mul(mat4Mul(armToMesh, deformArm[i]), meshToArm);
      const mYup = meshMatrixZupToYup(mZup);
      out.set(mYup, i * 16);
    }
    return out;
  }
}

function mat4TransformPoint(m: ArrayLike<number>, p: [number, number, number]): [number, number, number] {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

function normalize3(v: [number, number, number]): [number, number, number] {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-6 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 1];
}

function cross3(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a: [number, number, number], b: [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function axisAngleMat4(axis: [number, number, number], angle: number): Float32Array {
  const half = angle * 0.5;
  const s = Math.sin(half);
  return rotationMatrixFromQuat([Math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s]);
}

function resolveConstraintTarget(
  c: ConstraintData,
  objectWorldZup: Float32Array[],
  armaturePoseZup: Map<number, Float32Array[]>,
  objects: ManifestObject[],
  armatures: ArmatureData[]
): Float32Array | null {
  if (c.targetObject === null || c.targetObject < 0 || c.targetObject >= objectWorldZup.length) {
    return null;
  }
  const base = objectWorldZup[c.targetObject];
  if (c.subtarget) {
    const tObj = objects[c.targetObject];
    const poses = armaturePoseZup.get(c.targetObject);
    if (tObj && tObj.armatureIndex !== null && poses && armatures[tObj.armatureIndex]) {
      const bi = armatures[tObj.armatureIndex].bones.findIndex((b) => b.name === c.subtarget);
      if (bi >= 0 && bi < poses.length) {
        return mat4Mul(base, poses[bi]);
      }
    }
  }
  return base;
}

/** Clean-room Cyclic Coordinate Descent (CCD) IK solver with Pole Target alignment in armature Z-up space. */
function solveCcdIk(
  arm: ArmatureData,
  poseMats: Float32Array[],
  ikBoneIdx: number,
  targetArm: [number, number, number],
  chainLen: number,
  iterations: number,
  influence: number,
  poleArm: [number, number, number] | null = null,
  poleAngle = 0
): void {
  // Build chain from tip (ikBoneIdx) up toward root
  const chain: number[] = [];
  let cur: number | null = ikBoneIdx;
  const maxBones = chainLen > 0 ? chainLen : arm.bones.length;
  while (cur !== null && cur >= 0 && cur < poseMats.length && chain.length < maxBones) {
    chain.push(cur);
    cur = arm.bones[cur].parent;
  }
  if (chain.length === 0) return;

  const origMats = influence < 0.999 ? chain.map((bi) => new Float32Array(poseMats[bi])) : null;
  const tipLen = arm.bones[ikBoneIdx].length;
  const iters = Math.min(Math.max(iterations, 1), 64);

  for (let it = 0; it < iters; it++) {
    const tipNow = mat4TransformPoint(poseMats[ikBoneIdx], [0, tipLen, 0]);
    const distSq =
      (targetArm[0] - tipNow[0]) ** 2 +
      (targetArm[1] - tipNow[1]) ** 2 +
      (targetArm[2] - tipNow[2]) ** 2;
    if (distSq < 1e-6) break;

    for (let ci = 0; ci < chain.length; ci++) {
      const bi = chain[ci];
      const head: [number, number, number] = [poseMats[bi][12], poseMats[bi][13], poseMats[bi][14]];
      const tip = mat4TransformPoint(poseMats[ikBoneIdx], [0, tipLen, 0]);
      const toTip: [number, number, number] = [tip[0] - head[0], tip[1] - head[1], tip[2] - head[2]];
      const toTar: [number, number, number] = [
        targetArm[0] - head[0],
        targetArm[1] - head[1],
        targetArm[2] - head[2],
      ];
      const lenTip = Math.hypot(toTip[0], toTip[1], toTip[2]);
      const lenTar = Math.hypot(toTar[0], toTar[1], toTar[2]);
      if (lenTip < 1e-5 || lenTar < 1e-5) continue;

      const u: [number, number, number] = [toTip[0] / lenTip, toTip[1] / lenTip, toTip[2] / lenTip];
      const v: [number, number, number] = [toTar[0] / lenTar, toTar[1] / lenTar, toTar[2] / lenTar];
      const d = Math.max(-1, Math.min(1, dot3(u, v)));
      const angle = Math.acos(d);
      if (angle < 1e-5) continue;

      let axis = cross3(u, v);
      const axisLen = Math.hypot(axis[0], axis[1], axis[2]);
      if (axisLen < 1e-5) {
        // 180-degree opposite: pick an orthogonal axis
        axis = Math.abs(u[0]) < 0.9 ? cross3(u, [1, 0, 0]) : cross3(u, [0, 1, 0]);
        axis = normalize3(axis);
      } else {
        axis = [axis[0] / axisLen, axis[1] / axisLen, axis[2] / axisLen];
      }

      const rot = axisAngleMat4(axis, angle);
      // Apply rotation around `head` to `bi` and all descendants in chain (`0..=ci`)
      for (let dj = 0; dj <= ci; dj++) {
        const dbi = chain[dj];
        const m = poseMats[dbi];
        const shifted = new Float32Array(m);
        shifted[12] -= head[0];
        shifted[13] -= head[1];
        shifted[14] -= head[2];
        const rotated = mat4Mul(rot, shifted);
        rotated[12] += head[0];
        rotated[13] += head[1];
        rotated[14] += head[2];
        poseMats[dbi] = rotated;
      }
    }
  }

  // Pole Target alignment: rotate chain around root->tip axis so mid-joint faces poleArm (+ poleAngle)
  if (poleArm && chain.length >= 2) {
    const rootBi = chain[chain.length - 1];
    const midBi = chain[chain.length - 2];
    const rootP: [number, number, number] = [poseMats[rootBi][12], poseMats[rootBi][13], poseMats[rootBi][14]];
    const midP: [number, number, number] = [poseMats[midBi][12], poseMats[midBi][13], poseMats[midBi][14]];
    const tipP = mat4TransformPoint(poseMats[ikBoneIdx], [0, tipLen, 0]);

    const chainVec: [number, number, number] = [tipP[0] - rootP[0], tipP[1] - rootP[1], tipP[2] - rootP[2]];
    const chainDist = Math.hypot(chainVec[0], chainVec[1], chainVec[2]);
    if (chainDist > 1e-4) {
      const axis: [number, number, number] = [
        chainVec[0] / chainDist,
        chainVec[1] / chainDist,
        chainVec[2] / chainDist,
      ];
      const toMid: [number, number, number] = [midP[0] - rootP[0], midP[1] - rootP[1], midP[2] - rootP[2]];
      const toPole: [number, number, number] = [poleArm[0] - rootP[0], poleArm[1] - rootP[1], poleArm[2] - rootP[2]];
      const mProj = dot3(toMid, axis);
      const pProj = dot3(toPole, axis);
      const curPerp: [number, number, number] = [
        toMid[0] - axis[0] * mProj,
        toMid[1] - axis[1] * mProj,
        toMid[2] - axis[2] * mProj,
      ];
      const tarPerp: [number, number, number] = [
        toPole[0] - axis[0] * pProj,
        toPole[1] - axis[1] * pProj,
        toPole[2] - axis[2] * pProj,
      ];
      const curL = Math.hypot(curPerp[0], curPerp[1], curPerp[2]);
      const tarL = Math.hypot(tarPerp[0], tarPerp[1], tarPerp[2]);
      if (curL > 1e-4 && tarL > 1e-4) {
        const cn: [number, number, number] = [curPerp[0] / curL, curPerp[1] / curL, curPerp[2] / curL];
        const tn: [number, number, number] = [tarPerp[0] / tarL, tarPerp[1] / tarL, tarPerp[2] / tarL];
        const sinA = dot3(cross3(cn, tn), axis);
        const cosA = dot3(cn, tn);
        const twist = Math.atan2(sinA, cosA) + poleAngle;
        if (Math.abs(twist) > 1e-5) {
          const rot = axisAngleMat4(axis, twist);
          for (let dj = 0; dj < chain.length; dj++) {
            const dbi = chain[dj];
            const m = poseMats[dbi];
            const shifted = new Float32Array(m);
            shifted[12] -= rootP[0];
            shifted[13] -= rootP[1];
            shifted[14] -= rootP[2];
            const rotated = mat4Mul(rot, shifted);
            rotated[12] += rootP[0];
            rotated[13] += rootP[1];
            rotated[14] += rootP[2];
            poseMats[dbi] = rotated;
          }
        }
      }
    }
  }

  if (origMats) {
    for (let ci = 0; ci < chain.length; ci++) {
      const bi = chain[ci];
      const a = origMats[ci];
      const b = poseMats[bi];
      const out = new Float32Array(16);
      for (let k = 0; k < 16; k++) out[k] = a[k] + (b[k] - a[k]) * influence;
      poseMats[bi] = out;
    }
  }
}

function getMatrixScale(m: ArrayLike<number>): [number, number, number] {
  return [
    Math.hypot(m[0], m[1], m[2]) || 1,
    Math.hypot(m[4], m[5], m[6]) || 1,
    Math.hypot(m[8], m[9], m[10]) || 1,
  ];
}

function axisVector(axisCode: number): [number, number, number] {
  switch (axisCode) {
    case 0: return [1, 0, 0];
    case 1: return [0, 1, 0];
    case 2: return [0, 0, 1];
    case 3: return [-1, 0, 0];
    case 4: return [0, -1, 0];
    default: return [0, 0, -1];
  }
}

function applySingleConstraint(
  cur: Float32Array,
  tar: Float32Array | null,
  c: ConstraintData
): Float32Array {
  const inf = c.influence;
  const k = c.kind;
  const out = new Float32Array(cur);

  switch (k.kind) {
    case "copyLocation": {
      if (!tar) return out;
      const sx = k.invert_x ? -tar[12] : tar[12];
      const sy = k.invert_y ? -tar[13] : tar[13];
      const sz = k.invert_z ? -tar[14] : tar[14];
      if (k.use_x) out[12] = k.use_offset ? cur[12] + sx * inf : cur[12] + (sx - cur[12]) * inf;
      if (k.use_y) out[13] = k.use_offset ? cur[13] + sy * inf : cur[13] + (sy - cur[13]) * inf;
      if (k.use_z) out[14] = k.use_offset ? cur[14] + sz * inf : cur[14] + (sz - cur[14]) * inf;
      return out;
    }
    case "copyRotation": {
      if (!tar) return out;
      const cs = getMatrixScale(cur);
      const ts = getMatrixScale(tar);
      for (let col = 0; col < 3; col++) {
        for (let row = 0; row < 3; row++) {
          const cNorm = cur[col * 4 + row] / cs[col];
          const tNorm = tar[col * 4 + row] / ts[col];
          out[col * 4 + row] = (cNorm + (tNorm - cNorm) * inf) * cs[col];
        }
      }
      return out;
    }
    case "copyScale": {
      if (!tar) return out;
      const cs = getMatrixScale(cur);
      const ts = getMatrixScale(tar);
      const uses = [k.use_x, k.use_y, k.use_z];
      for (let col = 0; col < 3; col++) {
        if (!uses[col]) continue;
        const targetS = Math.pow(Math.max(ts[col], 1e-6), k.power);
        const finalS = cs[col] + (targetS - cs[col]) * inf;
        const ratio = finalS / cs[col];
        out[col * 4] *= ratio;
        out[col * 4 + 1] *= ratio;
        out[col * 4 + 2] *= ratio;
      }
      return out;
    }
    case "copyTransforms": {
      if (!tar) return out;
      for (let i = 0; i < 16; i++) out[i] = cur[i] + (tar[i] - cur[i]) * inf;
      return out;
    }
    case "trackTo":
    case "dampedTrack": {
      if (!tar) return out;
      const dir: [number, number, number] = [
        tar[12] - cur[12],
        tar[13] - cur[13],
        tar[14] - cur[14],
      ];
      const dLen = Math.hypot(dir[0], dir[1], dir[2]);
      if (dLen < 1e-5) return out;
      const aim: [number, number, number] = [dir[0] / dLen, dir[1] / dLen, dir[2] / dLen];
      const sc = getMatrixScale(cur);
      const localTrack = axisVector(k.track_axis);
      const curTrack = normalize3([
        (cur[0] * localTrack[0] + cur[4] * localTrack[1] + cur[8] * localTrack[2]),
        (cur[1] * localTrack[0] + cur[5] * localTrack[1] + cur[9] * localTrack[2]),
        (cur[2] * localTrack[0] + cur[6] * localTrack[1] + cur[10] * localTrack[2]),
      ]);
      const d = Math.max(-1, Math.min(1, dot3(curTrack, aim)));
      const angle = Math.acos(d) * inf;
      if (angle > 1e-5) {
        let axis = cross3(curTrack, aim);
        const al = Math.hypot(axis[0], axis[1], axis[2]);
        axis = al > 1e-5 ? [axis[0] / al, axis[1] / al, axis[2] / al] : [0, 0, 1];
        const rot = axisAngleMat4(axis, angle);
        const rCur = mat4Mul(rot, cur);
        rCur[12] = cur[12];
        rCur[13] = cur[13];
        rCur[14] = cur[14];
        // Re-apply original scale
        const ns = getMatrixScale(rCur);
        for (let col = 0; col < 3; col++) {
          const r = sc[col] / ns[col];
          rCur[col * 4] *= r;
          rCur[col * 4 + 1] *= r;
          rCur[col * 4 + 2] *= r;
        }
        return rCur;
      }
      return out;
    }
    case "limitLocation": {
      for (let a = 0; a < 3; a++) {
        let v = cur[12 + a];
        if (k.use_min[a] && v < k.min[a]) v = k.min[a];
        if (k.use_max[a] && v > k.max[a]) v = k.max[a];
        out[12 + a] = cur[12 + a] + (v - cur[12 + a]) * inf;
      }
      return out;
    }
    case "limitScale": {
      const cs = getMatrixScale(cur);
      for (let a = 0; a < 3; a++) {
        let s = cs[a];
        if (k.use_min[a] && s < k.min[a]) s = k.min[a];
        if (k.use_max[a] && s > k.max[a]) s = k.max[a];
        const finalS = cs[a] + (s - cs[a]) * inf;
        const r = finalS / cs[a];
        out[a * 4] *= r;
        out[a * 4 + 1] *= r;
        out[a * 4 + 2] *= r;
      }
      return out;
    }
    case "limitRotation": {
      const cs = getMatrixScale(cur);
      const r00 = cur[0] / cs[0];
      const r10 = cur[1] / cs[0], r11 = cur[5] / cs[1], r12 = cur[9] / cs[2];
      const r20 = cur[2] / cs[0], r21 = cur[6] / cs[1], r22 = cur[10] / cs[2];
      // Extract XYZ Euler angles from normalized rotation matrix
      const sy = Math.max(-1, Math.min(1, -r20));
      let ey = Math.asin(sy);
      let ex = Math.atan2(r21, r22);
      let ez = Math.atan2(r10, r00);
      if (Math.abs(r20) > 0.9999) {
        ex = Math.atan2(-r12, r11);
        ez = 0;
      }
      const clamped: [number, number, number] = [ex, ey, ez];
      for (let a = 0; a < 3; a++) {
        if (k.use_limit[a]) {
          const cVal = Math.max(k.min[a], Math.min(k.max[a], clamped[a]));
          clamped[a] = clamped[a] + (cVal - clamped[a]) * inf;
        }
      }
      const rm = rotationMatrixFromEuler(clamped, 1);
      for (let col = 0; col < 3; col++) {
        out[col * 4] = rm[col * 4] * cs[col];
        out[col * 4 + 1] = rm[col * 4 + 1] * cs[col];
        out[col * 4 + 2] = rm[col * 4 + 2] * cs[col];
      }
      return out;
    }
    case "childOf": {
      if (!tar) return out;
      const invM = new Float32Array(k.inv_mat);
      const childMat = mat4Mul(mat4Mul(tar, invM), cur);
      for (let i = 0; i < 16; i++) {
        out[i] = cur[i] + (childMat[i] - cur[i]) * inf;
      }
      return out;
    }
    case "stretchTo": {
      if (!tar) return out;
      const dir: [number, number, number] = [
        tar[12] - cur[12],
        tar[13] - cur[13],
        tar[14] - cur[14],
      ];
      const dist = Math.hypot(dir[0], dir[1], dir[2]);
      if (dist < 1e-5) return out;
      const aim: [number, number, number] = [dir[0] / dist, dir[1] / dist, dir[2] / dist];
      const curY = normalize3([cur[4], cur[5], cur[6]]);
      const d = Math.max(-1, Math.min(1, dot3(curY, aim)));
      const angle = Math.acos(d) * inf;
      let res: Float32Array = new Float32Array(cur);
      if (angle > 1e-5) {
        let axis = cross3(curY, aim);
        const al = Math.hypot(axis[0], axis[1], axis[2]);
        axis = al > 1e-5 ? [axis[0] / al, axis[1] / al, axis[2] / al] : [0, 0, 1];
        const rot = axisAngleMat4(axis, angle);
        res = mat4Mul(rot, cur);
        res[12] = cur[12];
        res[13] = cur[13];
        res[14] = cur[14];
      }
      const stretch = dist / Math.max(k.org_length, 1e-4);
      const sY = 1 + (stretch - 1) * inf;
      const bulge = k.vol_mode === 3 ? 1.0 : Math.pow(Math.max(sY, 0.05), -0.5 * k.bulge);
      const sX = k.vol_mode === 2 ? 1.0 : bulge;
      const sZ = k.vol_mode === 1 ? 1.0 : bulge;
      for (let r = 0; r < 3; r++) {
        res[r] *= sX;
        res[4 + r] *= sY;
        res[8 + r] *= sZ;
      }
      return res;
    }
    case "floor": {
      if (!tar) return out;
      // minmax_flag: 0=+X, 1=+Y, 2=+Z, 3=-X, 4=-Y, 5=-Z
      const axis = k.minmax_flag % 3;
      const isNeg = k.minmax_flag >= 3;
      const floorVal = tar[12 + axis] + (isNeg ? -k.offset : k.offset);
      const curVal = cur[12 + axis];
      if (!isNeg && curVal < floorVal) {
        out[12 + axis] = curVal + (floorVal - curVal) * inf;
      } else if (isNeg && curVal > floorVal) {
        out[12 + axis] = curVal + (floorVal - curVal) * inf;
      }
      return out;
    }
    default:
      return out;
  }
}

function getChannelScalar(ch: TransformChannels, prop: string, idx: number): number {
  switch (prop) {
    case "location": return ch.location[idx] ?? 0;
    case "rotationEuler": return ch.rotationEuler[idx] ?? 0;
    case "rotationQuaternion": return ch.rotationQuaternion[idx] ?? 0;
    case "rotationAxisAngle": return ch.rotationAxisAngle[idx] ?? 0;
    case "scale": return ch.scale[idx] ?? 1;
    case "deltaLocation": return ch.deltaLocation[idx] ?? 0;
    case "deltaRotationEuler": return ch.deltaRotationEuler[idx] ?? 0;
    case "deltaScale": return ch.deltaScale[idx] ?? 1;
    default: return 0;
  }
}

function applyDriverValue(ch: TransformChannels, prop: string, idx: number, val: number): void {
  if (!Number.isFinite(val)) return;
  switch (prop) {
    case "location": if (idx < 3) ch.location[idx] = val; break;
    case "rotationEuler": if (idx < 3) ch.rotationEuler[idx] = val; break;
    case "rotationQuaternion": if (idx < 4) ch.rotationQuaternion[idx] = val; break;
    case "rotationAxisAngle": if (idx < 4) ch.rotationAxisAngle[idx] = val; break;
    case "scale": if (idx < 3) ch.scale[idx] = val; break;
    case "deltaLocation": if (idx < 3) ch.deltaLocation[idx] = val; break;
    case "deltaRotationEuler": if (idx < 3) ch.deltaRotationEuler[idx] = val; break;
    case "deltaScale": if (idx < 3) ch.deltaScale[idx] = val; break;
  }
}

/** Evaluates multi-track NLA strips in order with repeat, scale, blend-in/out, and Replace/Add/Sub/Mul. */
function applyNlaStripsToChannels(
  ch: TransformChannels,
  strips: NlaStripData[],
  actions: ActionData[],
  frame: number,
  targetKind: "object" | "poseBone",
  boneName?: string
): boolean {
  let anyApplied = false;
  for (const st of strips) {
    const act = actions[st.actionIndex];
    if (!act) continue;
    const stripLen = Math.max(st.end - st.start, 1e-4);
    if (frame < st.start && st.blendType !== 0) continue;
    const clampedFrame = Math.max(st.start, Math.min(st.end, frame));
    let weight = st.influence;
    if (st.blendIn > 1e-4 && clampedFrame < st.start + st.blendIn) {
      weight *= Math.max(0, (clampedFrame - st.start) / st.blendIn);
    }
    if (st.blendOut > 1e-4 && clampedFrame > st.end - st.blendOut) {
      weight *= Math.max(0, (st.end - clampedFrame) / st.blendOut);
    }
    if (weight <= 1e-5) continue;

    const actLen = Math.max(st.actionEnd - st.actionStart, 1e-4);
    const localT = (clampedFrame - st.start) / Math.max(st.scale, 1e-4);
    const repeatedT = st.repeat > 1.001 ? ((localT % actLen) + actLen) % actLen : Math.min(localT, actLen);
    const sampleFrame = st.actionStart + repeatedT;
    const _unused = stripLen;
    void _unused;

    for (const fc of act.fcurves) {
      if (targetKind === "object" && fc.target.kind !== "object") continue;
      if (targetKind === "poseBone" && (fc.target.kind !== "poseBone" || fc.target.bone_name !== boneName)) {
        continue;
      }
      const curVal = getChannelScalar(ch, fc.property, fc.arrayIndex);
      const stripVal = evaluateFCurve(fc, sampleFrame);
      let nextVal = stripVal;
      if (st.blendType === 1) {
        nextVal = curVal + stripVal * weight;
      } else if (st.blendType === 2) {
        nextVal = curVal - stripVal * weight;
      } else if (st.blendType === 3) {
        nextVal = curVal * (1 + (stripVal - 1) * weight);
      } else {
        nextVal = curVal + (stripVal - curVal) * weight;
      }
      applyDriverValue(ch, fc.property, fc.arrayIndex, nextVal);
      anyApplied = true;
    }
  }
  return anyApplied;
}

/** Evaluates a Blender ChannelDriver safely using `evaluateDriverExpression`. */
function evalDriver(drv: DriverData, frame: number, objectWorldZup: Float32Array[]): number {
  const vars: Record<string, number> = { frame };
  const varValues: number[] = [];

  for (const v of drv.variables) {
    let val = 0;
    if (v.targetObject !== null && v.targetObject >= 0 && v.targetObject < objectWorldZup.length) {
      const m = objectWorldZup[v.targetObject];
      if (v.transType <= 2) {
        val = m[12 + v.transType];
      } else if (v.transType <= 5) {
        const sc = getMatrixScale(m);
        const r00 = m[0] / sc[0], r10 = m[1] / sc[0], r20 = m[2] / sc[0];
        const r21 = m[6] / sc[1], r22 = m[10] / sc[2];
        if (v.transType === 3) val = Math.atan2(r21, r22);
        else if (v.transType === 4) val = Math.asin(Math.max(-1, Math.min(1, -r20)));
        else val = Math.atan2(r10, r00);
      } else {
        const sc = getMatrixScale(m);
        val = sc[v.transType - 6] ?? 1;
      }
    }
    vars[v.name] = val;
    varValues.push(val);
  }

  switch (drv.driverType) {
    case 0: // DRIVER_TYPE_AVERAGE
      return varValues.length ? varValues.reduce((a, b) => a + b, 0) / varValues.length : 0;
    case 1: // DRIVER_TYPE_PYTHON (Scripted)
      return evaluateDriverExpression(drv.expression, vars);
    case 2: // DRIVER_TYPE_SUM
      return varValues.reduce((a, b) => a + b, 0);
    case 3: // DRIVER_TYPE_MIN
      return varValues.length ? Math.min(...varValues) : 0;
    case 4: // DRIVER_TYPE_MAX
      return varValues.length ? Math.max(...varValues) : 0;
    default:
      return evaluateDriverExpression(drv.expression, vars);
  }
}
