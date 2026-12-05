import type {
  ActionData,
  ArmatureData,
  FCurveData,
  Keyframe,
  ManifestObject,
  TransformChannels,
  ViewerManifest,
} from "../types.js";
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

/** Evaluates a single F-Curve at `frame` with cubic Bezier / linear / constant interpolation. */
export function evaluateFCurve(fc: FCurveData, frame: number): number {
  const keys = fc.keys;
  const n = keys.length;
  if (n === 0) return 0;
  if (n === 1) return keys[0].co[1];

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
  /** Per-object world matrix in Blender Z-up space (for mesh-to-armature conversion). */
  objectWorldZup: Float32Array[];
}

/**
 * Evaluates object transforms and armature skinning palettes for any frame of a `ViewerManifest`.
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
    this.hasAnimation = this.actions.length > 0;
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
    const localZup: Float32Array[] = new Array(n);
    const hasAnimatedTransform = new Uint8Array(n);

    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      const ch = cloneChannels(obj.transform);
      let animated = false;
      if (obj.actionIndex !== null && this.actions[obj.actionIndex]) {
        const act = this.actions[obj.actionIndex];
        for (const fc of act.fcurves) {
          if (fc.target.kind === "object") {
            applyFCurveValue(ch, fc, evaluateFCurve(fc, frame));
            animated = true;
          }
        }
      }
      hasAnimatedTransform[i] = animated ? 1 : 0;
      localZup[i] = composeBlenderMatrix(ch);
    }

    // Resolve world matrices in Z-up space respecting parent hierarchy
    const worldZup: Array<Float32Array | null> = new Array(n).fill(null);
    const visiting = new Uint8Array(n);

    const resolveWorld = (idx: number): Float32Array => {
      if (worldZup[idx]) return worldZup[idx]!;
      const obj = this.objects[idx];
      if (visiting[idx]) {
        return new Float32Array(obj.restMatrixZup);
      }
      visiting[idx] = 1;
      let w: Float32Array;
      if (obj.parentIndex !== null && obj.parentIndex >= 0 && obj.parentIndex < n) {
        const pw = resolveWorld(obj.parentIndex);
        const pinv = new Float32Array(obj.parentInverse);
        w = mat4Mul(mat4Mul(pw, pinv), localZup[idx]);
      } else if (hasAnimatedTransform[idx]) {
        w = localZup[idx];
      } else {
        // Use Blender's saved world matrix for un-animated root objects to preserve exact static parity
        w = new Float32Array(obj.restMatrixZup);
      }
      visiting[idx] = 0;
      worldZup[idx] = w;
      return w;
    };

    const objectWorldZup: Float32Array[] = new Array(n);
    const objectWorldYup: Float32Array[] = new Array(n);
    const objectNormalMat: Float32Array[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const wz = resolveWorld(i);
      const wy = meshMatrixZupToYup(wz);
      objectWorldZup[i] = wz;
      objectWorldYup[i] = wy;
      objectNormalMat[i] = mat3NormalFromMat4(wy);
    }

    // Evaluate armature bone deformation matrices in armature Z-up space
    const armatureDeformZup = new Map<number, Float32Array[]>();
    for (let i = 0; i < n; i++) {
      const obj = this.objects[i];
      if (obj.armatureIndex === null || !this.armatures[obj.armatureIndex]) continue;
      const arm = this.armatures[obj.armatureIndex];
      const invs = this.restArmInv.get(obj.armatureIndex)!;
      const rels = this.relRest.get(obj.armatureIndex)!;

      // Start from rest pose channels
      const boneChannels = new Map<string, TransformChannels>();
      for (const pc of obj.pose) {
        boneChannels.set(pc.name, cloneChannels(pc.channels));
      }

      // Overlay Action F-Curves targeting pose bones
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
      const deformMats: Float32Array[] = new Array(boneCount);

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
        deformMats[bi] = mat4Mul(poseMats[bi], invs[bi]);
      }

      armatureDeformZup.set(i, deformMats);
    }

    return {
      objectWorldYup,
      objectNormalMat,
      armatureDeformZup,
      objectWorldZup,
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
