const DQS_GLSL_HELPERS = `
vec4 bvMat3ToQuat(mat3 m) {
  float tr = m[0][0] + m[1][1] + m[2][2];
  vec4 q;
  if (tr > 0.0) {
    float s = sqrt(tr + 1.0) * 2.0;
    q = vec4((m[1][2] - m[2][1]) / s, (m[2][0] - m[0][2]) / s, (m[0][1] - m[1][0]) / s, 0.25 * s);
  } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
    float s = sqrt(max(1.0 + m[0][0] - m[1][1] - m[2][2], 1e-6)) * 2.0;
    q = vec4(0.25 * s, (m[1][0] + m[0][1]) / s, (m[2][0] + m[0][2]) / s, (m[1][2] - m[2][1]) / s);
  } else if (m[1][1] > m[2][2]) {
    float s = sqrt(max(1.0 + m[1][1] - m[0][0] - m[2][2], 1e-6)) * 2.0;
    q = vec4((m[1][0] + m[0][1]) / s, 0.25 * s, (m[2][1] + m[1][2]) / s, (m[2][0] - m[0][2]) / s);
  } else {
    float s = sqrt(max(1.0 + m[2][2] - m[0][0] - m[1][1], 1e-6)) * 2.0;
    q = vec4((m[2][0] + m[0][2]) / s, (m[2][1] + m[1][2]) / s, 0.25 * s, (m[0][1] - m[1][0]) / s);
  }
  return normalize(q);
}

void bvMat4ToDualQuat(mat4 m, out vec4 qr, out vec4 qd) {
  mat3 rm = mat3(
    normalize(m[0].xyz + vec3(1e-8)),
    normalize(m[1].xyz + vec3(1e-8)),
    normalize(m[2].xyz + vec3(1e-8))
  );
  qr = bvMat3ToQuat(rm);
  vec3 t = m[3].xyz;
  qd = 0.5 * vec4(
    t.x * qr.w + t.y * qr.z - t.z * qr.y,
    -t.x * qr.z + t.y * qr.w + t.z * qr.x,
    t.x * qr.y - t.y * qr.x + t.z * qr.w,
    -t.x * qr.x - t.y * qr.y - t.z * qr.z
  );
}

vec3 bvQuatRotate(vec4 q, vec3 v) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
`;

/**
 * Per-instance attributes, one vec4 each (see INSTANCE_FLOATS in the renderer): the model
 * matrix, then the object style from setObjectStyle. aStyleColor: linear rgb, a = 1 to replace
 * the base colour. aStyleB: x = opacity, y = pick id (draw call index + 1). aHighlight: linear
 * rgb, a = 1 when highlighted.
 */
/**
 * Section planes (render space): a fragment with dot(n, p) > w for any plane is cut away. The
 * instance attribute aStyleB.z is 1 for objects whose cut is filled (see SECTION_FILL_GLSL).
 */
const CLIP_GLSL = `
uniform vec4 uClipPlanes[6];
uniform int uClipCount;
bool bvClipped(vec3 p) {
  for (int i = 0; i < 6; i++) {
    if (i >= uClipCount) break;
    if (dot(uClipPlanes[i].xyz, p) > uClipPlanes[i].w) return true;
  }
  return false;
}
`;

/**
 * Section fill (needs CLIP_GLSL and uCameraPos). A back face seen through the cut is the inside
 * of a solid, so it is drawn flat in the fill colour.
 */
const SECTION_FILL_GLSL = `
uniform vec3 uSectionFill; // sRGB
uniform mat4 uView;
uniform mat4 uProj;
// Depth of the cut in front of p (where its view ray enters the kept region), or -1 when no plane
// lies between the camera and p: a real back face, such as an open surface seen from behind.
// n is the normal of that plane.
float bvCutDepth(vec3 p, out vec3 n) {
  vec3 d = uProj[3][3] > 0.5 ? -vec3(uView[0][2], uView[1][2], uView[2][2]) : normalize(p - uCameraPos);
  float s = 1e30;
  n = vec3(0.0);
  for (int i = 0; i < 6; i++) {
    if (i >= uClipCount) break;
    float nd = -dot(uClipPlanes[i].xyz, d);
    if (nd > 1e-6) {
      float t = (uClipPlanes[i].w - dot(uClipPlanes[i].xyz, p)) / nd;
      if (t < s) { s = t; n = uClipPlanes[i].xyz; }
    }
  }
  if (s > 1e29) return -1.0;
  vec4 c = uProj * uView * vec4(p - d * max(s, 0.0), 1.0);
  if (c.w <= 0.0 || c.z < -c.w) return -1.0;
  return min(c.z / c.w * 0.5 + 0.5, 1.0);
}
`;

const INSTANCE_ATTRIBS = `layout(location = 6) in mat4 aModel;
layout(location = 10) in vec4 aStyleColor;
layout(location = 11) in vec4 aStyleB;
layout(location = 12) in vec4 aHighlight;
`;

export const MESH_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;
layout(location = 5) in vec4 aColor;
${INSTANCE_ATTRIBS}
uniform mat4 uView;
uniform mat4 uProj;
uniform vec3 uLocalMin;
uniform vec3 uLocalSize;
uniform int uSkinned;
uniform mat4 uBoneMatrices[64];

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vViewNormal;
out vec2 vUv;
out vec3 vLocalPos;
out vec3 vGeneratedPos;
out vec3 vLocalNormal;
out vec4 vColor;
flat out vec4 vStyleColor;
flat out vec4 vStyleB;
flat out vec4 vHighlight;
${DQS_GLSL_HELPERS}
void main() {
  vec4 localP = vec4(aPosition, 1.0);
  vec3 localN = aNormal;
  vStyleColor = aStyleColor;
  vStyleB = aStyleB;
  vHighlight = aHighlight;

  if (uSkinned == 2) {
    // True Dual-Quaternion Skinning (ARM_DEF_QUATERNION / Preserve Volume)
    ivec4 j = clamp(ivec4(aJoints + 0.5), ivec4(0), ivec4(63));
    vec4 r0, d0, r1, d1, r2, d2, r3, d3;
    bvMat4ToDualQuat(uBoneMatrices[j.x], r0, d0);
    bvMat4ToDualQuat(uBoneMatrices[j.y], r1, d1);
    bvMat4ToDualQuat(uBoneMatrices[j.z], r2, d2);
    bvMat4ToDualQuat(uBoneMatrices[j.w], r3, d3);
    float s1 = dot(r0, r1) < 0.0 ? -1.0 : 1.0;
    float s2 = dot(r0, r2) < 0.0 ? -1.0 : 1.0;
    float s3 = dot(r0, r3) < 0.0 ? -1.0 : 1.0;
    vec4 br = aWeights.x * r0 + aWeights.y * s1 * r1 + aWeights.z * s2 * r2 + aWeights.w * s3 * r3;
    vec4 bd = aWeights.x * d0 + aWeights.y * s1 * d1 + aWeights.z * s2 * d2 + aWeights.w * s3 * d3;
    float lenR = max(length(br), 1e-6);
    br /= lenR;
    bd /= lenR;
    vec3 trans = 2.0 * (br.w * bd.xyz - bd.w * br.xyz + cross(br.xyz, bd.xyz));
    localP = vec4(bvQuatRotate(br, aPosition) + trans, 1.0);
    localN = bvQuatRotate(br, aNormal);
  } else if (uSkinned != 0) {
    ivec4 j = clamp(ivec4(aJoints + 0.5), ivec4(0), ivec4(63));
    mat4 skinMat =
      aWeights.x * uBoneMatrices[j.x] +
      aWeights.y * uBoneMatrices[j.y] +
      aWeights.z * uBoneMatrices[j.z] +
      aWeights.w * uBoneMatrices[j.w];
    localP = skinMat * localP;
    localN = mat3(skinMat) * localN;
  }

  // Convert local Y-up back to Blender Z-up for TexCoord.Object / Generated / Normal
  vec3 zupPos = vec3(aPosition.x, -aPosition.z, aPosition.y);
  vec3 zupMin = vec3(uLocalMin.x, -(uLocalMin.z + uLocalSize.z), uLocalMin.y);
  vec3 zupSize = max(vec3(uLocalSize.x, uLocalSize.z, uLocalSize.y), vec3(1e-5));
  vLocalPos = zupPos;
  vGeneratedPos = clamp((zupPos - zupMin) / zupSize, 0.0, 1.0);
  vLocalNormal = normalize(vec3(localN.x, -localN.z, localN.y) + vec3(1e-8));

  vec4 worldPos = aModel * localP;
  vWorldPos = worldPos.xyz;
  mat3 m3 = mat3(aModel);
  mat3 normalMat = abs(determinant(m3)) > 1e-12 ? transpose(inverse(m3)) : m3;
  vec3 wn = normalize(normalMat * localN);
  vWorldNormal = wn;
  vViewNormal = normalize(mat3(uView) * wn);
  vUv = aUv;
  vColor = aColor;
  gl_Position = uProj * uView * worldPos;
}
`;

export const SHADOW_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;
layout(location = 6) in mat4 aModel;

uniform mat4 uLightSpaceMat;
uniform int uSkinned;
uniform mat4 uBoneMatrices[64];
out vec3 vWorldPos;
${DQS_GLSL_HELPERS}
void main() {
  vec4 localP = vec4(aPosition, 1.0);
  if (uSkinned == 2) {
    ivec4 j = clamp(ivec4(aJoints + 0.5), ivec4(0), ivec4(63));
    vec4 r0, d0, r1, d1, r2, d2, r3, d3;
    bvMat4ToDualQuat(uBoneMatrices[j.x], r0, d0);
    bvMat4ToDualQuat(uBoneMatrices[j.y], r1, d1);
    bvMat4ToDualQuat(uBoneMatrices[j.z], r2, d2);
    bvMat4ToDualQuat(uBoneMatrices[j.w], r3, d3);
    float s1 = dot(r0, r1) < 0.0 ? -1.0 : 1.0;
    float s2 = dot(r0, r2) < 0.0 ? -1.0 : 1.0;
    float s3 = dot(r0, r3) < 0.0 ? -1.0 : 1.0;
    vec4 br = aWeights.x * r0 + aWeights.y * s1 * r1 + aWeights.z * s2 * r2 + aWeights.w * s3 * r3;
    vec4 bd = aWeights.x * d0 + aWeights.y * s1 * d1 + aWeights.z * s2 * d2 + aWeights.w * s3 * d3;
    float lenR = max(length(br), 1e-6);
    br /= lenR;
    bd /= lenR;
    vec3 trans = 2.0 * (br.w * bd.xyz - bd.w * br.xyz + cross(br.xyz, bd.xyz));
    localP = vec4(bvQuatRotate(br, aPosition) + trans, 1.0);
  } else if (uSkinned != 0) {
    ivec4 j = clamp(ivec4(aJoints + 0.5), ivec4(0), ivec4(63));
    mat4 skinMat =
      aWeights.x * uBoneMatrices[j.x] +
      aWeights.y * uBoneMatrices[j.y] +
      aWeights.z * uBoneMatrices[j.z] +
      aWeights.w * uBoneMatrices[j.w];
    localP = skinMat * localP;
  }
  vec4 worldPos = aModel * localP;
  vWorldPos = worldPos.xyz;
  gl_Position = uLightSpaceMat * worldPos;
}
`;

export const SHADOW_FRAG = `#version 300 es
precision highp float;
in vec3 vWorldPos;
${CLIP_GLSL}
void main() {
  if (bvClipped(vWorldPos)) discard;
}
`;

export const SKY_VERT = `#version 300 es
precision highp float;
out vec2 vNdc;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vNdc = pos;
  gl_Position = vec4(pos, 0.9999, 1.0);
}
`;

export const SKY_FRAG = `#version 300 es
precision highp float;
in vec2 vNdc;
uniform mat4 uInvViewProj;
uniform vec3 uCameraPos;
uniform vec3 uSunDir;
uniform float uStrength;
uniform int uHasEnvMap;
uniform int uEnvIsHdr;
uniform sampler2D uEnvMap;
uniform int uOutputLinear;
out vec4 fragColor;

const float PI = 3.14159265359;

vec2 dirToEquirectUv(vec3 d) {
  float phi = atan(d.z, d.x);
  float theta = acos(clamp(d.y, -1.0, 1.0));
  return vec2(phi / (2.0 * PI) + 0.5, theta / PI);
}

void main() {
  vec4 farW = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 dir = normalize(farW.xyz / max(farW.w, 1e-5) - uCameraPos);
  vec3 sky;
  if (uHasEnvMap != 0) {
    vec3 s = textureLod(uEnvMap, dirToEquirectUv(dir), 0.0).rgb;
    if (uEnvIsHdr == 0) s = pow(max(s, vec3(0.0)), vec3(2.2));
    sky = s * clamp(uStrength, 0.0, 10.0);
  } else {
    float h = clamp(dir.y, -1.0, 1.0);
    vec3 ground = vec3(0.16, 0.17, 0.19);
    vec3 horizon = vec3(0.72, 0.80, 0.88);
    vec3 zenith = vec3(0.14, 0.34, 0.74);
    sky = h >= 0.0
      ? mix(horizon, zenith, pow(h, 0.58))
      : mix(horizon * 0.65, ground, pow(-h, 0.45));
    vec3 sunD = normalize(uSunDir);
    float sunCos = max(dot(dir, sunD), 0.0);
    sky += vec3(1.0, 0.82, 0.58) * pow(sunCos, 12.0) * 0.35;
    sky += vec3(2.4, 2.2, 1.9) * smoothstep(0.9985, 0.9996, sunCos);
    sky *= clamp(uStrength, 0.1, 4.0);
  }
  if (uOutputLinear == 0) {
    sky = clamp((sky * (2.51 * sky + 0.03)) / (sky * (2.43 * sky + 0.59) + 0.14), 0.0, 1.0);
    sky = pow(sky, vec3(1.0 / 2.2));
  }
  fragColor = vec4(sky, 1.0);
}
`;

export const POST_VERT = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export const BLOOM_EXTRACT_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSceneTex;
uniform float uThreshold;
out vec4 fragColor;

void main() {
  vec3 c = texture(uSceneTex, vUv).rgb;
  float lum = max(max(c.r, c.g), c.b);
  float soft = clamp((lum - uThreshold + 0.35) / 0.7, 0.0, 1.0);
  float contrib = max(lum - uThreshold, 0.0) + soft * soft * 0.18;
  fragColor = vec4(c * (contrib / max(lum, 1e-4)), 1.0);
}
`;

export const BLOOM_BLUR_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 fragColor;

void main() {
  vec2 texel = 1.0 / vec2(textureSize(uTex, 0));
  vec3 acc = texture(uTex, vUv).rgb * 0.227027;
  acc += (texture(uTex, vUv + uDir * texel * 1.384615).rgb + texture(uTex, vUv - uDir * texel * 1.384615).rgb) * 0.316216;
  acc += (texture(uTex, vUv + uDir * texel * 3.230769).rgb + texture(uTex, vUv - uDir * texel * 3.230769).rgb) * 0.070270;
  fragColor = vec4(acc, 1.0);
}
`;

export const POST_FRAG = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uSceneTex;
uniform sampler2D uBloomTex;
uniform float uBloomIntensity;
uniform float uExposure;
uniform int uToneMap;
out vec4 fragColor;

// Clean-room AgX tone-mapping approximation (Blender 4.0+ style highlight desaturation)
vec3 agxDefaultContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return + 15.5     * x4 * x2
         - 40.14    * x4 * x
         + 31.96    * x4
         - 6.868    * x2 * x
         + 0.4298   * x2
         + 0.1191   * x
         - 0.00232;
}

vec3 toneMapAgX(vec3 val) {
  const mat3 agxInset = mat3(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agxOutset = mat3(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116
  );
  val = max(val, vec3(1e-6));
  val = agxInset * val;
  const float minEv = -12.47393;
  const float maxEv = 4.026069;
  val = clamp(log2(val), minEv, maxEv);
  val = (val - minEv) / (maxEv - minEv);
  val = agxDefaultContrastApprox(val);
  val = agxOutset * val;
  return clamp(val, 0.0, 1.0);
}

vec3 toneMapAces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 toneMapFilmic(vec3 x) {
  vec3 a = max(vec3(0.0), x - 0.004);
  vec3 r = (a * (6.2 * a + 0.5)) / (a * (6.2 * a + 1.7) + 0.06);
  return pow(clamp(r, 0.0, 1.0), vec3(2.2));
}

void main() {
  vec3 col = texture(uSceneTex, vUv).rgb;
  if (uBloomIntensity > 0.001) {
    col += texture(uBloomTex, vUv).rgb * uBloomIntensity;
  }
  col *= pow(2.0, uExposure);

  if (uToneMap == 0) {
    // AgX polynomial already outputs display sRGB-encoded values
    col = toneMapAgX(col);
  } else if (uToneMap == 1) {
    col = pow(toneMapAces(col), vec3(1.0 / 2.2));
  } else if (uToneMap == 2) {
    col = pow(toneMapFilmic(col), vec3(1.0 / 2.2));
  } else {
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  }
  fragColor = vec4(col, 1.0);
}
`;

/**
 * Blender Workbench-inspired Studio MatCap Clay shader with screen-space curvature cavity
 * and subtle Fresnel silhouette rim so untextured or Cycles-heavy .blend scenes look crisp.
 */
export const CLAY_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vViewNormal;
in vec2 vUv;
flat in vec4 vStyleColor;
flat in vec4 vStyleB;
flat in vec4 vHighlight;

uniform vec3 uCameraPos;
uniform vec3 uBaseTint;
${CLIP_GLSL}
${SECTION_FILL_GLSL}

out vec4 fragColor;

void main() {
  if (bvClipped(vWorldPos)) discard;
  vec3 cutN;
  if (!gl_FrontFacing && vStyleB.z > 0.5 && bvCutDepth(vWorldPos, cutN) >= 0.0) {
    vec3 fill = uSectionFill;
    if (vHighlight.a > 0.5) fill = mix(fill, pow(vHighlight.rgb, vec3(1.0 / 2.2)), 0.5);
    fragColor = vec4(fill, 1.0);
    return;
  }
  vec3 vn = normalize(vViewNormal);
  if (!gl_FrontFacing) vn = -vn;

  vec3 wn = normalize(vWorldNormal);
  if (!gl_FrontFacing) wn = -wn;

  vec3 keyDir = normalize(vec3(0.45, 0.70, 0.55));
  vec3 fillDir = normalize(vec3(-0.65, 0.25, 0.40));
  vec3 rimDir = normalize(vec3(0.0, 0.45, -0.88));

  float ndlFill = max(dot(vn, fillDir), 0.0);
  float hemi = vn.y * 0.5 + 0.5;

  float wrapKey = max((dot(vn, keyDir) + 0.25) / 1.25, 0.0);
  vec3 clayBase = vStyleColor.a > 0.5 ? vStyleColor.rgb : uBaseTint;
  vec3 warmKey = vec3(1.02, 0.98, 0.93) * wrapKey * 0.72;
  vec3 coolFill = vec3(0.58, 0.68, 0.84) * ndlFill * 0.26;
  vec3 dome = mix(vec3(0.14, 0.15, 0.18), vec3(0.30, 0.31, 0.34), hemi);

  vec3 halfKey = normalize(keyDir + vec3(0.0, 0.0, 1.0));
  float spec = pow(max(dot(vn, halfKey), 0.0), 32.0) * 0.16;

  float fresnel = pow(1.0 - max(vn.z, 0.0), 3.0);
  float rim = fresnel * (0.14 + 0.12 * max(dot(vn, rimDir) * 0.5 + 0.5, 0.0));

  vec3 dnx = dFdx(vn);
  vec3 dny = dFdy(vn);
  float curvature = clamp((dnx.x + dny.y) * 1.4, -0.25, 0.25);

  vec3 col = clayBase * (dome + warmKey + coolFill) + vec3(spec + rim);
  col *= (1.0 + curvature * 0.28);

  col = col / (col + vec3(0.15));
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  if (vHighlight.a > 0.5) col = mix(col, pow(vHighlight.rgb, vec3(1.0 / 2.2)), 0.5);
  fragColor = vec4(col, vStyleB.x);
}
`;

const PBR_SHARED_FUNCTIONS = `
const float PI = 3.14159265359;

// Per-object highlight (a tint toward its colour) and opacity, from setObjectStyle.
vec4 bvApplyObjectStyle(vec4 c, vec4 highlight, float opacity) {
  if (highlight.a > 0.5) {
    vec3 h = uOutputLinear == 0 ? pow(highlight.rgb, vec3(1.0 / 2.2)) : highlight.rgb;
    c.rgb = mix(c.rgb, h, 0.5);
  }
  c.a = (uMatBlended != 0 ? c.a : 1.0) * opacity;
  return c;
}

float D_GGX(float ndh, float a2) {
  float d = (ndh * ndh) * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-6);
}

float G_SchlickGGX(float ndx, float k) {
  return ndx / max(ndx * (1.0 - k) + k, 1e-6);
}

vec3 F_Schlick(float cosTheta, vec3 f0) {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float bv_fresnel(vec3 N, vec3 V, float ior) {
  float cosT = clamp(abs(dot(N, V)), 0.0, 1.0);
  float f0 = (ior - 1.0) / (ior + 1.0);
  f0 = f0 * f0;
  return f0 + (1.0 - f0) * pow(1.0 - cosT, 5.0);
}

// Shadow lookup: 2x2 hardware-filtered (bilinear) PCF taps, a smooth 3x3-texel tent. params: (texel size in world units, 1 / depth range), zero for
// perspective lights. geomN is the surface normal before normal mapping, facing the viewer.
float sampleShadowPcf(sampler2DShadow shadowMap, mat4 lightMat, vec4 params, vec3 worldPos, vec3 geomN, vec3 L) {
  float nl = dot(geomN, L);
  float ndl = clamp(nl, 0.0, 1.0);
  vec3 p = worldPos;
  float bias;
  if (params.x > 0.0) {
    // Orthographic (sun, studio key): offset toward the lit side of the surface by 2.5 texels x
    // sin(angle to the light), which clears the depth slope across the PCF footprint, plus half a
    // texel of depth. Both scale with the texel, so a 120 mm stick or a course resting on a course
    // still shadows. (Toward the lit side keeps thin surfaces lit from behind, for translucency.)
    p += geomN * (sign(nl) * params.x * 2.5 * sqrt(1.0 - min(nl * nl, 1.0)));
    bias = params.x * 0.5 * params.y;
  } else {
    bias = max(0.004 * (1.0 - ndl), 0.0012);
  }
  vec4 ls = lightMat * vec4(p, 1.0);
  vec3 proj = ls.xyz / max(ls.w, 1e-5) * 0.5 + 0.5;
  if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
    return 1.0;
  }
  vec2 texel = 0.5 / vec2(textureSize(shadowMap, 0));
  float z = proj.z - bias;
  float lit = texture(shadowMap, vec3(proj.xy + vec2(-texel.x, -texel.y), z))
    + texture(shadowMap, vec3(proj.xy + vec2(texel.x, -texel.y), z))
    + texture(shadowMap, vec3(proj.xy + vec2(-texel.x, texel.y), z))
    + texture(shadowMap, vec3(proj.xy + vec2(texel.x, texel.y), z));
  return mix(0.20, 1.0, lit * 0.25);
}

vec3 sampleStudioEnv(vec3 dir, float roughness, vec3 worldTint) {
  if (uHasEnvMap != 0) {
    float phi = atan(dir.z, dir.x);
    float theta = acos(clamp(dir.y, -1.0, 1.0));
    vec2 uv = vec2(phi / (2.0 * PI) + 0.5, theta / PI);
    float lod = clamp(roughness, 0.0, 1.0) * uEnvMaxMip;
    vec3 s = textureLod(uEnvMap, uv, lod).rgb;
    if (uEnvIsHdr == 0) s = pow(max(s, vec3(0.0)), vec3(2.2));
    return s * clamp(uEnvStrength, 0.0, 10.0);
  }
  float y = dir.y;
  vec3 ground = mix(vec3(0.09, 0.095, 0.11), worldTint * 0.35, 0.45);
  vec3 horizon = mix(vec3(0.32, 0.34, 0.38), worldTint * 0.95, 0.55);
  vec3 zenith = mix(vec3(0.55, 0.62, 0.74), worldTint * 1.35, 0.55);

  vec3 env = y >= 0.0
    ? mix(horizon, zenith, pow(clamp(y, 0.0, 1.0), 0.7))
    : mix(horizon, ground, pow(clamp(-y, 0.0, 1.0), 0.55));

  float sharp = mix(36.0, 2.0, roughness * roughness);
  vec3 box1 = normalize(vec3(0.55, 0.72, 0.42));
  vec3 box2 = normalize(vec3(-0.72, 0.42, -0.55));
  float s1 = pow(max(dot(dir, box1), 0.0), sharp);
  float s2 = pow(max(dot(dir, box2), 0.0), sharp * 0.7);
  env += vec3(1.55, 1.48, 1.38) * s1 * mix(1.0, 0.28, roughness);
  env += vec3(0.70, 0.85, 1.10) * s2 * mix(0.7, 0.22, roughness);
  return env;
}

vec3 perturbNormalFromColor(vec3 N, vec3 pos, vec2 uv, vec3 mapColor, float strength) {
  vec3 mapN = (mapColor * 2.0 - 1.0) * vec3(strength, strength, 1.0);
  vec3 dp1 = dFdx(pos);
  vec3 dp2 = dFdy(pos);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  mat3 TBN = mat3(T * invmax, B * invmax, N);
  return normalize(TBN * mapN);
}

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

struct BVSurface {
  vec4 baseColor;
  float metallic;
  float roughness;
  vec3 emissive;
  float alpha;
  float coatWeight;
  float coatRoughness;
  float transmission;
  float ior;
  float subsurfaceWeight;
  vec3 subsurfaceRadius;
  float subsurfaceScale;
  float sheenWeight;
  float isVolume;
  float volumeDensity;
  vec3 volumeColor;
  vec3 volumeEmission;
  float volumeAnisotropy;
  vec3 normal;
};

float hgPhase(float cosTheta, float g) {
  float g2 = g * g;
  float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.05);
  return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

vec4 shadePbrSurface(
  BVSurface s,
  vec3 worldPos,
  vec3 camPos,
  vec3 worldTint,
  int shadowLightIdx0,
  int shadowLightIdx1,
  sampler2DShadow shadowMap0,
  sampler2DShadow shadowMap1,
  vec3 geomN,
  int lightCount,
  vec4 lightPosDir[4],
  vec4 lightColorEnergy[4],
  vec4 lightSpotDirCos[4],
  float lightSpotInner[4]
) {
  vec3 N = normalize(s.normal);
  vec3 V = normalize(camPos - worldPos);
  float ndv = max(dot(N, V), 0.001);

  // Volume Shader path (Beer-Lambert optical depth + Henyey-Greenstein scattering + emission)
  if (s.isVolume > 0.5) {
    float density = max(s.volumeDensity, 0.0);
    float tau = density * mix(0.28, 1.0, ndv) * 1.35;
    float volAlpha = clamp(1.0 - exp(-tau), 0.0, 0.96);
    vec3 scatter = s.volumeColor * sampleStudioEnv(N, 0.9, worldTint) * 0.45;
    float g = clamp(s.volumeAnisotropy, -0.9, 0.9);
    for (int i = 0; i < 4; i++) {
      if (i >= lightCount) break;
      vec4 pd = lightPosDir[i];
      vec4 ce = lightColorEnergy[i];
      vec3 L = (pd.w > 0.5 && pd.w < 1.5) ? normalize(pd.xyz) : normalize(pd.xyz - worldPos);
      float atten = (pd.w > 0.5 && pd.w < 1.5)
        ? clamp(ce.w, 0.0, 6.0) * 0.52
        : log2(1.0 + max(ce.w, 0.0)) * 0.6 / (1.0 + dot(pd.xyz - worldPos, pd.xyz - worldPos) * 0.14);
      float phase = hgPhase(dot(V, -L), g) * 4.0;
      scatter += s.volumeColor * ce.rgb * atten * clamp(phase, 0.15, 2.5);
    }
    vec3 vcol = scatter * volAlpha + s.volumeEmission * (0.45 + 0.55 * volAlpha);
    if (uOutputLinear == 0) {
      vcol = acesToneMap(vcol);
      vcol = pow(vcol, vec3(1.0 / 2.2));
    }
    return vec4(vcol, max(volAlpha, length(s.volumeEmission) > 0.01 ? 0.25 : 0.0));
  }

  vec4 albedo = s.baseColor;
  float metallic = clamp(s.metallic, 0.0, 1.0);
  float roughness = clamp(s.roughness, 0.04, 1.0);
  float coatWeight = clamp(s.coatWeight, 0.0, 1.0);
  float coatRoughness = clamp(s.coatRoughness, 0.02, 1.0);
  float transmission = clamp(s.transmission, 0.0, 1.0);
  float ior = max(s.ior, 1.0);
  float sssW = clamp(s.subsurfaceWeight, 0.0, 1.0);
  vec3 sssRad = clamp(s.subsurfaceRadius, vec3(0.05), vec3(2.0));
  float sssScale = clamp(s.subsurfaceScale, 0.0, 5.0);
  float sheenW = clamp(s.sheenWeight, 0.0, 1.0);

  float dielecF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
  vec3 f0 = mix(vec3(dielecF0), albedo.rgb, metallic);
  float a = roughness * roughness;
  float a2 = a * a;
  float k = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;

  float ca = coatRoughness * coatRoughness;
  float ca2 = ca * ca;
  float ck = ((coatRoughness + 1.0) * (coatRoughness + 1.0)) * 0.125;

  vec3 Lo = vec3(0.0);

  // Studio key directional light (shadowed when no scene lights exist)
  vec3 studioL = normalize(vec3(0.52, 0.78, 0.45));
  {
    vec3 H = normalize(V + studioL);
    float rawNdl = dot(N, studioL);
    float ndl = max(rawNdl, 0.0);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);
    float D = D_GGX(ndh, a2);
    float G = G_SchlickGGX(ndv, k) * G_SchlickGGX(ndl, k);
    vec3 F = F_Schlick(hdv, f0);
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
    vec3 diffTerm = kD * albedo.rgb / PI * ndl;
    if (sssW > 0.001) {
      vec3 wrap = clamp((vec3(rawNdl) + sssRad * (0.45 + sssScale)) / (vec3(1.0) + sssRad * (0.45 + sssScale)), 0.0, 1.0);
      float back = pow(clamp(dot(V, -(studioL + N * 0.45)), 0.0, 1.0), 3.0);
      vec3 sssDiff = kD * albedo.rgb / PI * (wrap + sssRad * back * (0.4 + sssScale * 1.6));
      diffTerm = mix(diffTerm, sssDiff, sssW);
    }
    vec3 coatSpec = vec3(0.0);
    if (coatWeight > 0.001) {
      float cD = D_GGX(ndh, ca2);
      float cG = G_SchlickGGX(ndv, ck) * G_SchlickGGX(ndl, ck);
      float cF = F_Schlick(hdv, vec3(0.04)).r;
      coatSpec = vec3(coatWeight * (cD * cG * cF) / max(4.0 * ndv * ndl, 0.001));
    }
    float sh = (lightCount == 0 && shadowLightIdx0 == -2)
      ? sampleShadowPcf(shadowMap0, uLightSpaceMat0, uShadowParams0, worldPos, geomN, studioL)
      : 1.0;
    float studioScale = (lightCount == 0) ? 1.0 : 0.35;
    Lo += (diffTerm + (spec + coatSpec) * ndl) * vec3(1.55, 1.50, 1.44) * studioScale * sh;
  }

  for (int i = 0; i < 4; i++) {
    if (i >= lightCount) break;
    vec4 pd = lightPosDir[i];
    vec4 ce = lightColorEnergy[i];
    vec4 sd = lightSpotDirCos[i];
    vec3 L;
    float atten = 1.0;
    if (pd.w > 0.5 && pd.w < 1.5) {
      // SUN
      L = normalize(pd.xyz);
      atten = clamp(ce.w, 0.0, 6.0) * 0.52;
    } else {
      vec3 toL = pd.xyz - worldPos;
      float dist2 = max(dot(toL, toL), 0.25);
      L = normalize(toL);
      float power = log2(1.0 + max(ce.w, 0.0)) * 0.65;
      atten = power / (1.0 + dist2 * 0.16);
      if (pd.w > 1.5 && pd.w < 2.5) {
        // SPOT cone with smooth spot_blend penumbra
        float cosAng = dot(-L, normalize(sd.xyz));
        float outerC = sd.w;
        float innerC = max(lightSpotInner[i], outerC + 0.001);
        atten *= smoothstep(outerC, innerC, cosAng);
      } else if (pd.w > 2.5) {
        // AREA directional hemisphere lobe
        float cosArea = max(dot(-L, normalize(sd.xyz)), 0.0);
        atten *= (0.25 + 0.75 * cosArea);
      }
    }

    float rawNdl = dot(N, L);
    float ndl = max(rawNdl, 0.0);
    float sh = 1.0;
    if (i == shadowLightIdx0) {
      sh = sampleShadowPcf(shadowMap0, uLightSpaceMat0, uShadowParams0, worldPos, geomN, L);
    } else if (i == shadowLightIdx1) {
      sh = sampleShadowPcf(shadowMap1, uLightSpaceMat1, uShadowParams1, worldPos, geomN, L);
    }

    vec3 H = normalize(V + L);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);
    float D = D_GGX(ndh, a2);
    float G = G_SchlickGGX(ndv, k) * G_SchlickGGX(ndl, k);
    vec3 F = F_Schlick(hdv, f0);
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);
    vec3 diffTerm = kD * albedo.rgb / PI * ndl;
    if (sssW > 0.001) {
      vec3 wrap = clamp((vec3(rawNdl) + sssRad * (0.45 + sssScale)) / (vec3(1.0) + sssRad * (0.45 + sssScale)), 0.0, 1.0);
      float back = pow(clamp(dot(V, -(L + N * 0.45)), 0.0, 1.0), 3.0);
      vec3 sssDiff = kD * albedo.rgb / PI * (wrap + sssRad * back * (0.45 + sssScale * 1.8));
      diffTerm = mix(diffTerm, sssDiff, sssW);
    }
    vec3 coatSpec = vec3(0.0);
    if (coatWeight > 0.001) {
      float cD = D_GGX(ndh, ca2);
      float cG = G_SchlickGGX(ndv, ck) * G_SchlickGGX(ndl, ck);
      float cF = F_Schlick(hdv, vec3(0.04)).r;
      coatSpec = vec3(coatWeight * (cD * cG * cF) / max(4.0 * ndv * ndl, 0.001));
    }
    Lo += (diffTerm + (spec + coatSpec) * ndl) * ce.rgb * atten * sh;
  }

  vec3 R = reflect(-V, N);
  vec3 F_ibl = F_Schlick(ndv, f0);
  vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic) * (1.0 - transmission);
  vec3 irradiance = sampleStudioEnv(N, 0.92, worldTint);
  vec3 prefiltered = sampleStudioEnv(R, roughness, worldTint);
  vec3 ambient = kD_ibl * albedo.rgb * irradiance * 0.85 + prefiltered * F_ibl * (1.0 - roughness * 0.45);

  if (sssW > 0.001) {
    ambient += albedo.rgb * sssRad * irradiance * sssW * 0.22;
  }
  if (sheenW > 0.001) {
    float sheenTerm = pow(1.0 - ndv, 4.0) * sheenW;
    ambient += mix(vec3(1.0), albedo.rgb, 0.65) * irradiance * sheenTerm * 0.85;
  }
  if (coatWeight > 0.001) {
    vec3 coatEnv = sampleStudioEnv(R, coatRoughness, worldTint);
    float cF = F_Schlick(ndv, vec3(0.04)).r;
    ambient += coatEnv * cF * coatWeight * 1.15;
  }

  float outAlpha = albedo.a;
  if (transmission > 0.01) {
    vec3 refrDir = refract(-V, N, 1.0 / max(ior, 1.01));
    if (dot(refrDir, refrDir) < 1e-4) refrDir = R;
    vec3 refrEnv = sampleStudioEnv(normalize(refrDir), roughness * 0.5, worldTint);
    float fr = bv_fresnel(N, V, max(ior, 1.01));
    ambient += refrEnv * albedo.rgb * transmission * (1.0 - fr) * 0.85;
    outAlpha = mix(albedo.a, clamp(0.18 + fr * 0.82, 0.15, 0.95), transmission);
  }

  vec3 color = ambient + Lo + s.emissive;
  if (uOutputLinear == 0) {
    color = acesToneMap(color);
    color = pow(color, vec3(1.0 / 2.2));
  }
  return vec4(color, outAlpha);
}
`;

export const PBR_FRAG = `#version 300 es
precision highp float;
precision highp sampler2DShadow;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vViewNormal;
in vec2 vUv;
in vec4 vColor;
flat in vec4 vStyleColor;
flat in vec4 vStyleB;
flat in vec4 vHighlight;
uniform mat4 uLightSpaceMat0;
uniform mat4 uLightSpaceMat1;
uniform vec4 uShadowParams0;
uniform vec4 uShadowParams1;

uniform vec3 uCameraPos;
uniform vec4 uBaseColor;
uniform float uMetallic;
uniform float uRoughness;
uniform vec3 uEmissive;
uniform float uCoatWeight;
uniform float uCoatRoughness;
uniform float uTransmission;
uniform float uIor;
uniform float uSubsurfaceWeight;
uniform vec3 uSubsurfaceRadius;
uniform float uSubsurfaceScale;
uniform float uSheenWeight;
uniform float uIsVolume;
uniform float uVolumeDensity;
uniform vec3 uVolumeColor;
uniform vec3 uVolumeEmission;
uniform float uVolumeAnisotropy;
uniform vec3 uWorldColor;
uniform int uShadowLightIdx0;
uniform int uShadowLightIdx1;
uniform sampler2DShadow uShadowMap0;
uniform sampler2DShadow uShadowMap1;
uniform int uHasEnvMap;
uniform int uEnvIsHdr;
uniform float uEnvStrength;
uniform float uEnvMaxMip;
uniform sampler2D uEnvMap;
uniform int uOutputLinear;
uniform int uMatBlended; // material alpha counts; opaque materials ignore texture alpha
${CLIP_GLSL}
${SECTION_FILL_GLSL}

uniform int uHasBaseColorTex;
uniform sampler2D uBaseColorTex;
uniform int uHasMetallicTex;
uniform sampler2D uMetallicTex;
uniform int uHasRoughnessTex;
uniform sampler2D uRoughnessTex;
uniform int uHasNormalTex;
uniform sampler2D uNormalTex;
uniform int uHasEmissiveTex;
uniform sampler2D uEmissiveTex;

uniform int uLightCount;
uniform vec4 uLightPosDir[4];
uniform vec4 uLightColorEnergy[4];
uniform vec4 uLightSpotDirCos[4];
uniform float uLightSpotInner[4];

out vec4 fragColor;

${PBR_SHARED_FUNCTIONS}

void main() {
  if (bvClipped(vWorldPos)) discard;
  vec3 cutN;
  if (!gl_FrontFacing && vStyleB.z > 0.5 && bvCutDepth(vWorldPos, cutN) >= 0.0) {
    vec3 fill = uOutputLinear != 0 ? pow(uSectionFill, vec3(2.2)) : uSectionFill;
    fragColor = bvApplyObjectStyle(vec4(fill, 1.0), vHighlight, 1.0);
    return;
  }
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 Ng = N;

  vec2 texUv = vec2(vUv.x, 1.0 - vUv.y);
  if (uHasNormalTex != 0) {
    N = perturbNormalFromColor(N, vWorldPos, texUv, texture(uNormalTex, texUv).xyz, 1.0);
  }

  BVSurface s;
  s.baseColor = uBaseColor;
  if (uHasBaseColorTex != 0) {
    vec4 t = texture(uBaseColorTex, texUv);
    s.baseColor.rgb *= pow(t.rgb, vec3(2.2));
    s.baseColor.a *= t.a;
  }
  s.metallic = uMetallic;
  if (uHasMetallicTex != 0) s.metallic *= texture(uMetallicTex, texUv).r;
  s.roughness = uRoughness;
  if (uHasRoughnessTex != 0) s.roughness *= texture(uRoughnessTex, texUv).r;
  s.emissive = uEmissive;
  if (uHasEmissiveTex != 0) s.emissive += pow(texture(uEmissiveTex, texUv).rgb, vec3(2.2));
  s.alpha = s.baseColor.a;
  s.coatWeight = uCoatWeight;
  s.coatRoughness = uCoatRoughness;
  s.transmission = uTransmission;
  s.ior = uIor;
  s.subsurfaceWeight = uSubsurfaceWeight;
  s.subsurfaceRadius = uSubsurfaceRadius;
  s.subsurfaceScale = uSubsurfaceScale;
  s.sheenWeight = uSheenWeight;
  s.isVolume = uIsVolume;
  s.volumeDensity = uVolumeDensity;
  s.volumeColor = uVolumeColor;
  s.volumeEmission = uVolumeEmission;
  s.volumeAnisotropy = uVolumeAnisotropy;
  s.normal = N;
  if (vStyleColor.a > 0.5) s.baseColor.rgb = vStyleColor.rgb;

  fragColor = shadePbrSurface(
    s, vWorldPos, uCameraPos, uWorldColor,
    uShadowLightIdx0, uShadowLightIdx1, uShadowMap0, uShadowMap1, Ng,
    uLightCount, uLightPosDir, uLightColorEnergy, uLightSpotDirCos, uLightSpotInner
  );
  fragColor = bvApplyObjectStyle(fragColor, vHighlight, vStyleB.x);
}
`;

const GRAPH_HELPERS = `

vec3 bv_srgb_to_lin(vec3 c) {
  return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec4 bv_tex(sampler2D s, vec2 uv) {
  return texture(s, vec2(uv.x, 1.0 - uv.y));
}

mat3 bv_euler_mat(vec3 r) {
  float cx = cos(r.x), sx = sin(r.x);
  float cy = cos(r.y), sy = sin(r.y);
  float cz = cos(r.z), sz = sin(r.z);
  mat3 rx = mat3(1.0, 0.0, 0.0, 0.0, cx, sx, 0.0, -sx, cx);
  mat3 ry = mat3(cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy);
  mat3 rz = mat3(cz, sz, 0.0, -sz, cz, 0.0, 0.0, 0.0, 1.0);
  return rz * ry * rx;
}

vec3 bv_hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

float bv_hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

float bv_vnoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = bv_hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = bv_hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = bv_hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = bv_hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = bv_hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = bv_hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = bv_hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = bv_hash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

float bv_fbm(vec3 p, float detail, float roughness, float lacunarity) {
  float sum = 0.0;
  float amp = 1.0;
  float norm = 0.0;
  int oct = int(clamp(detail, 0.0, 8.0)) + 1;
  float r = clamp(roughness, 0.0, 1.0);
  float lac = max(lacunarity, 0.1);
  for (int i = 0; i < 9; i++) {
    if (i >= oct) break;
    sum += amp * bv_vnoise3(p);
    norm += amp;
    p *= lac;
    amp *= r;
  }
  return norm > 0.0 ? sum / norm : 0.5;
}

float bv_noise_fac(vec3 p, float scale, float detail, float roughness, float lacunarity, float distortion) {
  vec3 q = p * scale;
  if (abs(distortion) > 1e-4) {
    q += vec3(
      bv_vnoise3(q + vec3(13.1, 7.7, 3.3)),
      bv_vnoise3(q + vec3(29.4, 19.2, 11.8)),
      bv_vnoise3(q + vec3(47.6, 5.1, 23.9))
    ) * distortion;
  }
  return bv_fbm(q, detail, roughness, lacunarity);
}

vec3 bv_noise_col(vec3 p, float scale, float detail, float roughness, float lacunarity, float distortion) {
  return vec3(
    bv_noise_fac(p, scale, detail, roughness, lacunarity, distortion),
    bv_noise_fac(p + vec3(17.3, 31.7, 11.2), scale, detail, roughness, lacunarity, distortion),
    bv_noise_fac(p + vec3(41.1, 13.9, 53.7), scale, detail, roughness, lacunarity, distortion)
  );
}

float bv_wave(vec3 p, float scale, float distortion, float detail, float phase, int waveType) {
  vec3 q = p * scale;
  float n = (waveType == 1) ? length(q) * 20.0 : (q.x + q.y + q.z) * 10.0;
  if (abs(distortion) > 1e-4) {
    n += distortion * (bv_fbm(q * 2.0, detail, 0.5, 2.0) * 2.0 - 1.0) * 6.0;
  }
  return 0.5 + 0.5 * sin(n + phase);
}

vec3 bv_brick(
  vec3 p, vec3 c1, vec3 c2, vec3 mortar,
  float scale, float mortarSize, float brickW, float rowH, out float outFac
) {
  vec2 q = p.xy * scale;
  float rh = max(rowH, 1e-4);
  float bw = max(brickW, 1e-4);
  float row = floor(q.y / rh);
  float offset = mod(row, 2.0) * 0.5 * bw;
  float col = floor((q.x + offset) / bw);
  float x = fract((q.x + offset) / bw);
  float y = fract(q.y / rh);
  float mx = mortarSize / bw;
  float my = mortarSize / rh;
  float isMortar = (x < mx || x > 1.0 - mx || y < my || y > 1.0 - my) ? 1.0 : 0.0;
  float tint = bv_hash31(vec3(col, row, 1.0));
  vec3 bcol = mix(c1, c2, tint);
  outFac = isMortar;
  return mix(bcol, mortar, isMortar);
}

float bv_voronoi(vec3 p, float scale, float randomness, int metric, out vec3 outColor, out vec3 outPos) {
  vec3 q = p * scale;
  vec3 cell = floor(q);
  vec3 f = fract(q);
  float minDist = 8.0;
  vec3 bestCell = cell;
  vec3 bestPos = q;
  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        vec3 off = vec3(float(x), float(y), float(z));
        vec3 c = cell + off;
        vec3 rnd = bv_hash33(c) * randomness;
        vec3 diff = off + rnd - f;
        float d;
        if (metric == 1) {
          d = abs(diff.x) + abs(diff.y) + abs(diff.z);
        } else if (metric == 2) {
          d = max(abs(diff.x), max(abs(diff.y), abs(diff.z)));
        } else {
          d = length(diff);
        }
        if (d < minDist) {
          minDist = d;
          bestCell = c;
          bestPos = (c + rnd) / max(abs(scale), 1e-5);
        }
      }
    }
  }
  outColor = bv_hash33(bestCell + vec3(19.1, 7.3, 43.7));
  outPos = bestPos;
  return minDist;
}

vec3 bv_mix_color(int blendType, float fac, vec3 a, vec3 b) {
  vec3 res = b;
  if (blendType == 1) res = a + b;
  else if (blendType == 2) res = a * b;
  else if (blendType == 3) res = a - b;
  else if (blendType == 4) res = vec3(1.0) - (vec3(1.0) - a) * (vec3(1.0) - b);
  else if (blendType == 5) res = a / max(b, vec3(1e-4));
  else if (blendType == 6) res = abs(a - b);
  else if (blendType == 7) res = min(a, b);
  else if (blendType == 8) res = max(a, b);
  else if (blendType == 9) res = mix(2.0 * a * b, vec3(1.0) - 2.0 * (vec3(1.0) - a) * (vec3(1.0) - b), step(vec3(0.5), a));
  else if (blendType == 16) res = (1.0 - 2.0 * b) * a * a + 2.0 * b * a;
  else if (blendType == 17) res = a + 2.0 * b - vec3(1.0);
  else if (blendType == 18) res = a + b - 2.0 * a * b;
  return mix(a, res, fac);
}

vec3 bv_bump(vec3 N, vec3 pos, float height, float strength, float dist, float invert) {
  vec3 dpdx = dFdx(pos);
  vec3 dpdy = dFdy(pos);
  vec3 r1 = cross(dpdy, N);
  vec3 r2 = cross(N, dpdx);
  float det = dot(dpdx, r1);
  float dhdx = dFdx(height);
  float dhdy = dFdy(height);
  vec3 surfGrad = sign(det) * (dhdx * r1 + dhdy * r2);
  float sgn = invert > 0.5 ? -1.0 : 1.0;
  vec3 perturbed = normalize(abs(det) * N - sgn * dist * surfGrad + vec3(1e-8));
  return normalize(mix(N, perturbed, clamp(strength, 0.0, 1.0)));
}

vec3 bv_normal_map(vec3 N, vec3 pos, vec2 uv, vec3 mapColor, float strength) {
  return perturbNormalFromColor(N, pos, vec2(uv.x, 1.0 - uv.y), mapColor, strength);
}
`;

/** Builds a per-material GLSL ES 3.0 PBR fragment shader splicing in `bvGraph(inout BVSurface s)`. */
export function buildGraphPbrFragmentShader(graphGlsl: string, texCount: number): string {
  let texDecls = "";
  for (let i = 0; i < texCount; i++) {
    texDecls += `uniform sampler2D uGTex${i};\n`;
  }
  return `#version 300 es
precision highp float;
precision highp sampler2DShadow;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vViewNormal;
in vec2 vUv;
in vec3 vLocalPos;
in vec3 vGeneratedPos;
in vec3 vLocalNormal;
in vec4 vColor;
flat in vec4 vStyleColor;
flat in vec4 vStyleB;
flat in vec4 vHighlight;
uniform mat4 uLightSpaceMat0;
uniform mat4 uLightSpaceMat1;
uniform vec4 uShadowParams0;
uniform vec4 uShadowParams1;

uniform vec3 uCameraPos;
uniform vec4 uBaseColor;
uniform float uMetallic;
uniform float uRoughness;
uniform vec3 uEmissive;
uniform float uCoatWeight;
uniform float uCoatRoughness;
uniform float uTransmission;
uniform float uIor;
uniform float uSubsurfaceWeight;
uniform vec3 uSubsurfaceRadius;
uniform float uSubsurfaceScale;
uniform float uSheenWeight;
uniform float uIsVolume;
uniform float uVolumeDensity;
uniform vec3 uVolumeColor;
uniform vec3 uVolumeEmission;
uniform float uVolumeAnisotropy;
uniform vec3 uWorldColor;
uniform int uShadowLightIdx0;
uniform int uShadowLightIdx1;
uniform sampler2DShadow uShadowMap0;
uniform sampler2DShadow uShadowMap1;
uniform int uHasEnvMap;
uniform int uEnvIsHdr;
uniform float uEnvStrength;
uniform float uEnvMaxMip;
uniform sampler2D uEnvMap;
uniform int uOutputLinear;
uniform int uMatBlended; // material alpha counts; opaque materials ignore texture alpha
${CLIP_GLSL}
${SECTION_FILL_GLSL}

uniform int uHasBaseColorTex;
uniform sampler2D uBaseColorTex;
uniform int uHasMetallicTex;
uniform sampler2D uMetallicTex;
uniform int uHasRoughnessTex;
uniform sampler2D uRoughnessTex;
uniform int uHasNormalTex;
uniform sampler2D uNormalTex;
uniform int uHasEmissiveTex;
uniform sampler2D uEmissiveTex;
${texDecls}
uniform int uLightCount;
uniform vec4 uLightPosDir[4];
uniform vec4 uLightColorEnergy[4];
uniform vec4 uLightSpotDirCos[4];
uniform float uLightSpotInner[4];

out vec4 fragColor;

${PBR_SHARED_FUNCTIONS}
${GRAPH_HELPERS}
${graphGlsl}

void main() {
  if (bvClipped(vWorldPos)) discard;
  vec3 cutN;
  if (!gl_FrontFacing && vStyleB.z > 0.5 && bvCutDepth(vWorldPos, cutN) >= 0.0) {
    vec3 fill = uOutputLinear != 0 ? pow(uSectionFill, vec3(2.2)) : uSectionFill;
    fragColor = bvApplyObjectStyle(vec4(fill, 1.0), vHighlight, 1.0);
    return;
  }
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 Ng = N;

  vec2 texUv = vec2(vUv.x, 1.0 - vUv.y);
  if (uHasNormalTex != 0) {
    N = perturbNormalFromColor(N, vWorldPos, texUv, texture(uNormalTex, texUv).xyz, 1.0);
  }

  BVSurface s;
  s.baseColor = uBaseColor;
  if (uHasBaseColorTex != 0) {
    vec4 t = texture(uBaseColorTex, texUv);
    s.baseColor.rgb *= pow(t.rgb, vec3(2.2));
    s.baseColor.a *= t.a;
  }
  s.metallic = uMetallic;
  if (uHasMetallicTex != 0) s.metallic *= texture(uMetallicTex, texUv).r;
  s.roughness = uRoughness;
  if (uHasRoughnessTex != 0) s.roughness *= texture(uRoughnessTex, texUv).r;
  s.emissive = uEmissive;
  if (uHasEmissiveTex != 0) s.emissive += pow(texture(uEmissiveTex, texUv).rgb, vec3(2.2));
  s.alpha = s.baseColor.a;
  s.coatWeight = uCoatWeight;
  s.coatRoughness = uCoatRoughness;
  s.transmission = uTransmission;
  s.ior = uIor;
  s.subsurfaceWeight = uSubsurfaceWeight;
  s.subsurfaceRadius = uSubsurfaceRadius;
  s.subsurfaceScale = uSubsurfaceScale;
  s.sheenWeight = uSheenWeight;
  s.isVolume = uIsVolume;
  s.volumeDensity = uVolumeDensity;
  s.volumeColor = uVolumeColor;
  s.volumeEmission = uVolumeEmission;
  s.volumeAnisotropy = uVolumeAnisotropy;
  s.normal = N;

  bvGraph(s);
  if (vStyleColor.a > 0.5) s.baseColor.rgb = vStyleColor.rgb;

  fragColor = shadePbrSurface(
    s, vWorldPos, uCameraPos, uWorldColor,
    uShadowLightIdx0, uShadowLightIdx1, uShadowMap0, uShadowMap1, Ng,
    uLightCount, uLightPosDir, uLightColorEnergy, uLightSpotDirCos, uLightSpotInner
  );
  fragColor = bvApplyObjectStyle(fragColor, vHighlight, vStyleB.x);
}
`;
}

export const SILHOUETTE_FRAG = `#version 300 es
precision highp float;

in vec3 vViewNormal;
in vec3 vWorldPos;
out vec4 fragColor;
${CLIP_GLSL}

void main() {
  if (bvClipped(vWorldPos)) discard;
  vec3 vn = normalize(vViewNormal);
  if (!gl_FrontFacing) vn = -vn;
  float fresnel = pow(1.0 - max(vn.z, 0.0), 2.5);
  vec3 base = vec3(0.11, 0.125, 0.15) + vec3(0.06, 0.08, 0.11) * fresnel;
  fragColor = vec4(base, 1.0);
}
`;

export const WIRE_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;
${INSTANCE_ATTRIBS}
uniform mat4 uView;
uniform mat4 uProj;
uniform int uSkinned;
uniform mat4 uBoneMatrices[64];
uniform vec4 uWireColor;
flat out vec4 vWireColor;
out vec3 vWorldPos;

void main() {
  vWireColor = aHighlight.a > 0.5 ? vec4(pow(aHighlight.rgb, vec3(1.0 / 2.2)), 1.0)
    : aStyleColor.a > 0.5 ? vec4(pow(aStyleColor.rgb, vec3(1.0 / 2.2)), uWireColor.a)
    : uWireColor;
  vWireColor.a *= aStyleB.x;
  vec4 localP = vec4(aPosition, 1.0);
  if (uSkinned != 0) {
    ivec4 j = clamp(ivec4(aJoints + 0.5), ivec4(0), ivec4(63));
    mat4 skinMat =
      aWeights.x * uBoneMatrices[j.x] +
      aWeights.y * uBoneMatrices[j.y] +
      aWeights.z * uBoneMatrices[j.z] +
      aWeights.w * uBoneMatrices[j.w];
    localP = skinMat * localP;
  }
  vec4 worldPos = aModel * localP;
  vWorldPos = worldPos.xyz;
  vec4 clip = uProj * uView * worldPos;
  clip.z -= 0.0004 * clip.w;
  gl_Position = clip;
}
`;

export const WIRE_FRAG = `#version 300 es
precision highp float;

flat in vec4 vWireColor;
in vec3 vWorldPos;
out vec4 fragColor;
${CLIP_GLSL}

void main() {
  if (bvClipped(vWorldPos)) discard;
  fragColor = vWireColor;
}
`;

export const GRID_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec4 aColor;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vWorldPos;
out vec4 vColor;

void main() {
  vWorldPos = aPosition;
  vColor = aColor;
  gl_Position = uProj * uView * vec4(aPosition, 1.0);
}
`;

export const GRID_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec4 vColor;
uniform vec3 uCameraPos;
uniform float uGridFadeRadius;

out vec4 fragColor;

void main() {
  float dist = length(vWorldPos.xz - uCameraPos.xz * 0.25);
  float fade = 1.0 - smoothstep(uGridFadeRadius * 0.45, uGridFadeRadius, dist);
  fragColor = vec4(vColor.rgb, vColor.a * fade);
}
`;

/** Pick pass: draw call id, world normal and depth of the surface under one pixel, as RGBA8. */
export const PICK_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldNormal;
in vec3 vWorldPos;
flat in vec4 vStyleB;
uniform vec3 uCameraPos;
${CLIP_GLSL}
${SECTION_FILL_GLSL}

layout(location = 0) out vec4 outId;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outDepth;

void main() {
  if (bvClipped(vWorldPos)) discard;
  uint id = uint(vStyleB.y + 0.5);
  outId = vec4(float(id & 255u), float((id >> 8u) & 255u), float((id >> 16u) & 255u), 255.0) / 255.0;
  vec3 n = normalize(vWorldNormal);
  if (!gl_FrontFacing) n = -n;
  // A filled cut answers as the cut face: the depth of the cut and the plane's normal.
  vec3 cutN;
  float z = !gl_FrontFacing && vStyleB.z > 0.5 ? bvCutDepth(vWorldPos, cutN) : -1.0;
  if (z >= 0.0) n = cutN;
  else z = gl_FragCoord.z;
  outNormal = vec4(n * 0.5 + 0.5, 1.0);
  vec4 enc = fract(z * vec4(1.0, 255.0, 65025.0, 16581375.0));
  outDepth = enc - enc.yzww * vec4(vec3(1.0 / 255.0), 0.0);
}
`;
