export const MESH_VERT = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec3 vViewNormal;
out vec2 vUv;

void main() {
  vec4 worldPos = uModel * vec4(aPosition, 1.0);
  vWorldPos = worldPos.xyz;
  vec3 wn = normalize(uNormalMat * aNormal);
  vWorldNormal = wn;
  vViewNormal = normalize(mat3(uView) * wn);
  vUv = aUv;
  gl_Position = uProj * uView * worldPos;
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

uniform vec3 uCameraPos;
uniform vec3 uBaseTint;

out vec4 fragColor;

void main() {
  vec3 vn = normalize(vViewNormal);
  if (!gl_FrontFacing) vn = -vn;

  vec3 wn = normalize(vWorldNormal);
  if (!gl_FrontFacing) wn = -wn;

  // Analytic warm studio clay MatCap in view space
  vec3 keyDir = normalize(vec3(0.45, 0.70, 0.55));
  vec3 fillDir = normalize(vec3(-0.65, 0.25, 0.40));
  vec3 rimDir = normalize(vec3(0.0, 0.45, -0.88));

  float ndlKey = max(dot(vn, keyDir), 0.0);
  float ndlFill = max(dot(vn, fillDir), 0.0);
  float hemi = vn.y * 0.5 + 0.5;

  // Soft studio clay diffuse wrap
  float wrapKey = max((dot(vn, keyDir) + 0.25) / 1.25, 0.0);
  vec3 clayBase = uBaseTint;
  vec3 warmKey = vec3(1.02, 0.98, 0.93) * wrapKey * 0.72;
  vec3 coolFill = vec3(0.58, 0.68, 0.84) * ndlFill * 0.26;
  vec3 dome = mix(vec3(0.14, 0.15, 0.18), vec3(0.30, 0.31, 0.34), hemi);

  // Subtle ceramic/clay broad specular highlight
  vec3 halfKey = normalize(keyDir + vec3(0.0, 0.0, 1.0));
  float spec = pow(max(dot(vn, halfKey), 0.0), 32.0) * 0.16;

  // Fresnel rim lift
  float fresnel = pow(1.0 - max(vn.z, 0.0), 3.0);
  float rim = fresnel * (0.14 + 0.12 * max(dot(vn, rimDir) * 0.5 + 0.5, 0.0));

  // Screen-space curvature / cavity accent (Blender Workbench ridge/valley feel)
  vec3 dnx = dFdx(vn);
  vec3 dny = dFdy(vn);
  float curvature = clamp((dnx.x + dny.y) * 1.4, -0.25, 0.25);

  vec3 col = clayBase * (dome + warmKey + coolFill) + vec3(spec + rim);
  col *= (1.0 + curvature * 0.28);

  // Subtle gamma & filmic rolloff
  col = col / (col + vec3(0.15));
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  fragColor = vec4(col, 1.0);
}
`;

/**
 * Cook-Torrance GGX Metallic-Roughness PBR shader with procedural studio IBL
 * and lazy-loaded packed textures (BaseColor, Metallic, Roughness, Normal, Emissive).
 */
export const PBR_FRAG = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec3 vViewNormal;
in vec2 vUv;

uniform vec3 uCameraPos;
uniform vec4 uBaseColor;
uniform float uMetallic;
uniform float uRoughness;
uniform vec3 uEmissive;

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

// Up to 4 scene lights (packed: xyz = pos or dir, w = kind: 0=point, 1=sun, 2=spot)
uniform int uLightCount;
uniform vec4 uLightPosDir[4];
uniform vec4 uLightColorEnergy[4];

out vec4 fragColor;

const float PI = 3.14159265359;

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

// Procedural studio IBL radiance approximation
vec3 sampleStudioEnv(vec3 dir, float roughness) {
  float y = dir.y;
  vec3 ground = vec3(0.09, 0.095, 0.11);
  vec3 horizon = vec3(0.32, 0.34, 0.38);
  vec3 zenith = vec3(0.55, 0.62, 0.74);

  vec3 env = y >= 0.0
    ? mix(horizon, zenith, pow(clamp(y, 0.0, 1.0), 0.7))
    : mix(horizon, ground, pow(clamp(-y, 0.0, 1.0), 0.55));

  // Two softbox studio panels for crisp metallic reflections
  float sharp = mix(28.0, 2.0, roughness * roughness);
  vec3 box1 = normalize(vec3(0.55, 0.72, 0.42));
  vec3 box2 = normalize(vec3(-0.72, 0.42, -0.55));
  float s1 = pow(max(dot(dir, box1), 0.0), sharp);
  float s2 = pow(max(dot(dir, box2), 0.0), sharp * 0.7);
  env += vec3(1.55, 1.48, 1.38) * s1 * mix(1.0, 0.28, roughness);
  env += vec3(0.70, 0.85, 1.10) * s2 * mix(0.7, 0.22, roughness);
  return env;
}

vec3 perturbNormal(vec3 N, vec3 pos, vec2 uv) {
  vec3 mapN = texture(uNormalTex, uv).xyz * 2.0 - 1.0;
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

void main() {
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;

  // Blender UVs have origin at bottom-left; createImageBitmap uploads top-to-bottom
  vec2 texUv = vec2(vUv.x, 1.0 - vUv.y);

  if (uHasNormalTex != 0) {
    N = perturbNormal(N, vWorldPos, texUv);
  }

  vec3 V = normalize(uCameraPos - vWorldPos);
  float ndv = max(dot(N, V), 0.001);

  vec4 albedo = uBaseColor;
  if (uHasBaseColorTex != 0) {
    vec4 t = texture(uBaseColorTex, texUv);
    // Decode sRGB texture to linear
    albedo.rgb *= pow(t.rgb, vec3(2.2));
    albedo.a *= t.a;
  }

  float metallic = uMetallic;
  if (uHasMetallicTex != 0) {
    metallic *= texture(uMetallicTex, texUv).r;
  }
  metallic = clamp(metallic, 0.0, 1.0);

  float roughness = uRoughness;
  if (uHasRoughnessTex != 0) {
    roughness *= texture(uRoughnessTex, texUv).r;
  }
  roughness = clamp(roughness, 0.05, 1.0);

  vec3 emissive = uEmissive;
  if (uHasEmissiveTex != 0) {
    emissive += pow(texture(uEmissiveTex, texUv).rgb, vec3(2.2));
  }

  vec3 f0 = mix(vec3(0.04), albedo.rgb, metallic);
  float a = roughness * roughness;
  float a2 = a * a;
  float k = ((roughness + 1.0) * (roughness + 1.0)) * 0.125;

  vec3 Lo = vec3(0.0);

  // Studio key directional light (always provides crisp baseline lighting)
  vec3 studioL = normalize(vec3(0.52, 0.78, 0.45));
  {
    vec3 H = normalize(V + studioL);
    float ndl = max(dot(N, studioL), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);
    float D = D_GGX(ndh, a2);
    float G = G_SchlickGGX(ndv, k) * G_SchlickGGX(ndl, k);
    vec3 F = F_Schlick(hdv, f0);
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    Lo += (kD * albedo.rgb / PI + spec) * vec3(1.85, 1.80, 1.72) * ndl;
  }

  // Scene lights from .blend
  for (int i = 0; i < 4; i++) {
    if (i >= uLightCount) break;
    vec4 pd = uLightPosDir[i];
    vec4 ce = uLightColorEnergy[i];
    vec3 L;
    float atten = 1.0;
    if (pd.w > 0.5 && pd.w < 1.5) {
      // Sun light: pd.xyz stores normalized direction toward light
      L = normalize(pd.xyz);
      atten = clamp(ce.w, 0.0, 6.0) * 0.45;
    } else {
      vec3 toL = pd.xyz - vWorldPos;
      float dist2 = max(dot(toL, toL), 0.25);
      L = normalize(toL);
      // Softly compress Blender Watt energies so arbitrary 1000W Cycles lights don't blow out
      float power = log2(1.0 + max(ce.w, 0.0)) * 0.6;
      atten = power / (1.0 + dist2 * 0.18);
    }
    vec3 H = normalize(V + L);
    float ndl = max(dot(N, L), 0.0);
    float ndh = max(dot(N, H), 0.0);
    float hdv = max(dot(H, V), 0.0);
    float D = D_GGX(ndh, a2);
    float G = G_SchlickGGX(ndv, k) * G_SchlickGGX(ndl, k);
    vec3 F = F_Schlick(hdv, f0);
    vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    Lo += (kD * albedo.rgb / PI + spec) * ce.rgb * atten * ndl;
  }

  // Studio IBL ambient diffuse + specular
  vec3 R = reflect(-V, N);
  vec3 F_ibl = F_Schlick(ndv, f0);
  vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
  vec3 irradiance = sampleStudioEnv(N, 0.92);
  vec3 prefiltered = sampleStudioEnv(R, roughness);
  vec3 ambient = kD_ibl * albedo.rgb * irradiance * 0.85 + prefiltered * F_ibl * (1.0 - roughness * 0.45);

  vec3 color = ambient + Lo + emissive;
  color = acesToneMap(color);
  color = pow(color, vec3(1.0 / 2.2));
  fragColor = vec4(color, albedo.a);
}
`;

export const SILHOUETTE_FRAG = `#version 300 es
precision highp float;

in vec3 vViewNormal;
out vec4 fragColor;

void main() {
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

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;

void main() {
  vec4 clip = uProj * uView * uModel * vec4(aPosition, 1.0);
  // Tiny depth bias so polygon wire edges sit cleanly on top of depth-tested silhouette
  clip.z -= 0.0004 * clip.w;
  gl_Position = clip;
}
`;

export const WIRE_FRAG = `#version 300 es
precision highp float;

uniform vec4 uWireColor;
out vec4 fragColor;

void main() {
  fragColor = uWireColor;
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
