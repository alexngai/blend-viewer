/**
 * Clean-room, zero-dependency Radiance `.hdr` (RGBE) decoder and IEEE-754 half-float
 * mipmap pyramid builder for real-time WebGL2 equirectangular HDR IBL.
 */

export interface DecodedHdrImage {
  width: number;
  height: number;
  /** Linear RGBA float32 pixels (`width * height * 4`). */
  data: Float32Array;
}

export interface HalfFloatMipLevel {
  width: number;
  height: number;
  /** IEEE-754 binary16 RGBA (`width * height * 4` uint16s). */
  data: Uint16Array;
}

/** Decodes a Radiance `.hdr` (RGBE, uncompressed or new-style RLE) byte buffer into linear RGBA floats. */
export function decodeRadianceHdr(bytes: Uint8Array): DecodedHdrImage | null {
  const len = bytes.length;
  if (len < 16) return null;

  // Read ASCII header until blank line
  let pos = 0;
  const readLine = (): string | null => {
    if (pos >= len) return null;
    const start = pos;
    while (pos < len && bytes[pos] !== 0x0a) pos++;
    let end = pos;
    if (end > start && bytes[end - 1] === 0x0d) end--;
    if (pos < len && bytes[pos] === 0x0a) pos++;
    let s = "";
    for (let i = start; i < end; i++) s += String.fromCharCode(bytes[i]);
    return s;
  };

  const magic = readLine();
  if (!magic || (!magic.startsWith("#?RADIANCE") && !magic.startsWith("#?RGBE"))) {
    return null;
  }

  let line: string | null;
  while ((line = readLine()) !== null) {
    if (line.length === 0) break;
  }

  const resLine = readLine();
  if (!resLine) return null;
  const match = resLine.match(/([-+])Y\s+(\d+)\s+([-+])X\s+(\d+)/);
  if (!match) return null;
  const height = parseInt(match[2], 10);
  const width = parseInt(match[4], 10);
  if (width <= 0 || height <= 0 || width > 8192 || height > 4096) return null;
  // RLE packs at most ~16 pixels per byte: refuse headers that claim far more than the data holds
  // (otherwise a 55-byte file allocates ~850 MiB below).
  if (width * height > (len - pos) * 16) return null;
  // Standard orientation is "-Y h +X w" (top-down, left-right); flip the other two.
  const flipY = match[1] === "+";
  const flipX = match[3] === "-";

  const out = new Float32Array(width * height * 4);
  const scanline = new Uint8Array(width * 4);

  for (let y = 0; y < height; y++) {
    if (pos + 4 > len) break;

    const b0 = bytes[pos];
    const b1 = bytes[pos + 1];
    const b2 = bytes[pos + 2];
    const b3 = bytes[pos + 3];
    const rleWidth = (b2 << 8) | b3;

    if (b0 === 2 && b1 === 2 && rleWidth === width && width >= 8 && width <= 0x7fff) {
      // New-style adaptive RLE: 4 separate channel runs (R, G, B, E)
      pos += 4;
      for (let ch = 0; ch < 4; ch++) {
        let x = 0;
        while (x < width && pos < len) {
          const code = bytes[pos++];
          if (code > 128) {
            const run = code - 128;
            if (pos >= len) break;
            const val = bytes[pos++];
            for (let k = 0; k < run && x < width; k++) {
              scanline[x * 4 + ch] = val;
              x++;
            }
          } else {
            const count = code;
            for (let k = 0; k < count && x < width && pos < len; k++) {
              scanline[x * 4 + ch] = bytes[pos++];
              x++;
            }
          }
        }
      }
    } else {
      // Uncompressed RGBE scanline
      const rowBytes = width * 4;
      const avail = Math.min(rowBytes, len - pos);
      scanline.set(bytes.subarray(pos, pos + avail), 0);
      pos += avail;
    }

    const rowBase = (flipY ? height - 1 - y : y) * width * 4;
    for (let sx = 0; sx < width; sx++) {
      const x = flipX ? width - 1 - sx : sx;
      const r = scanline[sx * 4];
      const g = scanline[sx * 4 + 1];
      const b = scanline[sx * 4 + 2];
      const e = scanline[sx * 4 + 3];
      const dst = rowBase + x * 4;
      if (e > 0) {
        const scale = Math.pow(2.0, e - 128 - 8);
        out[dst] = Math.min(r * scale, 65000.0);
        out[dst + 1] = Math.min(g * scale, 65000.0);
        out[dst + 2] = Math.min(b * scale, 65000.0);
      } else {
        out[dst] = 0;
        out[dst + 1] = 0;
        out[dst + 2] = 0;
      }
      out[dst + 3] = 1.0;
    }
  }

  return { width, height, data: out };
}

const f32Buf = new Float32Array(1);
const u32Buf = new Uint32Array(f32Buf.buffer);

/** Converts an IEEE-754 float32 to IEEE-754 binary16 (half-float uint16). */
export function floatToHalf(val: number): number {
  f32Buf[0] = val;
  const x = u32Buf[0];
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = (x >> 13) & 0x03ff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x0400) >> (1 - exp);
    return sign | mant;
  }
  if (exp >= 31) {
    return sign | 0x7bff; // clamp to max finite half (~65504)
  }
  return sign | (exp << 10) | mant;
}

/**
 * Builds a complete mipmap pyramid of IEEE-754 half-float levels from a decoded linear HDR image.
 * Uploading each level to `gl.RGBA16F` + `gl.HALF_FLOAT` guarantees `LINEAR_MIPMAP_LINEAR`
 * roughness-based IBL filtering across all WebGL2 devices without requiring float-linear extensions.
 */
export function buildHdrHalfFloatMips(hdr: DecodedHdrImage): HalfFloatMipLevel[] {
  const levels: HalfFloatMipLevel[] = [];
  let w = hdr.width;
  let h = hdr.height;
  let cur = hdr.data;

  const toHalf = (src: Float32Array): Uint16Array => {
    const out = new Uint16Array(src.length);
    for (let i = 0; i < src.length; i++) {
      out[i] = floatToHalf(src[i]);
    }
    return out;
  };

  levels.push({ width: w, height: h, data: toHalf(cur) });

  while (w > 1 || h > 1) {
    const nw = Math.max(1, w >> 1);
    const nh = Math.max(1, h >> 1);
    const next = new Float32Array(nw * nh * 4);
    for (let y = 0; y < nh; y++) {
      const sy0 = Math.min(y * 2, h - 1);
      const sy1 = Math.min(y * 2 + 1, h - 1);
      for (let x = 0; x < nw; x++) {
        const sx0 = Math.min(x * 2, w - 1);
        const sx1 = Math.min(x * 2 + 1, w - 1);
        const i00 = (sy0 * w + sx0) * 4;
        const i10 = (sy0 * w + sx1) * 4;
        const i01 = (sy1 * w + sx0) * 4;
        const i11 = (sy1 * w + sx1) * 4;
        const dst = (y * nw + x) * 4;
        next[dst] = 0.25 * (cur[i00] + cur[i10] + cur[i01] + cur[i11]);
        next[dst + 1] = 0.25 * (cur[i00 + 1] + cur[i10 + 1] + cur[i01 + 1] + cur[i11 + 1]);
        next[dst + 2] = 0.25 * (cur[i00 + 2] + cur[i10 + 2] + cur[i01 + 2] + cur[i11 + 2]);
        next[dst + 3] = 1.0;
      }
    }
    levels.push({ width: nw, height: nh, data: toHalf(next) });
    w = nw;
    h = nh;
    cur = next;
  }

  return levels;
}
