/**
 * Clean-room, 100% sandboxed recursive-descent arithmetic expression evaluator
 * for Blender Animation Drivers (`ChannelDriver.expression`).
 * Zero `eval()`, zero `new Function()`, bounded recursion depth.
 */

const BUILTIN_CONSTS: Record<string, number> = {
  pi: Math.PI,
  PI: Math.PI,
  tau: Math.PI * 2,
  e: Math.E,
  true: 1,
  True: 1,
  false: 0,
  False: 0,
};

const BUILTIN_FUNCS: Record<string, (...args: number[]) => number> = {
  sin: (x) => Math.sin(x),
  cos: (x) => Math.cos(x),
  tan: (x) => Math.tan(x),
  asin: (x) => Math.asin(Math.max(-1, Math.min(1, x))),
  acos: (x) => Math.acos(Math.max(-1, Math.min(1, x))),
  atan: (x) => Math.atan(x),
  atan2: (y, x) => Math.atan2(y, x),
  sqrt: (x) => Math.sqrt(Math.max(0, x)),
  abs: (x) => Math.abs(x),
  fabs: (x) => Math.abs(x),
  floor: (x) => Math.floor(x),
  ceil: (x) => Math.ceil(x),
  round: (x) => Math.round(x),
  exp: (x) => Math.exp(x),
  log: (x) => Math.log(Math.max(1e-12, x)),
  pow: (a, b) => Math.pow(a, b),
  min: (...a) => (a.length ? Math.min(...a) : 0),
  max: (...a) => (a.length ? Math.max(...a) : 0),
  clamp: (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x)),
  lerp: (a, b, t) => a + (b - a) * t,
  radians: (d) => (d * Math.PI) / 180,
  degrees: (r) => (r * 180) / Math.PI,
  smoothstep: (e0, e1, x) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0 || 1)));
    return t * t * (3 - 2 * t);
  },
};

type Token =
  | { kind: "num"; value: number }
  | { kind: "id"; value: string }
  | { kind: "op"; value: string };

function tokenize(expr: string): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  const n = expr.length;
  while (i < n) {
    const ch = expr[i];
    if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") {
      i++;
      continue;
    }
    if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && expr[i + 1] >= "0" && expr[i + 1] <= "9")) {
      let j = i;
      while (j < n && ((expr[j] >= "0" && expr[j] <= "9") || expr[j] === ".")) j++;
      if (j < n && (expr[j] === "e" || expr[j] === "E")) {
        j++;
        if (j < n && (expr[j] === "+" || expr[j] === "-")) j++;
        while (j < n && expr[j] >= "0" && expr[j] <= "9") j++;
      }
      const val = Number(expr.slice(i, j));
      tokens.push({ kind: "num", value: Number.isFinite(val) ? val : 0 });
      i = j;
      continue;
    }
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      let j = i + 1;
      while (
        j < n &&
        ((expr[j] >= "a" && expr[j] <= "z") ||
          (expr[j] >= "A" && expr[j] <= "Z") ||
          (expr[j] >= "0" && expr[j] <= "9") ||
          expr[j] === "_")
      ) {
        j++;
      }
      tokens.push({ kind: "id", value: expr.slice(i, j) });
      i = j;
      continue;
    }
    if (ch === "*" && i + 1 < n && expr[i + 1] === "*") {
      tokens.push({ kind: "op", value: "**" });
      i += 2;
      continue;
    }
    if ("+-*/%^(),".includes(ch)) {
      tokens.push({ kind: "op", value: ch });
      i++;
      continue;
    }
    i++;
  }
  return tokens;
}

/**
 * Safely evaluates a Blender driver arithmetic expression against a map of variable values.
 * Returns `0` for malformed or non-finite results without throwing.
 */
export function evaluateDriverExpression(
  expression: string,
  vars: Record<string, number>
): number {
  // Blender stores driver expressions in char[256]; anything far longer is not a real driver.
  if (expression.length > 1024) return 0;
  try {
    return evaluate(expression, vars);
  } catch {
    return 0; // e.g. "Maximum call stack size exceeded" from a pathological operator chain
  }
}

function evaluate(expression: string, vars: Record<string, number>): number {
  const tokens = tokenize(expression);
  if (tokens.length === 0) return 0;

  let pos = 0;
  let depth = 0;
  const MAX_DEPTH = 32;

  const peek = (): Token | undefined => tokens[pos];
  const consume = (): Token | undefined => tokens[pos++];

  const parseAddSub = (): number => {
    let left = parseMulDiv();
    while (pos < tokens.length) {
      const t = peek();
      if (t?.kind === "op" && (t.value === "+" || t.value === "-")) {
        consume();
        const right = parseMulDiv();
        left = t.value === "+" ? left + right : left - right;
      } else {
        break;
      }
    }
    return left;
  };

  const parseMulDiv = (): number => {
    let left = parsePow();
    while (pos < tokens.length) {
      const t = peek();
      if (t?.kind === "op" && (t.value === "*" || t.value === "/" || t.value === "%")) {
        consume();
        const right = parsePow();
        if (t.value === "*") left *= right;
        else if (t.value === "/") left = Math.abs(right) > 1e-12 ? left / right : 0;
        else left = Math.abs(right) > 1e-12 ? left % right : 0;
      } else {
        break;
      }
    }
    return left;
  };

  const parsePow = (): number => {
    const base = parseUnary();
    const t = peek();
    if (t?.kind === "op" && (t.value === "**" || t.value === "^")) {
      consume();
      const exp = parsePow();
      return Math.pow(base, exp);
    }
    return base;
  };

  const parseUnary = (): number => {
    const t = peek();
    if (t?.kind === "op" && t.value === "-") {
      consume();
      return -parseUnary();
    }
    if (t?.kind === "op" && t.value === "+") {
      consume();
      return parseUnary();
    }
    return parsePrimary();
  };

  const parsePrimary = (): number => {
    if (++depth > MAX_DEPTH) {
      depth--;
      return 0;
    }
    const t = consume();
    if (!t) {
      depth--;
      return 0;
    }
    let val = 0;
    if (t.kind === "num") {
      val = t.value;
    } else if (t.kind === "op" && t.value === "(") {
      val = parseAddSub();
      if (peek()?.kind === "op" && peek()?.value === ")") {
        consume();
      }
    } else if (t.kind === "id") {
      if (peek()?.kind === "op" && peek()?.value === "(") {
        consume(); // '('
        const args: number[] = [];
        if (!(peek()?.kind === "op" && peek()?.value === ")")) {
          args.push(parseAddSub());
          while (peek()?.kind === "op" && peek()?.value === ",") {
            consume();
            args.push(parseAddSub());
          }
        }
        if (peek()?.kind === "op" && peek()?.value === ")") {
          consume();
        }
        // Own properties only: "valueOf(1)" must not reach Object.prototype.
        const fn = Object.hasOwn(BUILTIN_FUNCS, t.value) ? BUILTIN_FUNCS[t.value] : undefined;
        val = fn ? fn(...args) : 0;
      } else if (Object.prototype.hasOwnProperty.call(vars, t.value)) {
        val = vars[t.value];
      } else if (Object.prototype.hasOwnProperty.call(BUILTIN_CONSTS, t.value)) {
        val = BUILTIN_CONSTS[t.value];
      }
    }
    depth--;
    return Number.isFinite(val) ? val : 0;
  };

  const res = parseAddSub();
  return Number.isFinite(res) ? res : 0;
}
