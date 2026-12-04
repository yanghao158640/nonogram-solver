import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Line solve with 4-word bitsets (states <= 128). Forced cells into a.
// Returns -1 contradiction, else 1 if changed.
const lsF = new Uint32Array(72 * 4), lsB = new Uint32Array(72 * 4);
const maskCache = new Map();
function lineMasks(b) {
  let m = maskCache.get(b);
  if (m) return m;
  const k = b.length;
  const off = [0];
  for (let j = 0; j < k; j++) off.push(off[j] + b[j] + 1);
  const fillMask = new Uint32Array(4), closeMask = new Uint32Array(4), gapMask = new Uint32Array(4);
  const setBit = (arr, s) => { arr[s >> 5] |= 1 << (s & 31); };
  for (let j = 0; j <= k; j++) {
    setBit(gapMask, off[j]);
    if (j < k) {
      setBit(closeMask, off[j] + b[j]);
      for (let t = 0; t < b[j]; t++) setBit(fillMask, off[j] + t);
    }
  }
  const endB = new Uint32Array(4);
  setBit(endB, off[k]);
  if (k) setBit(endB, off[k - 1] + b[k - 1]);
  m = { off, fillMask, closeMask, gapMask, endB };
  maskCache.set(b, m);
  return m;
}
function lineSolve(a, b) {
  const n = a.length;
  const { fillMask, closeMask, gapMask, endB } = lineMasks(b);
  const F = lsF, B = lsB;
  F.fill(0, 0, (n + 1) * 4);
  B.fill(0, 0, (n + 1) * 4);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = a[i], f = i * 4, g = (i + 1) * 4;
    if (v !== 1) {
      for (let w = 0; w < 4; w++) {
        let x = (F[f + w] & closeMask[w]) << 1;
        if (w) x |= (F[f + w - 1] & closeMask[w - 1]) >>> 31;
        F[g + w] |= (F[f + w] & gapMask[w]) | x;
      }
    }
    if (v !== 2) {
      for (let w = 0; w < 4; w++) {
        let x = (F[f + w] & fillMask[w]) << 1;
        if (w) x |= (F[f + w - 1] & fillMask[w - 1]) >>> 31;
        F[g + w] |= x;
      }
    }
  }
  for (let w = 0; w < 4; w++) B[n * 4 + w] = endB[w];
  for (let i = n - 1; i >= 0; i--) {
    const v = a[i], bb = i * 4, g = (i + 1) * 4;
    if (v !== 1) {
      for (let w = 0; w < 4; w++) {
        let x = (B[g + w] >>> 1) | (w < 3 ? B[g + w + 1] << 31 : 0);
        B[bb + w] |= (B[g + w] & gapMask[w]) | (x & closeMask[w]);
      }
    }
    if (v !== 2) {
      for (let w = 0; w < 4; w++) {
        let x = (B[g + w] >>> 1) | (w < 3 ? B[g + w + 1] << 31 : 0);
        B[bb + w] |= x & fillMask[w];
      }
    }
  }
  if (!(B[0] & 1)) return -1;
  let ch = 0;
  for (let i = 0; i < n; i++) {
    if (a[i]) continue;
    const f = i * 4, g = (i + 1) * 4;
    let fillOK = 0, emptyOK = 0;
    for (let w = 0; w < 4; w++) {
      let x = (F[f + w] & fillMask[w]) << 1;
      if (w) x |= (F[f + w - 1] & fillMask[w - 1]) >>> 31;
      if (x & B[g + w]) fillOK = 1;
      let y = (F[f + w] & closeMask[w]) << 1;
      if (w) y |= (F[f + w - 1] & closeMask[w - 1]) >>> 31;
      if (((F[f + w] & gapMask[w]) | y) & B[g + w]) emptyOK = 1;
    }
    if (!fillOK && !emptyOK) return -1;
    if (fillOK && !emptyOK) { a[i] = 1; ch = 1; }
    else if (emptyOK && !fillOK) { a[i] = 2; ch = 1; }
  }
  return ch;
}

function propagate(g, W, H, rows, cols, seed) {
  const tmp = new Int8Array(Math.max(W, H));
  const inq = new Uint8Array(W + H);
  const q = [];
  const push = (li) => { if (!inq[li]) { q.push(li); inq[li] = 1; } };
  if (seed) for (const li of seed) push(li);
  else for (let i = 0; i < W + H; i++) push(i);
  while (q.length) {
    const li = q.pop();
    inq[li] = 0;
    const isRow = li < H;
    const n = isRow ? W : H;
    const a = tmp.subarray(0, n);
    for (let i = 0; i < n; i++) a[i] = isRow ? g[li * W + i] : g[i * W + (li - H)];
    const r = lineSolve(a, isRow ? rows[li] : cols[li - H]);
    if (r < 0) return false;
    if (!r) continue;
    for (let i = 0; i < n; i++) {
      const p = isRow ? li * W + i : i * W + (li - H);
      if (g[p] !== a[i]) { g[p] = a[i]; push(isRow ? H + i : i); }
    }
  }
  return true;
}

// Counting DP for a line: per-cell marginal probability of filled.
function marginals(a, b) {
  const n = a.length, k = b.length;
  const off = [0];
  for (let j = 0; j < k; j++) off.push(off[j] + b[j] + 1);
  const S = off[k] + 1;
  const F = new Float64Array((n + 1) * S);
  const B = new Float64Array((n + 1) * S);
  F[0] = 1;
  for (let i = 0; i < n; i++) {
    const v = a[i], f = i * S, g = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? b[j] : 0;
      for (let t = 0; t <= bj; t++) {
        const c0 = F[f + off[j] + t];
        if (!c0) continue;
        if (v !== 1) {
          if (t === 0) F[g + off[j]] += c0;
          else if (t === bj) F[g + off[j + 1]] += c0;
        }
        if (v !== 2 && j < k && t < bj) F[g + off[j] + t + 1] += c0;
      }
    }
  }
  B[n * S + off[k]] = 1;
  if (k) B[n * S + off[k - 1] + b[k - 1]] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = a[i], bb = i * S, g = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? b[j] : 0;
      for (let t = 0; t <= bj; t++) {
        let s = 0;
        if (v !== 1) {
          if (t === 0) s += B[g + off[j]];
          else if (t === bj && j < k) s += B[g + off[j + 1]];
        }
        if (v !== 2 && j < k && t < bj) s += B[g + off[j] + t + 1];
        B[bb + off[j] + t] = s;
      }
    }
  }
  if (!B[0]) return null;
  const p = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (a[i] === 1) { p[i] = 1; continue; }
    if (a[i] === 2) { p[i] = 0; continue; }
    let cf = 0, ce = 0;
    const f = i * S, g = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? b[j] : 0;
      for (let t = 0; t <= bj; t++) {
        const c0 = F[f + off[j] + t];
        if (!c0) continue;
        if (t === 0) ce += c0 * B[g + off[j]];
        else if (t === bj && j < k) ce += c0 * B[g + off[j + 1]];
        if (j < k && t < bj) cf += c0 * B[g + off[j] + t + 1];
      }
    }
    p[i] = cf + ce === 0 ? 0.5 : cf / (cf + ce);
  }
  return p;
}

let work = 0;
const WORK_CAP = 120000000;
let workLimit = WORK_CAP;
function propagateW(g, W, H, rows, cols, seed) {
  const tmp = new Int8Array(Math.max(W, H));
  const inq = new Uint8Array(W + H);
  const q = [];
  const push = (li) => { if (!inq[li]) { q.push(li); inq[li] = 1; } };
  if (seed) for (const li of seed) push(li);
  else for (let i = 0; i < W + H; i++) push(i);
  while (q.length) {
    const li = q.pop();
    inq[li] = 0;
    if (++work > workLimit) return false;
    const isRow = li < H;
    const n = isRow ? W : H;
    const a = tmp.subarray(0, n);
    for (let i = 0; i < n; i++) a[i] = isRow ? g[li * W + i] : g[i * W + (li - H)];
    const r = lineSolve(a, isRow ? rows[li] : cols[li - H]);
    if (r < 0) return false;
    if (!r) continue;
    for (let i = 0; i < n; i++) {
      const p = isRow ? li * W + i : i * W + (li - H);
      if (g[p] !== a[i]) { g[p] = a[i]; push(isRow ? H + i : i); }
    }
  }
  return true;
}

function lineTables(a, info) {
  const { b, off, S } = info;
  const n = a.length, k = b.length, INF = 1e9;
  const F = new Float64Array((n + 1) * S).fill(INF);
  const B = new Float64Array((n + 1) * S).fill(INF);
  F[0] = 0;
  for (let i = 0; i < n; i++) {
    const f = i * S, g = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? b[j] : 0;
      for (let t = 0; t <= bj; t++) {
        const c0 = F[f + off[j] + t];
        if (c0 >= INF) continue;
        const ce = c0 + (a[i] === 1 ? 1 : 0);
        if (t === 0 && ce < F[g + off[j]]) F[g + off[j]] = ce;
        else if (t === bj && j < k && ce < F[g + off[j + 1]]) F[g + off[j + 1]] = ce;
        if (j < k && t < bj) {
          const cf = c0 + (a[i] === 2 ? 1 : 0);
          if (cf < F[g + off[j] + t + 1]) F[g + off[j] + t + 1] = cf;
        }
      }
    }
  }
  B[n * S + off[k]] = 0;
  if (k) B[n * S + off[k - 1] + b[k - 1]] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const bb = i * S, g = (i + 1) * S;
    for (let j = 0; j <= k; j++) {
      const bj = j < k ? b[j] : 0;
      for (let t = 0; t <= bj; t++) {
        let best = INF;
        if (t === 0) best = Math.min(best, (a[i] === 1 ? 1 : 0) + B[g + off[j]]);
        else if (t === bj && j < k) best = Math.min(best, (a[i] === 1 ? 1 : 0) + B[g + off[j + 1]]);
        if (j < k && t < bj) best = Math.min(best, (a[i] === 2 ? 1 : 0) + B[g + off[j] + t + 1]);
        B[bb + off[j] + t] = best;
      }
    }
  }
  return { F, B, cost: B[0] };
}
function forcedCost(tab, info, a, i, v) {
  const { b, off, S } = info;
  const k = b.length, INF = 1e9;
  const f = i * S, g = (i + 1) * S;
  let best = INF;
  const add = a[i] === v ? 0 : 1;
  for (let j = 0; j <= k; j++) {
    const bj = j < k ? b[j] : 0;
    for (let t = 0; t <= bj; t++) {
      const c0 = tab.F[f + off[j] + t];
      if (c0 >= INF) continue;
      if (v === 2) {
        if (t === 0) best = Math.min(best, c0 + add + tab.B[g + off[j]]);
        else if (t === bj && j < k) best = Math.min(best, c0 + add + tab.B[g + off[j + 1]]);
      } else if (j < k && t < bj) {
        best = Math.min(best, c0 + add + tab.B[g + off[j] + t + 1]);
      }
    }
  }
  return best;
}
function lineInfo(b) {
  const off = [0];
  for (let j = 0; j < b.length; j++) off.push(off[j] + b[j] + 1);
  return { b, off, S: off[b.length] + 1 };
}
// Placement of a line closest to a (min flips), via table walk.
function bestPlacement(a, info) {
  const tab = lineTables(a, info);
  const { b, off, S } = info;
  const n = a.length, k = b.length;
  const pl = new Int8Array(n);
  let s = 0;
  for (let i = 0; i < n; i++) {
    let j = 0;
    while (j < k && off[j + 1] <= s) j++;
    const t = s - off[j];
    const bj = j < k ? b[j] : 0;
    const g = (i + 1) * S;
    const cE = t === 0 ? (a[i] === 1 ? 1 : 0) + tab.B[g + off[j]]
      : t === bj && j < k ? (a[i] === 1 ? 1 : 0) + tab.B[g + off[j + 1]] : 1e9;
    const cF = j < k && t < bj ? (a[i] === 2 ? 1 : 0) + tab.B[g + off[j] + t + 1] : 1e9;
    if (cF < cE) { pl[i] = 1; s = off[j] + t + 1; }
    else { pl[i] = 2; s = t === 0 ? off[j] : off[j + 1]; }
  }
  return pl;
}

// Min-conflicts local search: cell flips + whole-row placement moves, scored by
// exact per-line min-flip costs from cached DP tables. Deterministic seeded PRNG.
let steps = 0;
let STEP_CAP = 30000;
function localSearch(g0, W, H, rows, cols) {
  const locked = new Uint8Array(W * H);
  for (let i = 0; i < g0.length; i++) locked[i] = g0[i] ? 1 : 0;
  let seed = 2166136261;
  for (let i = 0; i < g0.length; i++) seed = Math.imul(seed ^ (g0[i] + 1), 16777619) >>> 0;
  for (const b of rows) for (const v of b) seed = Math.imul(seed ^ v, 16777619) >>> 0;
  for (const b of cols) for (const v of b) seed = Math.imul(seed ^ v, 16777619) >>> 0;
  const rowInfo = rows.map(lineInfo), colInfo = cols.map(lineInfo);
  const line = new Int8Array(Math.max(W, H));
  const rowTab = new Array(H), colTab = new Array(W);
  const rowCost = new Float64Array(H), colCost = new Float64Array(W);
  function buildRow(g, y) {
    for (let x = 0; x < W; x++) line[x] = g[y * W + x];
    rowTab[y] = lineTables(line.subarray(0, W), rowInfo[y]);
    rowCost[y] = rowTab[y].cost;
  }
  function buildCol(g, x) {
    for (let y = 0; y < H; y++) line[y] = g[y * W + x];
    colTab[x] = lineTables(line.subarray(0, H), colInfo[x]);
    colCost[x] = colTab[x].cost;
  }
  function rowCells(g, y) { for (let x = 0; x < W; x++) line[x] = g[y * W + x]; return line.subarray(0, W); }
  function colCells(g, x) { for (let y = 0; y < H; y++) line[y] = g[y * W + x]; return line.subarray(0, H); }

  let guideG = null, guideTotal = Infinity;
  for (let att = 0; att < 8; att++) {
    let a = (seed ^ Math.imul(att + 1, 2654435761)) >>> 0;
    const rand = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const g = Int8Array.from(g0);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = g[y * W + x] || (rand() < 0.5 ? 1 : 2);
      const pl = bestPlacement(line.subarray(0, W), rowInfo[y]);
      for (let x = 0; x < W; x++) if (!locked[y * W + x]) g[y * W + x] = pl[x];
    }
    let total = 0;
    for (let y = 0; y < H; y++) { buildRow(g, y); total += rowCost[y]; }
    for (let x = 0; x < W; x++) { buildCol(g, x); total += colCost[x]; }
    const tabu = new Int32Array(W * H).fill(-1e9);
    const budget = 16000;
    let step = 0, stall = 0, bestTotal = total;
    while (total > 0 && step < budget && steps < STEP_CAP) {
      step++; steps++;
      // pick a violated line (reservoir sample)
      let pickLi = -1, seen = 0;
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) { seen++; if (rand() < 1 / seen) pickLi = y; }
      for (let x = 0; x < W; x++) if (colCost[x] > 0) { seen++; if (rand() < 1 / seen) pickLi = H + x; }
      if (pickLi < 0) break;
      const isRow = pickLi < H, li = isRow ? pickLi : pickLi - H;
      if (stall > 250 && rand() < 0.5) {
        // whole-row move: replace a row touching the violated line with its best placement
        const y = isRow ? li : (rand() * H) | 0;
        const pl = bestPlacement(rowCells(g, y), rowInfo[y]);
        for (let x = 0; x < W; x++) if (!locked[y * W + x]) g[y * W + x] = pl[x];
        total -= rowCost[y];
        buildRow(g, y); total += rowCost[y];
        for (let x = 0; x < W; x++) { total -= colCost[x]; buildCol(g, x); total += colCost[x]; }
        stall = 0;
        continue;
      }
      const n = isRow ? W : H;
      let bestP = -1, bestDelta = 1e9, candCount = 0;
      const noise = rand() < 0.1;
      for (let i = 0; i < n; i++) {
        const p = isRow ? li * W + i : i * W + li;
        if (locked[p]) continue;
        candCount++;
        if (noise) { if (rand() < 1 / candCount) bestP = p; continue; }
        const x = p % W, y = (p / W) | 0;
        const v = g[p] === 1 ? 2 : 1;
        const d = forcedCost(rowTab[y], rowInfo[y], rowCells(g, y), x, v) - rowCost[y]
          + forcedCost(colTab[x], colInfo[x], colCells(g, x), y, v) - colCost[x];
        const tabuHit = step - tabu[p] < 9 && total + d > 0;
        if (!tabuHit && (d < bestDelta || (d === bestDelta && rand() < 0.3))) { bestDelta = d; bestP = p; }
      }
      if (bestP < 0) break;
      const x = bestP % W, y = (bestP / W) | 0;
      g[bestP] = g[bestP] === 1 ? 2 : 1;
      tabu[bestP] = step;
      total -= rowCost[y] + colCost[x];
      buildRow(g, y); buildCol(g, x);
      total += rowCost[y] + colCost[x];
      if (total < bestTotal) { bestTotal = total; stall = 0; } else stall++;
    }
    if (total < guideTotal) { guideTotal = total; guideG = Int8Array.from(g); }
    if (total === 0) return g;
    if (steps >= STEP_CAP) break;
  }
  return guideG;
}

// CDCL solver: lineSolve (GAC per line) as theory propagator + 1UIP learning.
function cdclSolve(g0, W, H, rows, cols, guide, confCap) {
  const N = W * H;
  const val = new Int8Array(N); // 0 unassigned, 1 true(filled), 2 false(empty)
  const level = new Int32Array(N);
  const reason = new Array(N).fill(null); // null=decision; {lits:[...]} antecedent true-lits; {clause:idx}
  const trail = [];
  const trailLim = [];
  let qhead = 0;
  const activity = new Float64Array(N);
  let varInc = 1;
  const phase = new Int8Array(N); // preferred: 1 true, 2 false
  const targetPhase = new Int8Array(N);
  let bestTrailLen = 0;
  for (let c = 0; c < N; c++) phase[c] = guide && guide[c] ? guide[c] : 2;
  // heap of vars by activity
  const heap = [];
  const heapPos = new Int32Array(N).fill(-1);
  function heapSwap(i, j) {
    const a = heap[i], b = heap[j];
    heap[i] = b; heap[j] = a; heapPos[a] = j; heapPos[b] = i;
  }
  function heapUp(i) {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (activity[heap[p]] >= activity[heap[i]]) break;
      heapSwap(p, i); i = p;
    }
  }
  function heapDown(i) {
    for (;;) {
      let l = 2 * i + 1, r = l + 1, m = i;
      if (l < heap.length && activity[heap[l]] > activity[heap[m]]) m = l;
      if (r < heap.length && activity[heap[r]] > activity[heap[m]]) m = r;
      if (m === i) break;
      heapSwap(i, m); i = m;
    }
  }
  function heapPush(v) {
    if (heapPos[v] >= 0) return;
    heapPos[v] = heap.length;
    heap.push(v);
    heapUp(heap.length - 1);
  }
  function heapPopMax() {
    while (heap.length) {
      const top = heap[0];
      const last = heap.pop();
      heapPos[top] = -1;
      if (heap.length) { heap[0] = last; heapPos[last] = 0; heapDown(0); }
      if (!val[top]) return top;
    }
    return -1;
  }
  function bump(v) {
    activity[v] += varInc;
    if (activity[v] > 1e100) {
      for (let i = 0; i < N; i++) activity[i] *= 1e-100;
      varInc *= 1e-100;
    }
    if (heapPos[v] >= 0) heapUp(heapPos[v]);
  }
  {
    const tmpA = new Int8Array(Math.max(W, H));
    const logit = new Float64Array(N);
    for (let li = 0; li < H + W; li++) {
      const isRow = li < H, n = isRow ? W : H;
      const a = tmpA.subarray(0, n);
      for (let i = 0; i < n; i++) a[i] = isRow ? g0[li * W + i] : g0[i * W + (li - H)];
      const p = marginals(a, isRow ? rows[li] : cols[li - H]);
      if (!p) continue;
      for (let i = 0; i < n; i++) {
        const pc = Math.min(0.999999, Math.max(0.000001, p[i]));
        logit[isRow ? li * W + i : i * W + (li - H)] += Math.log(pc / (1 - pc));
      }
    }
    for (let c = 0; c < N; c++) {
      activity[c] = Math.abs(logit[c]) + (guide && guide[c] && (logit[c] >= 0) === (guide[c] === 1) ? 3 : 0);
      if (!g0[c] && guide && guide[c]) phase[c] = guide[c];
      else if (!g0[c]) phase[c] = logit[c] >= 0 ? 1 : 2;
    }
  }
  for (let c = 0; c < N; c++) heapPush(c);
  // clauses: learned only. lit encoding: 2*v + (sign?1:0); sign 0 = positive x, 1 = not x
  const clauses = []; // {lits:Int32Array, lbd, act, deleted}
  const watchers = new Array(2 * N);
  for (let i = 0; i < 2 * N; i++) watchers[i] = [];
  function litVal(l) {
    const v = val[l >> 1];
    if (!v) return 0;
    return (l & 1) ? (v === 2 ? 1 : -1) : (v === 1 ? 1 : -1);
  }
  function trueLit(v) { return 2 * v + (val[v] === 1 ? 0 : 1); }
  const lineQueue = [];
  const inLineQ = new Uint8Array(H + W);
  const lineVer = new Int32Array(H + W);
  const solvedVer = new Int32Array(H + W).fill(-1);
  let lsCalls = 0;
  function enqueueLines(v) {
    const y = (v / W) | 0, x = v % W;
    lineVer[y]++;
    lineVer[H + x]++;
    if (!inLineQ[y]) { inLineQ[y] = 1; lineQueue.push(y); }
    if (!inLineQ[H + x]) { inLineQ[H + x] = 1; lineQueue.push(H + x); }
  }
  function assign(l, rsn) {
    const v = l >> 1;
    val[v] = (l & 1) ? 2 : 1;
    level[v] = trailLim.length;
    reason[v] = rsn;
    trail.push(l);
    enqueueLines(v);
  }
  function cancelUntil(lvl) {
    if (trailLim.length <= lvl) return;
    const lim = trailLim[lvl];
    for (let i = trail.length - 1; i >= lim; i--) {
      const v = trail[i] >> 1;
      phase[v] = val[v];
      val[v] = 0;
      reason[v] = null;
      lineVer[(v / W) | 0]++;
      lineVer[H + (v % W)]++;
      heapPush(v);
    }
    trail.length = lim;
    trailLim.length = lvl;
    qhead = Math.min(qhead, trail.length);
  }
  // clause UP: returns conflict clause idx or -1
  function propagateClauses() {
    while (qhead < trail.length) {
      const p = trail[qhead++];
      const falseLit = p ^ 1;
      const ws = watchers[falseLit];
      let i = 0;
      while (i < ws.length) {
        const ci = ws[i];
        const cl = clauses[ci];
        if (cl.deleted) { ws[i] = ws[ws.length - 1]; ws.pop(); continue; }
        const lits = cl.lits;
        if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
        // lits[1] is the watched false lit
        if (litVal(lits[0]) === 1) { i++; continue; }
        let found = -1;
        for (let k = 2; k < lits.length; k++) {
          if (litVal(lits[k]) !== -1) { found = k; break; }
        }
        if (found >= 0) {
          const t = lits[1]; lits[1] = lits[found]; lits[found] = t;
          watchers[lits[1]].push(ci);
          ws[i] = ws[ws.length - 1]; ws.pop();
          continue;
        }
        const v0 = litVal(lits[0]);
        if (v0 === -1) return ci;
        assign(lits[0], { clause: ci });
        i++;
      }
    }
    return -1;
  }
  const lineArr = new Int8Array(Math.max(W, H));
  // line propagation: returns conflict lits array (true lits) or null
  function propagateLines() {
    while (lineQueue.length) {
      const li = lineQueue.pop();
      inLineQ[li] = 0;
      if (solvedVer[li] === lineVer[li]) continue;
      solvedVer[li] = lineVer[li];
      lsCalls++;
      const isRow = li < H, n = isRow ? W : H;
      const a = lineArr.subarray(0, n);
      const assigned = [];
      for (let i = 0; i < n; i++) {
        const c = isRow ? li * W + i : i * W + (li - H);
        a[i] = val[c];
        if (val[c]) assigned.push(trueLit(c));
      }
      const before = Int8Array.from(a);
      const r = lineSolve(a, isRow ? rows[li] : cols[li - H]);
      if (r === -1) {
        // minimize conflict: greedily drop assigned cells not needed for contradiction
        const clue = isRow ? rows[li] : cols[li - H];
        const cur = Int8Array.from(a);
        let checks = 0;
        for (let i = 0; i < n; i++) {
          if (!cur[i]) continue;
          if (checks > 80) break;
          const savedV = cur[i];
          cur[i] = 0;
          const t2 = Int8Array.from(cur);
          checks++;
          if (lineSolve(t2, clue) !== -1) cur[i] = savedV;
        }
        const lits = [];
        for (let i = 0; i < n; i++) {
          if (!cur[i]) continue;
          const c = isRow ? li * W + i : i * W + (li - H);
          lits.push(trueLit(c));
        }
        return lits;
      }
      if (r === 1) {
        for (let i = 0; i < n; i++) {
          if (before[i] || !a[i]) continue;
          const c = isRow ? li * W + i : i * W + (li - H);
          assign(2 * c + (a[i] === 1 ? 0 : 1), { lits: assigned, line: li, pos: i, val: a[i], tight: null });
        }
      }
    }
    return null;
  }
  function propagateAll() {
    for (;;) {
      const ci = propagateClauses();
      if (ci >= 0) {
        const cl = clauses[ci];
        const lits = [];
        for (const l of cl.lits) lits.push(l ^ 1); // true lits of the conflict
        return lits;
      }
      const conf = propagateLines();
      if (conf) return conf;
      if (qhead >= trail.length && !lineQueue.length) return null;
    }
  }
  const seen = new Uint8Array(N);
  const tightArr = new Int8Array(Math.max(W, H));
  const tightCache = new Map();
  const witnessF = new Uint32Array(72 * 4);
  // witness placement of line with partial assignment a (0=unknown), or null
  function witness(a, clue) {
    const n = a.length, k = clue.length;
    const { fillMask, closeMask, gapMask, endB } = lineMasks(clue);
    const F = witnessF;
    F.fill(0, 0, (n + 1) * 4);
    F[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = a[i], f = i * 4, g = (i + 1) * 4;
      if (v !== 1) for (let w = 0; w < 4; w++) {
        let x = (F[f + w] & closeMask[w]) << 1;
        if (w) x |= (F[f + w - 1] & closeMask[w - 1]) >>> 31;
        F[g + w] |= (F[f + w] & gapMask[w]) | x;
      }
      if (v !== 2) for (let w = 0; w < 4; w++) {
        let x = (F[f + w] & fillMask[w]) << 1;
        if (w) x |= (F[f + w - 1] & fillMask[w - 1]) >>> 31;
        F[g + w] |= x;
      }
    }
    let endState = -1;
    for (let w = 0; w < 4; w++) {
      const bits = F[n * 4 + w] & endB[w];
      if (bits) { endState = w * 32 + (31 - Math.clz32(bits)); break; }
    }
    if (endState < 0) return null;
    const off = lineMasks(clue).off;
    const pl = new Int8Array(n);
    let s = endState;
    for (let i = n - 1; i >= 0; i--) {
      let j = k;
      while (j > 0 && off[j] > s) j--;
      const t = s - off[j];
      let done = false;
      if (a[i] !== 2 && t > 0) {
        const ps = s - 1;
        if (F[i * 4 + (ps >> 5)] & (1 << (ps & 31))) { pl[i] = 1; s = ps; done = true; }
      }
      if (!done && a[i] !== 1) {
        if (t === 0) {
          if (F[i * 4 + (s >> 5)] & (1 << (s & 31))) { pl[i] = 2; done = true; }
          else if (j > 0) {
            const ps = off[j - 1] + clue[j - 1];
            if (F[i * 4 + (ps >> 5)] & (1 << (ps & 31))) { pl[i] = 2; s = ps; done = true; }
          }
        }
      }
      if (!done) return null;
    }
    return pl;
  }
  function tightReason(rsn) {
    if (rsn.tight) return rsn.tight;
    const li = rsn.line;
    if (li === undefined || rsn.lits.length <= 12) { rsn.tight = rsn.lits; return rsn.tight; }
    let h = 2166136261;
    for (const l of rsn.lits) h = Math.imul(h ^ (l + 1), 16777619);
    h = (Math.imul(h ^ li, 16777619) ^ rsn.pos) >>> 0;
    const cached = tightCache.get(h);
    if (cached && cached.li === li && cached.pos === rsn.pos && cached.val === rsn.val) {
      const litSet = new Set(rsn.lits);
      let subset = true;
      for (const l of cached.S) if (!litSet.has(l)) { subset = false; break; }
      if (subset) { rsn.tight = cached.S; return cached.S; }
    }
    const isRow = li < H, n = isRow ? W : H;
    const clue = isRow ? rows[li] : cols[li - H];
    const ants = rsn.lits.map((l) => {
      const v = l >> 1;
      const pos = isRow ? v % W : (v / W) | 0;
      return { pos, val: (l & 1) ? 2 : 1, lit: l };
    });
    const S = [];
    const test = tightArr.subarray(0, n);
    const opp = rsn.val === 1 ? 2 : 1;
    for (let iter = 0; iter < 40; iter++) {
      test.fill(0);
      for (const a2 of S) test[a2.pos] = a2.val;
      test[rsn.pos] = opp;
      const w = witness(test, clue);
      if (!w) break;
      // find antecedent blocking this witness (disagrees with w), prefer closest to rsn.pos
      let best = null, bestD = Infinity;
      for (const a2 of ants) {
        if (w[a2.pos] !== a2.val && !S.includes(a2)) {
          const d = Math.abs(a2.pos - rsn.pos);
          if (d < bestD) { bestD = d; best = a2; }
        }
      }
      if (!best) break; // should not happen
      S.push(best);
    }
    rsn.tight = S.map((a2) => a2.lit);
    { // verify; fall back to full reason if tightening failed
      const t3 = new Int8Array(n);
      for (const a2 of S) t3[a2.pos] = a2.val;
      const r3 = lineSolve(t3, clue);
      if (r3 === -1 || t3[rsn.pos] !== rsn.val) rsn.tight = rsn.lits;
    }
    if (tightCache.size < 200000) tightCache.set(h, { li, pos: rsn.pos, val: rsn.val, S: rsn.tight });
    return rsn.tight;
  }
  function analyze(confLits) {
    const learnt = [0];
    let pathC = 0;
    let p = -1;
    let idx = trail.length - 1;
    let cur = confLits;
    const curLevel = trailLim.length;
    for (;;) {
      for (const tl of cur) {
        const v = tl >> 1;
        if (seen[v] || level[v] === 0) continue;
        bump(v);
        seen[v] = 1;
        if (level[v] >= curLevel) pathC++;
        else learnt.push(tl ^ 1);
      }
      while (idx >= 0 && !seen[trail[idx] >> 1]) idx--;
      p = trail[idx--];
      seen[p >> 1] = 0;
      pathC--;
      if (pathC <= 0) break;
      const rsn = reason[p >> 1];
      if (!rsn) break; // decision: should not happen with pathC>0
      if (rsn.clause !== undefined) {
        const cl = clauses[rsn.clause];
        cur = [];
        for (const l of cl.lits) if (l !== p) cur.push(l ^ 1);
      } else {
        cur = tightReason(rsn);
      }
    }
    learnt[0] = p ^ 1;
    // self-subsuming minimization (MiniSat style): seen[] marks learnt vars here
    const origLearnt = [...learnt];
    let abstract = 0;
    for (const l of learnt) abstract |= 1 << (level[l >> 1] & 31);
    const toc = [];
    const stack = [];
    function litRedundant(v) {
      stack.length = 0;
      stack.push(v);
      const top = toc.length;
      while (stack.length) {
        const u = stack.pop();
        const rsn = reason[u];
        if (!rsn) { for (let i = top; i < toc.length; i++) seen[toc[i]] = 0; toc.length = top; return false; }
        let ants;
        if (rsn.clause !== undefined) {
          ants = [];
          for (const l of clauses[rsn.clause].lits) if ((l >> 1) !== u) ants.push(l >> 1);
        } else ants = rsn.lits.map((l) => l >> 1);
        for (const w of ants) {
          if (!seen[w] && level[w] > 0) {
            if (reason[w] && ((1 << (level[w] & 31)) & abstract)) {
              seen[w] = 1;
              stack.push(w);
              toc.push(w);
            } else {
              for (let i = top; i < toc.length; i++) seen[toc[i]] = 0;
              toc.length = top;
              return false;
            }
          }
        }
      }
      return true;
    }
    const minimized = [learnt[0]];
    for (let i = 1; i < learnt.length; i++) {
      if (!litRedundant(learnt[i] >> 1)) minimized.push(learnt[i]);
    }
    learnt.length = 0;
    learnt.push(...minimized);
    for (const v of toc) seen[v] = 0;
    for (const l of origLearnt) seen[l >> 1] = 0;
    // LBD
    const lvls = new Set();
    for (const l of learnt) lvls.add(level[l >> 1]);
    return { learnt, lbd: lvls.size };
  }
  function addClause(lits, lbd) {
    const ci = clauses.length;
    clauses.push({ lits: Int32Array.from(lits), lbd, act: 0, deleted: false });
    if (lits.length >= 2) {
      watchers[lits[0]].push(ci);
      watchers[lits[1]].push(ci);
    }
    return ci;
  }
  function reduceDB() {
    const alive = clauses.filter((c) => !c.deleted);
    if (alive.length < 30000) return;
    alive.sort((a, b) => (a.lbd - b.lbd) || (b.act - a.act));
    const kill = alive.slice(alive.length >> 1);
    for (const c of kill) if (c.lbd > 2) c.deleted = true;
  }
  // root assignments from g0
  for (let c = 0; c < N; c++) if (g0[c]) assign(2 * c + (g0[c] === 1 ? 0 : 1), null);
  for (let c = 0; c < N; c++) if (g0[c]) { level[c] = 0; reason[c] = { lits: [] }; }
  let conf = propagateAll();
  if (conf) return null;
  let conflicts = 0;
  const placementQueue = [];
  function computePlacementQueue() {
    // find line with min placement count (<=48), enumerate placements, queue best placement cells
    const tmpA = new Int8Array(Math.max(W, H));
    let bLine = -1, bCnt = Infinity;
    for (let li = 0; li < H + W; li++) {
      const isRow = li < H, n = isRow ? W : H;
      const a = tmpA.subarray(0, n);
      let u = 0;
      for (let i = 0; i < n; i++) { const c = isRow ? li * W + i : i * W + (li - H); a[i] = val[c]; if (!val[c]) u++; }
      if (!u) continue;
      const b = isRow ? rows[li] : cols[li - H], k = b.length;
      const off = [0];
      for (let j = 0; j < k; j++) off.push(off[j] + b[j] + 1);
      const S = off[k] + 1;
      let cur = new Float64Array(S), nxt = new Float64Array(S);
      cur[0] = 1;
      for (let i = 0; i < n; i++) {
        nxt.fill(0);
        const fx = a[i];
        for (let j = 0; j <= k; j++) {
          const bj = j < k ? b[j] : 0;
          for (let t = 0; t <= bj; t++) {
            const c0 = cur[off[j] + t];
            if (!c0) continue;
            if (fx !== 1) {
              if (t === 0) nxt[off[j]] += c0;
              else if (t === bj) nxt[off[j + 1]] += c0;
            }
            if (fx !== 2 && j < k && t < bj) nxt[off[j] + t + 1] += c0;
          }
        }
        const ta = cur; cur = nxt; nxt = ta;
      }
      const cnt = cur[off[k]] + (k ? cur[off[k - 1] + b[k - 1]] : 0);
      if (cnt > 0 && cnt < bCnt) { bCnt = cnt; bLine = li; }
    }
    if (bLine < 0 || bCnt > 48) return;
    const isRow = bLine < H, n = isRow ? W : H;
    const b = isRow ? rows[bLine] : cols[bLine - H], k = b.length;
    const a = tmpA.subarray(0, n);
    for (let i = 0; i < n; i++) a[i] = val[isRow ? bLine * W + i : i * W + (bLine - H)];
    const p = marginals(a, b);
    if (!p) return;
    const off = [0];
    for (let j = 0; j < k; j++) off.push(off[j] + b[j] + 1);
    const S = off[k] + 1;
    const sufMin = new Array(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) sufMin[j] = b[j] + (j + 1 < k ? 1 + sufMin[j + 1] : 0);
    const pls = [];
    const row = new Int8Array(n);
    let nodesE = 0;
    (function rec(x, j, t, sc) {
      if (pls.length >= 64 || ++nodesE > 60000) return;
      const need = t > 0 ? (b[j] - t) + (j + 1 < k ? 1 + sufMin[j + 1] : 0) : sufMin[j];
      if (n - x < need) return;
      if (x === n) {
        if (j === k || (j === k - 1 && t === b[j])) pls.push({ row: Int8Array.from(row), sc });
        return;
      }
      const bj = j < k ? b[j] : 0;
      const fx = a[x];
      const pc = Math.min(0.999999, Math.max(0.000001, p[x]));
      const lg = Math.log(pc / (1 - pc));
      const opts = [];
      if (fx !== 2 && j < k && t < bj) opts.push(1);
      if (fx !== 1 && (t === 0 || t === bj)) opts.push(2);
      opts.sort((u, v2) => (v2 === 1 ? lg : -lg) - (u === 1 ? lg : -lg));
      for (const v of opts) {
        row[x] = v;
        rec(x + 1, v === 1 ? j : (t === 0 ? j : j + 1), v === 1 ? t + 1 : 0, sc + (v === 1 ? lg : -lg));
        if (pls.length >= 64 || nodesE > 60000) return;
      }
    })(0, 0, 0, 0);
    if (!pls.length) return;
    pls.sort((x, y2) => y2.sc - x.sc);
    const best = pls[0].row;
    const cells = [];
    for (let i = 0; i < n; i++) {
      const c = isRow ? bLine * W + i : i * W + (bLine - H);
      if (!val[c]) cells.push({ c, v: best[i], act: activity[c] });
    }
    cells.sort((x, y2) => x.act - y2.act);
    for (const { c, v } of cells) { phase[c] = v; placementQueue.push(c); }
  }
  let lubyIdx = 1;
  function luby(i) {
    let k = 1;
    while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return luby(i - (1 << (k - 1)) + 1);
  }
  let restartAt = 100 * luby(lubyIdx);
  for (;;) {
    conf = propagateAll();
    if (!conf) {
      // if all assigned, verify every line; a violated line becomes a conflict
      let allAssigned = trail.length >= N;
      if (allAssigned) {
        for (let li = 0; li < H + W && !conf; li++) {
          const isRow = li < H, n = isRow ? W : H;
          const a = lineArr.subarray(0, n);
          const assigned = [];
          for (let i = 0; i < n; i++) {
            const c = isRow ? li * W + i : i * W + (li - H);
            a[i] = val[c];
            assigned.push(trueLit(c));
          }
          if (lineSolve(a, isRow ? rows[li] : cols[li - H]) === -1) conf = assigned;
        }
      }
    }
    if (conf) {
      conflicts++;
      work++;
      if (trailLim.length === 0) return null;
      const { learnt, lbd } = analyze(conf);
      varInc *= 1.0526315789; // 1/0.95
      let bt = 0, btIdx = 1;
      for (let i = 1; i < learnt.length; i++) {
        const lv = level[learnt[i] >> 1];
        if (lv > bt) { bt = lv; btIdx = i; }
      }
      if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[btIdx]; learnt[btIdx] = t; }
      cancelUntil(bt);
      const ci = addClause(learnt, lbd);
      assign(learnt[0], { clause: ci });
      if (conflicts % 3000 === 0) {
        // dynamic phases from marginals on level-0 assignment
        const tmpA = new Int8Array(Math.max(W, H));
        const logit = new Float64Array(N);
        for (let li = 0; li < H + W; li++) {
          const isRow = li < H, n = isRow ? W : H;
          const a = tmpA.subarray(0, n);
          for (let i = 0; i < n; i++) { const c = isRow ? li * W + i : i * W + (li - H); a[i] = level[c] === 0 ? val[c] : 0; }
          const p = marginals(a, isRow ? rows[li] : cols[li - H]);
          if (!p) continue;
          for (let i = 0; i < n; i++) {
            const pc = Math.min(0.999999, Math.max(0.000001, p[i]));
            logit[isRow ? li * W + i : i * W + (li - H)] += Math.log(pc / (1 - pc));
          }
        }
        for (let c = 0; c < N; c++) phase[c] = logit[c] >= 0 ? 1 : 2;
      }
      if (conflicts % 2000 === 0) {
        reduceDB();
      }
      if (conflicts >= restartAt) {
        cancelUntil(0);
        lubyIdx++;
        restartAt = conflicts + 100 * luby(lubyIdx);
      }
      if (conflicts > confCap) return null;
    } else {
      const v = heapPopMax();
      if (v < 0) {
        const g = new Int8Array(N);
        for (let c = 0; c < N; c++) g[c] = val[c];
        return g;
      }
      trailLim.push(trail.length);
      assign(2 * v + (phase[v] === 1 ? 0 : 1), null);
    }
  }
}

function lineCosts(grid, W, H, rows, cols) {
  const costs = new Float64Array(H + W);
  const tmp = new Int8Array(Math.max(W, H));
  for (let li = 0; li < H + W; li++) {
    const isRow = li < H, n = isRow ? W : H;
    const b = isRow ? rows[li] : cols[li - H];
    const a = tmp.subarray(0, n);
    for (let i = 0; i < n; i++) a[i] = isRow ? grid[li * W + i] : grid[i * W + (li - H)];
    const off = [0];
    for (let j = 0; j < b.length; j++) off.push(off[j] + b[j] + 1);
    costs[li] = lineTables(a, { b, off, S: off[b.length] + 1 }).cost;
  }
  return costs;
}

function gridSolves(grid, W, H, rows, cols) {
  const costs = lineCosts(grid, W, H, rows, cols);
  for (let i = 0; i < costs.length; i++) if (costs[i] > 0) return false;
  return true;
}

function solve(W, H, rows, cols) {
  work = 0;
  steps = 0;
  workLimit = WORK_CAP;
  const g0 = new Int8Array(W * H);
  if (!propagate(g0, W, H, rows, cols, null)) return { g: g0, W, H };
  let done = true;
  for (let i = 0; i < g0.length; i++) if (!g0[i]) { done = false; break; }
  if (done) return { g: g0, W, H };
  STEP_CAP = W * H > 2600 ? 5000 : 30000;
  const guide = localSearch(g0, W, H, rows, cols);
  if (guide && gridSolves(guide, W, H, rows, cols)) return { g: guide, W, H };
  const area = W * H;
  const confCap = area <= 900 ? 30000 : area <= 2600 ? 40000 : 1000;
  const r = cdclSolve(g0, W, H, rows, cols, guide ?? g0, confCap);
  if (r) return { g: r, W, H };
  return { g: g0, W, H };
}

for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W0, H0] = lines[0].split(' ').map(Number);
  const parse = (s) => {
    const p = s.trim().split(/\s+/).map(Number);
    return p.length === 1 && p[0] === 0 ? [] : p;
  };
  const rows = lines.slice(1, 1 + H0).map(parse);
  const cols = lines.slice(1 + H0, 1 + H0 + W0).map(parse);
  const { g, W, H } = solve(W0, H0, rows, cols);
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
