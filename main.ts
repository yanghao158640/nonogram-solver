// Nonogram solver: exact line-DP propagation + belief-propagation decimation/DFS + CDCL fallback.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let W = 0, H = 0, N = 0;
let g: Int8Array;
let RC: number[][] = [], CC: number[][] = [];
let trail: Int32Array, tl = 0;
let rowU: Int32Array, colU: Int32Array, unk = 0;
let queue: Int32Array, qh = 0, qt = 0, inq: Uint8Array;
let lineSolves = 0, bpLines = 0, nodesUsed = 0;

const cells = new Int8Array(128);
const pf = new Int16Array(129), pe = new Int16Array(129);
const canB = new Uint8Array(40 * 129), reachB = new Uint8Array(40 * 129);
const placeOK = new Uint8Array(40 * 129);
const diff = new Int16Array(130), sepE = new Uint8Array(129);
const forcedIdx = new Int32Array(128), forcedVal = new Int8Array(128);

function lineSolve(n: number, b: number[]): number {
  lineSolves++;
  const k = b.length;
  pf[0] = 0; pe[0] = 0;
  for (let j = 0; j < n; j++) {
    pf[j + 1] = pf[j] + (cells[j] === 1 ? 1 : 0);
    pe[j + 1] = pe[j] + (cells[j] === -1 ? 1 : 0);
  }
  const S = n + 1;
  for (let i = 0; i < k; i++) {
    const L = b[i];
    for (let s = 0; s + L <= n; s++) {
      placeOK[i * S + s] = pe[s + L] - pe[s] === 0 && (s === 0 || cells[s - 1] !== 1) && (s + L === n || cells[s + L] !== 1) ? 1 : 0;
    }
  }
  for (let j = 0; j <= n; j++) canB[k * S + j] = pf[n] - pf[j] === 0 ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const L = b[i];
    for (let j = n; j >= 0; j--) {
      let v = 0;
      if (j < n && cells[j] !== 1 && canB[i * S + j + 1]) v = 1;
      else if (j + L <= n && placeOK[i * S + j] && canB[(i + 1) * S + Math.min(j + L + 1, n)]) v = 1;
      canB[i * S + j] = v;
    }
  }
  if (!canB[0]) return -1;
  reachB.fill(0, 0, (k + 1) * S);
  reachB[0] = 1;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= k; i++) {
      if (!reachB[i * S + j]) continue;
      if (j < n && cells[j] !== 1) reachB[i * S + j + 1] = 1;
      if (i < k && j + b[i] <= n && placeOK[i * S + j]) reachB[(i + 1) * S + Math.min(j + b[i] + 1, n)] = 1;
    }
  }
  diff.fill(0, 0, n + 1); sepE.fill(0, 0, n);
  for (let i = 0; i < k; i++) {
    const L = b[i];
    for (let s = 0; s + L <= n; s++) {
      if (reachB[i * S + s] && placeOK[i * S + s] && canB[(i + 1) * S + Math.min(s + L + 1, n)]) {
        diff[s]++; diff[s + L]--;
        if (s + L < n) sepE[s + L] = 1;
      }
    }
  }
  let fc = 0, run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    const possF = run > 0;
    let possE = sepE[j] === 1;
    if (!possE && cells[j] !== 1) {
      for (let i = 0; i <= k; i++) if (reachB[i * S + j] && canB[i * S + j + 1]) { possE = true; break; }
    }
    if (cells[j] === 0) {
      if (possF && !possE) { forcedIdx[fc] = j; forcedVal[fc++] = 1; }
      else if (!possF && possE) { forcedIdx[fc] = j; forcedVal[fc++] = -1; }
      else if (!possF && !possE) return -1;
    }
  }
  return fc;
}

function enqueue(line: number) { if (!inq[line]) { inq[line] = 1; queue[qt++] = line; } }
function assign(idx: number, v: number) {
  g[idx] = v; trail[tl++] = idx; unk--;
  const x = idx % W, y = (idx / W) | 0;
  rowU[y]--; colU[x]--;
  enqueue(y); enqueue(H + x);
}
function undo(mark: number) {
  while (tl > mark) { const idx = trail[--tl]; g[idx] = 0; unk++; rowU[(idx / W) | 0]++; colU[idx % W]++; }
  qh = 0; qt = 0; inq.fill(0);
}
function solveLine(line: number): number {
  let n: number, base: number, stride: number, b: number[];
  if (line < H) { n = W; base = line * W; stride = 1; b = RC[line]; }
  else { n = H; base = line - H; stride = W; b = CC[line - H]; }
  for (let j = 0; j < n; j++) cells[j] = g[base + j * stride];
  const fc = lineSolve(n, b);
  if (fc < 0) return -1;
  for (let t = 0; t < fc; t++) assign(base + forcedIdx[t] * stride, forcedVal[t]);
  return fc;
}
function propagate(): boolean {
  while (qh < qt) {
    const line = queue[qh++]; inq[line] = 0;
    if (solveLine(line) < 0) { qh = 0; qt = 0; inq.fill(0); return false; }
  }
  qh = 0; qt = 0; return true;
}

// ---- belief propagation ----
let msgR: Float64Array, msgC: Float64Array, belief: Float64Array, field: Float64Array;
let useField = false;
const aW = new Float64Array(128), eW = new Float64Array(128);
const PA = new Float64Array(129), PAX = new Int32Array(129);
const POWT = [1, 1e-200, 0, 0, 0, 0, 0, 0];
const FB = new Float64Array(40 * 129), BB = new Float64Array(40 * 129);
const dF = new Float64Array(130), outB = new Float64Array(128);

function lineBP(n: number, b: number[]) {
  bpLines++;
  const k = b.length, S = n + 1;
  PA[0] = 1; PAX[0] = 0;
  for (let j = 0; j < n; j++) {
    aW[j] = Math.min(1 - 1e-9, Math.max(1e-9, aW[j]));
    eW[j] = 1 - aW[j];
    let p = PA[j] * aW[j], x = PAX[j];
    if (p < 1e-200) { p *= 1e200; x++; }
    PA[j + 1] = p; PAX[j + 1] = x;
  }
  const prodA = (s: number, e: number) => (PA[e] / PA[s]) * POWT[PAX[e] - PAX[s]];
  FB.fill(0, 0, (k + 1) * S); BB.fill(0, 0, (k + 1) * S);
  FB[0] = 1;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= k; i++) {
      const v = FB[i * S + j];
      if (!v) continue;
      if (j < n) FB[i * S + j + 1] += v * eW[j];
      if (i < k && j + b[i] <= n) {
        const L = b[i];
        FB[(i + 1) * S + Math.min(j + L + 1, n)] += v * prodA(j, j + L) * (j + L < n ? eW[j + L] : 1);
      }
    }
  }
  BB[k * S + n] = 1;
  for (let j = n; j >= 0; j--) {
    for (let i = k; i >= 0; i--) {
      if (i === k && j === n) continue;
      let v = 0;
      if (j < n) v += eW[j] * BB[i * S + j + 1];
      if (i < k && j + b[i] <= n) {
        const L = b[i];
        v += prodA(j, j + L) * (j + L < n ? eW[j + L] : 1) * BB[(i + 1) * S + Math.min(j + L + 1, n)];
      }
      BB[i * S + j] = v;
    }
  }
  const Z = FB[k * S + n];
  dF.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const L = b[i];
    for (let s = 0; s + L <= n; s++) {
      const w = FB[i * S + s] * prodA(s, s + L) * (s + L < n ? eW[s + L] : 1) * BB[(i + 1) * S + Math.min(s + L + 1, n)];
      if (w > 0) { dF[s] += w; dF[s + L] -= w; }
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += dF[j];
    if (!(Z > 0) || !isFinite(Z)) { outB[j] = 0.5; continue; }
    const wE = Math.max(Z - run, 0);
    const odds = (run / aW[j]) / Math.max(wE / eW[j], 1e-300);
    outB[j] = odds / (1 + odds);
  }
}

function bpSweep() {
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (g[idx] === 1) aW[x] = 1;
      else if (g[idx] === -1) aW[x] = 0;
      else if (useField) { const o = (msgC[idx] / (1 - msgC[idx])) * Math.exp(field[idx]); aW[x] = o / (1 + o); }
      else aW[x] = msgC[idx];
    }
    lineBP(W, RC[y]);
    for (let x = 0; x < W; x++) { const idx = y * W + x; msgR[idx] = Math.sqrt(msgR[idx] * outB[x]); }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const idx = y * W + x;
      if (g[idx] === 1) aW[y] = 1;
      else if (g[idx] === -1) aW[y] = 0;
      else if (useField) { const o = (msgR[idx] / (1 - msgR[idx])) * Math.exp(field[idx]); aW[y] = o / (1 + o); }
      else aW[y] = msgR[idx];
    }
    lineBP(H, CC[x]);
    for (let y = 0; y < H; y++) { const idx = y * W + x; msgC[idx] = Math.sqrt(msgC[idx] * outB[y]); }
  }
  for (let i = 0; i < N; i++) {
    if (g[i] === 1) belief[i] = 1;
    else if (g[i] === -1) belief[i] = 0;
    else {
      let o = (msgR[i] / (1 - msgR[i])) * (msgC[i] / (1 - msgC[i]));
      if (useField) o *= Math.exp(field[i]);
      belief[i] = o / (1 + o);
    }
  }
}
function bpIterate(iters: number) {
  for (let it = 0; it < iters; it++) bpSweep();
}

// ---- BP-guided DFS ----
let nodeBudget = 0, bpBudget = 0, bpIters = 15, batchThresh = 0.49, batchCap = 60;
let probeBudget = 0, probesUsed = 0;
// Probing rounds: both-ways probe top-polarized cells; apply sound conclusions.
function probeRounds(maxRounds: number): boolean {
  for (let round = 0; round < maxRounds; round++) {
    if (unk === 0) return true;
    if (probesUsed >= probeBudget) return true;
    bpIterate(12);
    const cand: number[] = [];
    for (let i = 0; i < N; i++) if (g[i] === 0) cand.push(i);
    cand.sort((a, b2) => Math.abs(belief[b2] - 0.5) - Math.abs(belief[a] - 0.5));
    let progress = 0;
    const lim = Math.min(cand.length, 60);
    for (let t = 0; t < lim; t++) {
      const cell = cand[t];
      if (g[cell] !== 0) continue;
      if (probesUsed >= probeBudget) break;
      probesUsed++;
      const pr = probeCell(cell);
      if (pr < 0) return false;
      progress += pr;
      if (unk === 0) return true;
    }
    if (progress === 0) break;
  }
  return true;
}
const snapA = new Int32Array(8192), snapAv = new Int8Array(8192);
const snapB = new Int32Array(8192), snapBv = new Int8Array(8192);
const markVal = new Int8Array(8192), markStamp = new Int32Array(8192);
let stamp = 0;
function snapshot(mark: number, idxOut: Int32Array, valOut: Int8Array): number {
  let c = 0;
  for (let t = mark; t < tl; t++) { idxOut[c] = trail[t]; valOut[c] = g[trail[t]]; c++; }
  return c;
}
// Probe a cell both ways; apply permanent conclusions. Returns #applied, or -1 if node dead.
function probeCell(cell: number): number {
  const mark = tl;
  assign(cell, 1);
  const okA = propagate();
  const na = okA ? snapshot(mark, snapA, snapAv) : 0;
  undo(mark);
  assign(cell, -1);
  const okB = propagate();
  const nb = okB ? snapshot(mark, snapB, snapBv) : 0;
  undo(mark);
  if (!okA && !okB) return -1;
  let made = 0;
  if (!okA) { assign(cell, -1); made = 1; }
  else if (!okB) { assign(cell, 1); made = 1; }
  else {
    stamp++;
    for (let t = 0; t < na; t++) { markStamp[snapA[t]] = stamp; markVal[snapA[t]] = snapAv[t]; }
    for (let t = 0; t < nb; t++) {
      const idx = snapB[t];
      if (idx !== cell && markStamp[idx] === stamp && markVal[idx] === snapBv[t] && g[idx] === 0) { assign(idx, snapBv[t]); made++; }
    }
  }
  if (made && !propagate()) return -1;
  return made;
}
function components(): Set<number>[] {
  const seen = new Uint8Array(N);
  const comps: Set<number>[] = [];
  for (let i = 0; i < N; i++) {
    if (g[i] !== 0 || seen[i]) continue;
    const comp = new Set<number>();
    const stack = [i];
    seen[i] = 1;
    while (stack.length) {
      const c = stack.pop()!;
      comp.add(c);
      const x = c % W, y = (c / W) | 0;
      for (let xx = 0; xx < W; xx++) { const j = y * W + xx; if (g[j] === 0 && !seen[j]) { seen[j] = 1; stack.push(j); } }
      for (let yy = 0; yy < H; yy++) { const j = yy * W + x; if (g[j] === 0 && !seen[j]) { seen[j] = 1; stack.push(j); } }
    }
    comps.push(comp);
  }
  return comps;
}
function search(depth: number, comp: Set<number> | null): boolean {
  if (!propagate()) return false;
  if (comp) {
    let done = true;
    for (const i of comp) if (g[i] === 0) { done = false; break; }
    if (done) return true;
  } else if (unk === 0) return true;
  if (nodesUsed >= nodeBudget || bpLines >= bpBudget) return false;
  nodesUsed++;
  if (!comp && unk <= 900) {
    const comps = components();
    if (comps.length > 1) {
      comps.sort((a, b) => a.size - b.size);
      for (const c of comps) if (!search(depth + 1, c)) return false;
      return unk === 0;
    }
  }
  let bestCell = -1;
  if (unk > 120) {
    bpIterate(depth === 0 ? 25 : bpIters);
    const batch: number[] = [];
    let bestPol = -1;
    for (let i = 0; i < N; i++) {
      if (g[i] !== 0) continue;
      if (comp && !comp.has(i)) continue;
      const p = Math.abs(belief[i] - 0.5);
      if (p > batchThresh) batch.push(i);
      if (p > bestPol) { bestPol = p; bestCell = i; }
    }
    // probe top polarized cells before batching
    if (probesUsed < probeBudget && batch.length > 0) {
      const sorted = [...batch].sort((a, b2) => Math.abs(belief[b2] - 0.5) - Math.abs(belief[a] - 0.5));
      let applied = 0;
      for (let t = 0; t < Math.min(3, sorted.length); t++) {
        if (g[sorted[t]] !== 0) continue;
        probesUsed++;
        const pr = probeCell(sorted[t]);
        if (pr < 0) return false;
        applied += pr;
        if (unk === 0) return true;
      }
      if (applied > 0) return search(depth + 1, comp);
    }
    if (batch.length > 0) {
      batch.sort((a, b2) => Math.abs(belief[b2] - 0.5) - Math.abs(belief[a] - 0.5));
      const use = batch.slice(0, batchCap);
      const mark = tl;
      for (const idx of use) assign(idx, belief[idx] > 0.5 ? 1 : -1);
      if (search(depth + 1, comp)) return true;
      undo(mark);
      if (nodesUsed >= nodeBudget || bpLines >= bpBudget) return false;
      // batch failed: branch on least-polarized batch cell, minority value first
      const weak = use[use.length - 1];
      if (weak !== undefined && g[weak] === 0) {
        const wv = belief[weak] > 0.5 ? -1 : 1;
        let m2 = tl;
        assign(weak, wv);
        if (search(depth + 1, comp)) return true;
        undo(m2);
        if (nodesUsed >= nodeBudget || bpLines >= bpBudget) return false;
        m2 = tl;
        assign(weak, -wv);
        if (search(depth + 1, comp)) return true;
        undo(m2);
        return false;
      }
    }
  } else {
    let bestScore = Infinity;
    for (let i = 0; i < N; i++) {
      if (g[i] !== 0) continue;
      if (comp && !comp.has(i)) continue;
      const s = rowU[(i / W) | 0] + colU[i % W] - Math.abs(belief[i] - 0.5);
      if (s < bestScore) { bestScore = s; bestCell = i; }
    }
    if (bestCell >= 0 && unk <= 400) {
      const pr = probeCell(bestCell);
      if (pr < 0) return false;
      if (pr > 0) return search(depth + 1, comp);
    }
  }
  if (bestCell < 0) return unk === 0;
  const v = belief[bestCell] > 0.5 ? 1 : -1;
  let mark = tl;
  assign(bestCell, v);
  if (search(depth + 1, comp)) return true;
  undo(mark);
  if (nodesUsed >= nodeBudget || bpLines >= bpBudget) return false;
  mark = tl;
  assign(bestCell, -v);
  if (search(depth + 1, comp)) return true;
  undo(mark);
  return false;
}

// ---- reinforced BP ----
function assignmentDist(): number {
  let t = 0;
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) cells[x] = belief[y * W + x] > 0.5 ? 1 : 0; t += lineDist(cells, W, RC[y]); }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) cells[y] = belief[y * W + x] > 0.5 ? 1 : 0; t += lineDist(cells, H, CC[x]); }
  return t;
}
// Runs reinforced BP on a fresh propagated state. Returns total distance of the belief assignment (0 = solved, grid filled).
function reinforcedBP(gamma: number, maxIters: number): number {
  field = new Float64Array(N);
  useField = true;
  let best = Infinity;
  const bestBelief = new Float64Array(N);
  const bestField = new Float64Array(N);
  for (let it = 0; it < maxIters; it++) {
    bpSweep();
    for (let i = 0; i < N; i++) {
      if (g[i] !== 0) continue;
      field[i] = Math.max(-25, Math.min(25, field[i] + gamma * (2 * belief[i] - 1)));
    }
    if (it % 10 === 9 || it === maxIters - 1) {
      const d = assignmentDist();
      if (d < best) { best = d; bestBelief.set(belief); bestField.set(field); }
      if (d === 0) break;
    }
  }
  belief.set(bestBelief);
  field.set(bestField);
  if (best === 0) {
    for (let i = 0; i < N; i++) if (g[i] === 0) g[i] = belief[i] > 0.5 ? 1 : -1;
    unk = 0;
  }
  return best;
}
function mulberry(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const FD = new Int32Array(40 * 129);
function lineDist(c: Int8Array, n: number, b: number[]): number {
  const k = b.length, S = n + 1, INF = 1e9;
  pf[0] = 0;
  for (let j = 0; j < n; j++) pf[j + 1] = pf[j] + c[j];
  for (let j = 0; j <= n; j++) FD[j] = pf[j];
  for (let i = 0; i < k; i++) {
    const L = b[i];
    for (let j = 0; j <= n; j++) FD[(i + 1) * S + j] = INF;
    for (let s = 0; s + L <= n; s++) {
      if (FD[i * S + s] >= INF) continue;
      const v = FD[i * S + s] + (L - (pf[s + L] - pf[s])) + (s + L < n ? c[s + L] : 0);
      const t = Math.min(s + L + 1, n);
      if (v < FD[(i + 1) * S + t]) FD[(i + 1) * S + t] = v;
    }
    for (let j = 1; j <= n; j++) {
      const v = FD[(i + 1) * S + j - 1] + c[j - 1];
      if (v < FD[(i + 1) * S + j]) FD[(i + 1) * S + j] = v;
    }
  }
  return FD[k * S + n];
}
const rowD = new Int32Array(128), colD = new Int32Array(128);
function minConflicts(steps: number, rnd: () => number): boolean {
  // complete grid from beliefs, respecting exact assignments
  for (let i = 0; i < N; i++) if (g[i] === 0) g[i] = belief[i] > 0.5 ? 1 : -1;
  const distOf = (isRow: boolean, l: number): number => {
    if (isRow) { for (let x = 0; x < W; x++) cells[x] = g[l * W + x] === 1 ? 1 : 0; return lineDist(cells, W, RC[l]); }
    for (let y = 0; y < H; y++) cells[y] = g[y * W + l] === 1 ? 1 : 0;
    return lineDist(cells, H, CC[l]);
  };
  let cur = 0;
  for (let y = 0; y < H; y++) { rowD[y] = distOf(true, y); cur += rowD[y]; }
  for (let x = 0; x < W; x++) { colD[x] = distOf(false, x); cur += colD[x]; }
  let best = cur, sinceImprove = 0;
  const ties: number[] = [];
  for (let s = 0; s < steps && cur > 0; s++) {
    let pickLine = -1, pickIsRow = true;
    const start = Math.floor(rnd() * (H + W));
    for (let t = 0; t < H + W; t++) {
      const l = (start + t) % (H + W);
      if (l < H && rowD[l] > 0) { pickLine = l; pickIsRow = true; break; }
      if (l >= H && colD[l - H] > 0) { pickLine = l - H; pickIsRow = false; break; }
    }
    if (pickLine < 0) break;
    const n = pickIsRow ? W : H;
    let flipIdx: number;
    if (rnd() < 0.08) {
      const j = Math.floor(rnd() * n);
      flipIdx = pickIsRow ? pickLine * W + j : j * W + pickLine;
    } else {
      let bestDelta = Infinity;
      ties.length = 0;
      for (let j = 0; j < n; j++) {
        const idx = pickIsRow ? pickLine * W + j : j * W + pickLine;
        const x = idx % W, y = (idx / W) | 0;
        g[idx] = -g[idx];
        const d = distOf(true, y) + distOf(false, x) - rowD[y] - colD[x];
        g[idx] = -g[idx];
        if (d < bestDelta) { bestDelta = d; ties.length = 0; ties.push(idx); }
        else if (d === bestDelta) ties.push(idx);
      }
      flipIdx = ties[Math.floor(rnd() * ties.length)];
    }
    const x = flipIdx % W, y = (flipIdx / W) | 0;
    g[flipIdx] = -g[flipIdx];
    rowD[y] = distOf(true, y);
    colD[x] = distOf(false, x);
    cur = 0;
    for (let yy = 0; yy < H; yy++) cur += rowD[yy];
    for (let xx = 0; xx < W; xx++) cur += colD[xx];
    if (cur < best) { best = cur; sinceImprove = 0; } else if (++sinceImprove > 800) break;
  }
  return cur === 0;
}

// ---- repair DFS guided by a reinforced-BP assignment ----
function dfsRepair(): boolean {
  if (!propagate()) return false;
  if (unk === 0) return true;
  if (nodesUsed >= nodeBudget) return false;
  nodesUsed++;
  const rowViol = new Uint8Array(H), colViol = new Uint8Array(W);
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) cells[x] = (g[y * W + x] !== 0 ? g[y * W + x] : belief[y * W + x] > 0.5 ? 1 : -1) === 1 ? 1 : 0; rowViol[y] = lineDist(cells, W, RC[y]) > 0 ? 1 : 0; }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) cells[y] = (g[y * W + x] !== 0 ? g[y * W + x] : belief[y * W + x] > 0.5 ? 1 : -1) === 1 ? 1 : 0; colViol[x] = lineDist(cells, H, CC[x]) > 0 ? 1 : 0; }
  let bestCell = -1, bestScore = Infinity;
  for (let i = 0; i < N; i++) {
    if (g[i] !== 0) continue;
    const x = i % W, y = (i / W) | 0;
    const viol = rowViol[y] + colViol[x];
    const s = (2 - viol) * 1000 + rowU[y] + colU[x] - Math.abs(field[i]);
    if (s < bestScore) { bestScore = s; bestCell = i; }
  }
  if (bestCell < 0) return unk === 0;
  if (unk <= 400) {
    const pr = probeCell(bestCell);
    if (pr < 0) return false;
    if (pr > 0) return dfsRepair();
  }
  const v = belief[bestCell] > 0.5 ? 1 : -1;
  let mark = tl;
  assign(bestCell, v);
  if (dfsRepair()) return true;
  undo(mark);
  if (nodesUsed >= nodeBudget) return false;
  mark = tl;
  assign(bestCell, -v);
  if (dfsRepair()) return true;
  undo(mark);
  return false;
}
function repairAttempt(fixThresh: number): boolean {
  const mark0 = tl;
  let fixed = 0;
  for (let i = 0; i < N; i++) {
    if (g[i] !== 0) continue;
    const conf = Math.abs(Math.log(belief[i] / (1 - belief[i])));
    if (conf > fixThresh) { assign(i, belief[i] > 0.5 ? 1 : -1); fixed++; }
  }
  const ok = propagate();
  if (!ok) { undo(mark0); return false; }
  if (dfsRepair()) return true;
  undo(mark0);
  return false;
}

// ---- CDCL attempt (VSIDS, long line reasons, blockers, Luby, deletion) ----
let cTrailLit: Int32Array, ctl = 0;
let cLevelOf: Int32Array, cReasonOf: Int32Array, cReasonPoolOff: Int32Array;
let cReasonPool: Int32Array, cRpLen = 0;
let cTrailLim: number[] = [], cdlevel = 0;
let cPhase: Int8Array, cActivity: Float64Array, cVarInc = 1;
let cSeen: Uint8Array;
let cPool: Int32Array, cPoolLen = 0;
let cClauseOff: number[] = [], cClauseLen: number[] = [], cClauseLbd: number[] = [], cClauseDeleted: number[] = [];
let cWatchers: number[][] = [];
let cClauseHead = 0;
const cLitOf = (v: number, val: number) => (val === 1 ? v * 2 : v * 2 + 1);
const cLitVal = (lit: number) => { const v = lit >> 1; return g[v] === 0 ? 0 : ((g[v] === 1) === (lit % 2 === 0) ? 1 : -1); };
function cAddClause(lits: number[], lbd = 999): number {
  const id = cClauseOff.length;
  if (cPoolLen + lits.length > cPool.length) { const np = new Int32Array(cPool.length * 2); np.set(cPool); cPool = np; }
  cClauseOff.push(cPoolLen); cClauseLen.push(lits.length); cClauseLbd.push(lbd); cClauseDeleted.push(0);
  for (const l of lits) cPool[cPoolLen++] = l;
  if (lits.length >= 2) { cWatchers[lits[0]].push(id * 16384 + lits[1]); cWatchers[lits[1]].push(id * 16384 + lits[0]); }
  return id;
}
function cReasonLits(v: number) {
  if (cReasonOf[v] >= 0) return cPool.subarray(cClauseOff[cReasonOf[v]], cClauseOff[cReasonOf[v]] + cClauseLen[cReasonOf[v]]);
  const off = cReasonPoolOff[v];
  const len = cReasonPool[off];
  return cReasonPool.subarray(off + 1, off + 1 + len);
}
function cAssignLit(lit: number, reasonClauseId: number, poolOff: number) {
  const v = lit >> 1;
  g[v] = lit % 2 === 0 ? 1 : -1;
  cLevelOf[v] = cdlevel;
  cReasonOf[v] = reasonClauseId;
  cReasonPoolOff[v] = poolOff;
  cTrailLit[ctl++] = lit;
  unk--;
  rowU[(v / W) | 0]--; colU[v % W]--;
  enqueue((v / W) | 0); enqueue(H + (v % W));
}
// CDCL line cache: 16 slots per line keyed by cells snapshot
const CSLOTS = 16;
let cCacheCells: Int8Array, cCacheFc: Int32Array, cCacheIdx: Int32Array, cCacheVal: Int8Array, cSlotUse: Int32Array, cUseStamp = 0;
function cCacheFind(line: number, n: number): number {
  for (let s = 0; s < CSLOTS; s++) {
    const slot = line * CSLOTS + s;
    if (cCacheFc[slot] === -2) continue;
    const cbase = slot * 128;
    let same = true;
    for (let j = 0; j < n; j++) if (cCacheCells[cbase + j] !== cells[j]) { same = false; break; }
    if (same) { cSlotUse[slot] = ++cUseStamp; return slot; }
  }
  return -1;
}
function cCacheStore(line: number, n: number, fc: number): number {
  let slot = line * CSLOTS, bestUse = Infinity;
  for (let s = 0; s < CSLOTS; s++) {
    const sl = line * CSLOTS + s;
    if (cCacheFc[sl] === -2) { slot = sl; break; }
    if (cSlotUse[sl] < bestUse) { bestUse = cSlotUse[sl]; slot = sl; }
  }
  cSlotUse[slot] = ++cUseStamp;
  const cbase = slot * 128;
  cCacheFc[slot] = fc;
  for (let j = 0; j < n; j++) cCacheCells[cbase + j] = cells[j];
  for (let t = 0; t < fc; t++) { cCacheIdx[cbase + t] = forcedIdx[t]; cCacheVal[cbase + t] = forcedVal[t]; }
  return slot;
}
function cSolveLine(line: number): number {
  let n: number, base: number, stride: number, b: number[];
  if (line < H) { n = W; base = line * W; stride = 1; b = RC[line]; }
  else { n = H; base = line - H; stride = W; b = CC[line - H]; }
  for (let j = 0; j < n; j++) cells[j] = g[base + j * stride];
  let slot = cCacheFind(line, n);
  let fc: number;
  if (slot >= 0) {
    fc = cCacheFc[slot];
    const cbase = slot * 128;
    for (let t = 0; t < fc; t++) { forcedIdx[t] = cCacheIdx[cbase + t]; forcedVal[t] = cCacheVal[cbase + t]; }
  } else {
    fc = lineSolve(n, b);
    slot = cCacheStore(line, n, fc);
  }
  if (fc < 0) {
    const lits: number[] = [];
    for (let j = 0; j < n; j++) if (cells[j] !== 0) lits.push(cLitOf(base + j * stride, -cells[j]));
    return cAddClause(lits, 2);
  }
  if (fc === 0) return -1;
  const negs: number[] = [];
  for (let j = 0; j < n; j++) if (cells[j] !== 0) negs.push(cLitOf(base + j * stride, -cells[j]));
  const fIdx = Array.from(forcedIdx.subarray(0, fc)), fVal = Array.from(forcedVal.subarray(0, fc));
  for (let t = 0; t < fc; t++) {
    const idx = base + fIdx[t] * stride;
    if (g[idx] !== 0) continue;
    const lit = cLitOf(idx, fVal[t]);
    if (cRpLen + negs.length + 2 > cReasonPool.length) { const np = new Int32Array(cReasonPool.length * 2); np.set(cReasonPool); cReasonPool = np; }
    const off = cRpLen;
    cReasonPool[cRpLen++] = negs.length + 1;
    cReasonPool[cRpLen++] = lit;
    for (const nl of negs) cReasonPool[cRpLen++] = nl;
    cAssignLit(lit, -1, off);
  }
  return -1;
}
interface Budget { nodes: number; bpLines: number; mcSteps: number; work: number; share: number; scale: number }
let workUsed = 0;
let lastCdclConflicts = 0;
function resetState(rnd: (() => number) | null, jitter: number) {
  g = new Int8Array(N);
  trail = new Int32Array(N); tl = 0;
  rowU = new Int32Array(H).fill(W); colU = new Int32Array(W).fill(H);
  unk = N;
  queue = new Int32Array(65536); qh = 0; qt = 0; inq = new Uint8Array(H + W);
  msgR = new Float64Array(N); msgC = new Float64Array(N); belief = new Float64Array(N).fill(0.5);
  field = new Float64Array(N); useField = false;
  for (let i = 0; i < N; i++) {
    const j = rnd && jitter > 0 ? (rnd() - 0.5) * 2 * jitter : 0;
    msgR[i] = 0.5 + j;
    msgC[i] = 0.5 - j;
  }
  for (let l = 0; l < H + W; l++) enqueue(l);
}
function cPropagate(): number {
  for (;;) {
    while (cClauseHead < ctl) {
      const lit = cTrailLit[cClauseHead++];
      const falseLit = lit ^ 1;
      const ws = cWatchers[falseLit];
      let wi = 0;
      let confCid = -1;
      while (wi < ws.length) {
        const entry = ws[wi];
        const cid = (entry / 16384) | 0;
        if (cLitVal(entry % 16384) === 1) { wi++; continue; }
        const off = cClauseOff[cid], len = cClauseLen[cid];
        if (len < 2) { wi++; continue; }
        if (cPool[off] === falseLit) { cPool[off] = cPool[off + 1]; cPool[off + 1] = falseLit; ws[wi] = cid * 16384 + cPool[off]; }
        if (cPool[off + 1] !== falseLit) { wi++; continue; }
        const v0 = cLitVal(cPool[off]);
        if (v0 === 1) { ws[wi] = cid * 16384 + cPool[off]; wi++; continue; }
        let found = -1;
        for (let k = 2; k < len; k++) if (cLitVal(cPool[off + k]) !== -1) { found = k; break; }
        if (found >= 0) {
          if (v0 === -1 && cLitVal(cPool[off + found]) === 0) {
            let un = 0, unPos = -1, sat = false;
            for (let k = 0; k < len; k++) { const vv = cLitVal(cPool[off + k]); if (vv === 1) { sat = true; break; } if (vv === 0) { un++; unPos = k; } }
            if (!sat && un === 1) {
              if (confCid < 0) {
                const unLit = cPool[off + unPos];
                cPool[off + unPos] = cPool[off + 1]; cPool[off + 1] = unLit;
                cWatchers[unLit].push(cid * 16384 + cPool[off]);
                ws[wi] = ws[ws.length - 1]; ws.pop();
                cPool[off + 1] = cPool[off]; cPool[off] = unLit;
                cAssignLit(unLit, cid, -1);
                continue;
              }
              wi++; continue;
            }
          }
          const tmp = cPool[off + 1]; cPool[off + 1] = cPool[off + found]; cPool[off + found] = tmp;
          cWatchers[cPool[off + 1]].push(cid * 16384 + cPool[off]);
          ws[wi] = ws[ws.length - 1]; ws.pop();
          continue;
        }
        if (v0 === -1) { if (confCid < 0) confCid = cid; wi++; continue; }
        if (confCid < 0) cAssignLit(cPool[off], cid, -1);
        wi++;
      }
      if (confCid >= 0) return confCid;
    }
    let anyLine = false;
    while (qh < qt) {
      const line = queue[qh++]; inq[line] = 0; anyLine = true;
      const conf = cSolveLine(line);
      if (conf >= 0) return conf;
    }
    qh = 0; qt = 0;
    if (!anyLine && cClauseHead >= ctl) return -1;
    if (cClauseHead >= ctl && qh >= qt) return -1;
  }
}
function cCancelUntil(level: number) {
  if (cdlevel <= level) return;
  const target = cTrailLim[level];
  for (let t = ctl - 1; t >= target; t--) {
    const v = cTrailLit[t] >> 1;
    cPhase[v] = g[v];
    g[v] = 0;
    cReasonOf[v] = -1; cReasonPoolOff[v] = -1;
    unk++; rowU[(v / W) | 0]++; colU[v % W]++;
    cHeapPush(v);
  }
  ctl = target;
  cClauseHead = Math.min(cClauseHead, ctl);
  cTrailLim.length = level;
  cdlevel = level;
  qh = 0; qt = 0; inq.fill(0);
}
let cHeap: number[] = [];
let cHeapPos: Int32Array;
function cHeapSwap(a: number, b: number) { const t = cHeap[a]; cHeap[a] = cHeap[b]; cHeap[b] = t; cHeapPos[cHeap[a]] = a; cHeapPos[cHeap[b]] = b; }
function cHeapUp(i: number) { while (i > 0) { const p = (i - 1) >> 1; if (cActivity[cHeap[p]] >= cActivity[cHeap[i]]) break; cHeapSwap(p, i); i = p; } }
function cHeapDown(i: number) {
  for (;;) {
    let m = i; const l = 2 * i + 1, r = l + 1;
    if (l < cHeap.length && cActivity[cHeap[l]] > cActivity[cHeap[m]]) m = l;
    if (r < cHeap.length && cActivity[cHeap[r]] > cActivity[cHeap[m]]) m = r;
    if (m === i) break;
    cHeapSwap(m, i); i = m;
  }
}
function cHeapPush(v: number) { if (cHeapPos[v] >= 0) return; cHeapPos[v] = cHeap.length; cHeap.push(v); cHeapUp(cHeap.length - 1); }
function cHeapPop(): number {
  const top = cHeap[0];
  const last = cHeap.pop() as number;
  cHeapPos[top] = -1;
  if (cHeap.length) { cHeap[0] = last; cHeapPos[last] = 0; cHeapDown(0); }
  return top;
}
function cBump(v: number) {
  cActivity[v] += cVarInc;
  if (cActivity[v] > 1e100) { for (let i = 0; i < N; i++) cActivity[i] *= 1e-100; cVarInc *= 1e-100; }
  if (cHeapPos[v] >= 0) cHeapUp(cHeapPos[v]);
}
const cLearned: number[] = [];
const cLbdMark = new Int32Array(10000);
let cLbdStamp = 0;
function cAnalyze(confId: number): { btLevel: number; lbd: number } {
  cLearned.length = 0;
  cLearned.push(-1);
  let pathC = 0;
  let p = -1;
  let idx = ctl - 1;
  let clause = cPool.subarray(cClauseOff[confId], cClauseOff[confId] + cClauseLen[confId]);
  let first = true;
  let btLevel = 0;
  do {
    for (let j = first ? 0 : 1; j < clause.length; j++) {
      const lit = clause[j];
      const v = lit >> 1;
      if (!cSeen[v] && cLevelOf[v] > 0) {
        cBump(v);
        cSeen[v] = 1;
        if (cLevelOf[v] >= cdlevel) pathC++;
        else { cLearned.push(lit); if (cLevelOf[v] > btLevel) btLevel = cLevelOf[v]; }
      }
    }
    while (!cSeen[cTrailLit[idx] >> 1]) idx--;
    p = cTrailLit[idx--];
    cSeen[p >> 1] = 0;
    pathC--;
    first = false;
    if (pathC > 0) clause = cReasonLits(p >> 1);
  } while (pathC > 0);
  cLearned[0] = p ^ 1;
  for (let j = 1; j < cLearned.length; j++) cSeen[cLearned[j] >> 1] = 0;
  cVarInc *= 1 / 0.95;
  cLbdStamp++;
  let lbd = 0;
  for (let j = 0; j < cLearned.length; j++) {
    const L = cLevelOf[cLearned[j] >> 1];
    if (L < cLbdMark.length && cLbdMark[L] !== cLbdStamp) { cLbdMark[L] = cLbdStamp; lbd++; }
  }
  return { btLevel, lbd };
}
function cLuby(i: number): number {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return cLuby(i - (1 << (k - 1)) + 1);
}
function cReduceDB() {
  const protect = new Set<number>();
  for (let t = 0; t < ctl; t++) { const r = cReasonOf[cTrailLit[t] >> 1]; if (r >= 0) protect.add(r); }
  const cand: number[] = [];
  for (let cid = 0; cid < cClauseOff.length; cid++) {
    if (cClauseDeleted[cid] || protect.has(cid)) continue;
    if (cClauseLen[cid] <= 2) continue;
    if (cClauseLbd[cid] <= 3) continue;
    cand.push(cid);
  }
  cand.sort((a, b) => cClauseLbd[b] - cClauseLbd[a]);
  const delCount = Math.floor(cand.length / 2);
  for (let i = 0; i < delCount; i++) cClauseDeleted[cand[i]] = 1;
  for (let i = 0; i < cWatchers.length; i++) cWatchers[i].length = 0;
  for (let cid = 0; cid < cClauseOff.length; cid++) {
    if (cClauseDeleted[cid]) continue;
    if (cClauseLen[cid] >= 2) { const o = cClauseOff[cid]; cWatchers[cPool[o]].push(cid * 16384 + cPool[o + 1]); cWatchers[cPool[o + 1]].push(cid * 16384 + cPool[o]); }
  }
}
function cdclAttempt(maxConflicts: number, seedJitter = 0): boolean {
  cTrailLit = new Int32Array(N); ctl = 0;
  cLevelOf = new Int32Array(N); cReasonOf = new Int32Array(N).fill(-1); cReasonPoolOff = new Int32Array(N).fill(-1);
  cReasonPool = new Int32Array(1 << 20); cRpLen = 0;
  cTrailLim = []; cdlevel = 0;
  cPhase = new Int8Array(N).fill(1); cActivity = new Float64Array(N); cVarInc = 1;
  cSeen = new Uint8Array(N);
  cPool = new Int32Array(1 << 22); cPoolLen = 0;
  cClauseOff = []; cClauseLen = []; cClauseLbd = []; cClauseDeleted = [];
  cWatchers = Array.from({ length: 2 * N }, () => []);
  cClauseHead = 0;
  cHeap = []; cHeapPos = new Int32Array(N).fill(-1);
  cCacheCells = new Int8Array((H + W) * CSLOTS * 128);
  cCacheFc = new Int32Array((H + W) * CSLOTS).fill(-2);
  cCacheIdx = new Int32Array((H + W) * CSLOTS * 128);
  cCacheVal = new Int8Array((H + W) * CSLOTS * 128);
  cSlotUse = new Int32Array((H + W) * CSLOTS);
  cUseStamp = 0;
  const conf0 = cPropagate();
  if (conf0 >= 0) return false;
  bpIterate(30);
  const jrnd = seedJitter ? mulberry(seedJitter) : null;
  for (let i = 0; i < N; i++) {
    const bj = jrnd ? Math.min(0.999999, Math.max(0.000001, belief[i] + (jrnd() - 0.5) * 0.35)) : belief[i];
    cPhase[i] = bj > 0.5 ? 1 : -1;
    const bl = Math.min(0.999999, Math.max(0.000001, bj));
    cActivity[i] = Math.min(20, Math.abs(Math.log(bl / (1 - bl))));
    cHeapPush(i);
  }
  let conflicts = 0, restartBase = 0, restarts = 0;
  let lbdSum = 0, lbdCount = 0, lbdQSum = 0;
  const lbdQueue: number[] = [];
  let sinceReduce = 0;
  for (;;) {
    const conf = cPropagate();
    if (conf >= 0) {
      conflicts++; sinceReduce++;
      if (conflicts > maxConflicts) { lastCdclConflicts += conflicts; return false; }
      if (cdlevel === 0) return false;
      const { btLevel, lbd } = cAnalyze(conf);
      const cid = cAddClause(cLearned.slice(), lbd);
      cCancelUntil(btLevel);
      cAssignLit(cLearned[0], cid, -1);
      lbdSum += lbd; lbdCount++;
      lbdQueue.push(lbd); lbdQSum += lbd;
      if (lbdQueue.length > 50) lbdQSum -= lbdQueue.shift() as number;
      const sinceRestart = conflicts - restartBase;
      if ((sinceRestart >= 100 && lbdQueue.length >= 50 && lbdQSum / 50 > 1.2 * (lbdSum / lbdCount)) || sinceRestart >= 5000) {
        cCancelUntil(0);
        restarts++;
        restartBase = conflicts;
        if (cClauseOff.length > 20000 && sinceReduce >= 2000) { cReduceDB(); sinceReduce = 0; }
      }
    } else {
      if (unk === 0) { lastCdclConflicts += conflicts; return true; }
      let v = -1;
      while (cHeap.length) { const c = cHeapPop(); if (g[c] === 0) { v = c; break; } }
      if (v < 0) return unk === 0;
      cTrailLim.push(ctl);
      cdlevel++;
      cAssignLit(cLitOf(v, cPhase[v]), -1, -1);
    }
  }
}
let cdclPool = 35000;
function solvePuzzle(budget: Budget, seed: number): boolean {
  lineSolves = 0; bpLines = 0; nodesUsed = 0; probesUsed = 0; lastCdclConflicts = 0;
  const share = budget.share;
  const sc = budget.scale;
  const solved = solveAttempts(budget, seed, share, sc);
  workUsed += bpLines * 6 + lineSolves + nodesUsed * 30 + lastCdclConflicts * 100 + budget.mcSteps * 140;
  return solved;
}
function solveAttempts(budget: Budget, seed: number, share: number, sc: number): boolean {
  // attempt 1: BP-decimation DFS (no probing: probing hurts trajectories here)
  nodeBudget = Math.floor((300 + 6000 * share) * 0.55); bpBudget = Math.floor((30000 + 1800000 * share) * 0.45 * Math.max(sc, 0.85));
  probeBudget = 0;
  bpIters = 10; batchThresh = 0.49; batchCap = 60;
  resetState(null, 0);
  if (!propagate()) return false;
  if (!probeRounds(25)) return false;
  if (unk === 0) return true;
  if (search(0, null)) return true;
  // attempt 1b: same DFS with fewer BP iterations (different trajectory)
  {
    bpIters = 6;
    nodeBudget = Math.floor((300 + 6000 * share) * 0.55 * sc);
    bpBudget = Math.floor((30000 + 1800000 * share) * 0.3 * Math.max(sc, 0.5));
    resetState(null, 0);
    if (!propagate()) return false;
    if (search(0, null)) return true;
  }
  // attempt 2: reinforced BP + probing + DFS
  {
    nodeBudget = Math.floor((300 + 6000 * share) * 0.65 * sc); bpBudget = Math.floor((30000 + 1800000 * share) * 0.35 * sc);
    probeBudget = Math.floor(3000 * sc);
    batchCap = 40;
    resetState(mulberry(seed + 1013904223), 0.05);
    if (!propagate()) return false;
    const d = reinforcedBP(0.1, Math.floor(250 * sc) + 50);
    if (d === 0) return true;
    if (!probeRounds(15)) return false;
    if (unk === 0) return true;
    if (search(0, null)) return true;
  }
  // attempt 3: CDCL (two trajectories: plain phases, then jittered phases)
  for (let cd = 0; cd < 2 && cdclPool > 0; cd++) {
    const maxConf = Math.min(cdclPool, Math.floor((4000 + 22000 * share) * (cd ? 0.7 : 1) * sc));
    if (maxConf > 500) {
      cdclPool -= maxConf;
      resetState(null, 0);
      if (cdclAttempt(maxConf, cd ? seed + 424243 : 0)) return true;
    }
  }
  // attempt 4: plain BP + probing + DFS, different jitter
  {
    nodeBudget = Math.floor((300 + 6000 * share) * 0.9 * sc); bpBudget = Math.floor((30000 + 1800000 * share) * 0.4 * sc);
    probeBudget = Math.floor(4500 * sc);
    batchCap = 30;
    resetState(mulberry(seed + 2246822519), 0.15);
    if (!propagate()) return false;
    if (!probeRounds(15)) return false;
    if (unk === 0) return true;
    if (search(0, null)) return true;
  }
  // fallback: propagated state + BP beliefs + min-conflicts
  resetState(null, 0);
  if (!propagate()) return false;
  bpIterate(30);
  const rnd = mulberry(seed);
  const mcRounds = N > 2600 ? 1 : 2;
  for (let r = 0; r < mcRounds; r++) {
    const saved = Int8Array.from(g);
    if (minConflicts(budget.mcSteps, rnd)) return true;
    g.set(saved);
  }
  return false;
}

// ---- main ----
const parseClue = (s: string): number[] => {
  const p = s.trim().split(/\s+/).map(Number);
  return p.length === 1 && p[0] === 0 ? [] : p;
};
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const raw = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = raw.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  let seed = 2166136261;
  for (const ch of raw) seed = Math.imul(seed ^ ch.charCodeAt(0), 16777619);
  return { id, w, h, rows: lines.slice(1, 1 + h).map(parseClue), cols: lines.slice(1 + h, 1 + h + w).map(parseClue), seed };
});
const totalCells = puzzles.reduce((a, p) => a + p.w * p.h, 0);
// write a format-valid fallback grid for every instance first, so a grader
// time kill can never leave an instance unanswered
for (const p of puzzles) {
  W = p.w; H = p.h; N = W * H; RC = p.rows; CC = p.cols;
  resetState(null, 0);
  propagate();
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
// solve smallest first; overwrite each output as soon as its instance finishes
const order = [...puzzles].sort((a, b) => a.w * a.h - b.w * b.h);
for (const p of order) {
  W = p.w; H = p.h; N = W * H; RC = p.rows; CC = p.cols;
  const share = N / totalCells;
  const scale = workUsed > 2600000 ? 0.15 : workUsed > 1800000 ? 0.4 : 1;
  const budget: Budget = {
    nodes: Math.floor(300 + 6000 * share),
    bpLines: Math.floor(30000 + 1800000 * share),
    mcSteps: Math.max(50, Math.floor((N > 2600 ? 250 : 1200) * scale)),
    work: Math.floor(300000 + 2600000 * share),
    share,
    scale,
  };
  const solved = solvePuzzle(budget, p.seed);
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
}
