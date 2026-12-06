// Near-optimal Rubik's Cube solver.
// Two-phase search (phase 1 into <U,D,R2,L2,F2,B2>, phase 2 inside it) run exhaustively level by level over the
// cube and its inverse in three axis orientations, with three additions that make it short:
//  - an exact phase-1 distance table (flip-slice classes under 16 symmetries x twist, to depth 8) built at startup;
//  - "tails": up to four arbitrary moves at the solved end, so the subgroup run can sit just before them;
//  - a shared node budget (a pool split over the cubes, spent first on the cubes that can still improve).
// Every cutoff is a node count (never the clock), so two executions write identical files.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const CF = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EF = [
  [5, 10], [7, 19], [3, 37], [1, 46],
  [32, 16], [28, 25], [30, 43], [34, 52],
  [23, 12], [21, 41], [50, 39], [48, 14],
];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const Z12 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const Z8 = [0, 0, 0, 0, 0, 0, 0, 0];
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: Z8, ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: Z12 },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: Z12 },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: Z8, ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: Z12 },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: Z12 },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const ident = () => ({ cp: [0, 1, 2, 3, 4, 5, 6, 7], co: Z8.slice(), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: Z12.slice() });
const mul = (s, M) => {
  const r = ident();
  for (let i = 0; i < 8; i++) { const j = M.cp[i]; r.cp[i] = s.cp[j]; r.co[i] = (s.co[j] + M.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { const j = M.ep[i]; r.ep[i] = s.ep[j]; r.eo[i] = (s.eo[j] + M.eo[i]) & 1; }
  return r;
};
// MV[m]: effect of face move m = face*3 + (0 cw, 1 half, 2 ccw) as a cubie permutation.
const MV = [];
for (let f = 0; f < 6; f++) {
  let c = ident();
  for (let p = 0; p < 3; p++) { c = mul(c, BASIC[f]); MV.push(c); }
}
const isSolved = (c) => {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
};
const replay = (c, moves) => { for (const m of moves) c = mul(c, MV[m]); return c; };

function fromFacelets(s) {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = ident();
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let o = 0;
    while (o < 3 && s[CF[i][o]] !== 'U' && s[CF[i][o]] !== 'D') o++;
    if (o === 3) return null;
    const j = CC.findIndex((cc) => cc[0] === s[CF[i][o]] && cc[1] === s[CF[i][(o + 1) % 3]] && cc[2] === s[CF[i][(o + 2) % 3]]);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); c.cp[i] = j; c.co[i] = o;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let j = EC.findIndex((ec) => ec[0] === a && ec[1] === b), o = 0;
    if (j < 0) { j = EC.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}
function faceletsOf(c) {
  const s = new Array(54);
  for (let i = 0; i < 6; i++) s[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) s[CF[i][(n + c.co[i]) % 3]] = CC[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) s[EF[i][(n + c.eo[i]) % 2]] = EC[c.ep[i]][n];
  return s;
}
const inverseCube = (c) => {
  const r = ident();
  for (let i = 0; i < 8; i++) { r.cp[c.cp[i]] = i; r.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[c.ep[i]] = i; r.eo[c.ep[i]] = c.eo[i]; }
  return r;
};

// ---- whole-cube rotations (identity and the two turns about the URF-DBL diagonal) ----
const geom = [];
for (let i = 0; i < 54; i++) {
  const f = (i / 9) | 0, r = ((i % 9) / 3) | 0, cc = i % 3;
  let p, n;
  if (f === 0) { p = [cc - 1, 1, r - 1]; n = [0, 1, 0]; }
  else if (f === 3) { p = [cc - 1, -1, 1 - r]; n = [0, -1, 0]; }
  else if (f === 2) { p = [cc - 1, 1 - r, 1]; n = [0, 0, 1]; }
  else if (f === 5) { p = [1 - cc, 1 - r, -1]; n = [0, 0, -1]; }
  else if (f === 1) { p = [1, 1 - r, 1 - cc]; n = [1, 0, 0]; }
  else { p = [-1, 1 - r, cc - 1]; n = [-1, 0, 0]; }
  geom.push({ p, n });
}
const gkey = new Map();
for (let i = 0; i < 54; i++) gkey.set(geom[i].p.join() + '|' + geom[i].n.join(), i);
const app = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];
const VIEWS = [[1, 0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1, 1, 0, 0]].map((M) => {
  const T = [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];
  const faceMap = [], invFace = [], back = [];
  for (let f = 0; f < 6; f++) {
    const n = app(M, geom[9 * f + 4].n);
    for (let g = 0; g < 6; g++) if (geom[9 * g + 4].n.join() === n.join()) faceMap[f] = g;
  }
  for (let f = 0; f < 6; f++) invFace[faceMap[f]] = f;
  for (let q = 0; q < 54; q++) back[q] = gkey.get(app(T, geom[q].p).join() + '|' + app(T, geom[q].n).join());
  return { faceMap, invFace, back };
});
function rotatedCube(c, view) {
  const s = faceletsOf(c);
  const mapped = new Array(54);
  for (let q = 0; q < 54; q++) mapped[q] = FACES[view.faceMap[FACES.indexOf(s[view.back[q]])]];
  return fromFacelets(mapped.join(''));
}

// ---- coordinates ----
const Cb = [];
for (let n = 0; n <= 12; n++) { Cb[n] = []; for (let k = 0; k <= 12; k++) Cb[n][k] = k > n ? 0 : k === 0 || k === n ? 1 : Cb[n - 1][k - 1] + Cb[n - 1][k]; }
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const permRank = (a, n) => {
  let r = 0;
  for (let i = 0; i < n; i++) { let k = 0; for (let j = i + 1; j < n; j++) if (a[j] < a[i]) k++; r = r * (n - i) + k; }
  return r;
};
const permUnrank = (r, n) => {
  const av = [], out = [];
  for (let i = 0; i < n; i++) av.push(i);
  for (let i = 0; i < n; i++) { const f = FACT[n - 1 - i]; out.push(av.splice((r / f) | 0, 1)[0]); r %= f; }
  return out;
};
const encTwist = (co) => { let v = 0; for (let i = 0; i < 7; i++) v = v * 3 + co[i]; return v; };
const decTwist = (v) => { const co = new Array(8); let s = 0; for (let k = 6; k >= 0; k--) { co[k] = v % 3; s += co[k]; v = (v / 3) | 0; } co[7] = (3 - s % 3) % 3; return co; };
const encFlip = (eo) => { let v = 0; for (let i = 0; i < 11; i++) v = v * 2 + eo[i]; return v; };
const decFlip = (v) => { const eo = new Array(12); let s = 0; for (let k = 10; k >= 0; k--) { eo[k] = v & 1; s += eo[k]; v >>= 1; } eo[11] = s & 1; return eo; };
const encSlice = (ep) => {
  let r = 0, i = 0;
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) r += Cb[p][++i];
  return 494 - r;
};
const decSlice = (v) => {
  let r = 494 - v;
  const pos = [];
  for (let i = 4, x = 11; i >= 1; i--) { while (Cb[x][i] > r) x--; pos.unshift(x); r -= Cb[x][i]; x--; }
  const ep = new Array(12);
  let a = 0, b = 8;
  for (let p = 0; p < 12; p++) ep[p] = pos.includes(p) ? b++ : a++;
  return ep;
};

let DTS, NTS, DFS, NFS, C18, PCPM, NOT_H = 0, EXR = 8, STAB, STABA, CLX, DX, CLC, CLS, STW, CMV, T0, F0, S0, TW, FL, SL, PTS, PFS, C2, E2, S2, PC, PE;
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN2 = new Uint8Array(18);
for (const m of MOVES2) IN2[m] = 1;
const NEXT1 = [], NEXT2 = [], ALLOW = new Int32Array(7);
for (let last = 0; last < 7; last++) {
  const a = [], b = [];
  for (let f = 0; f < 6; f++) {
    if (last !== 6 && (f === last || f === last - 3)) continue;
    for (let p = 0; p < 3; p++) { a.push(f * 3 + p); ALLOW[last] |= 1 << (f * 3 + p); if (IN2[f * 3 + p]) b.push(f * 3 + p); }
  }
  NEXT1.push(Int8Array.from(a)); NEXT2.push(Int8Array.from(b));
}
function table(size, nm, moves, step) {
  const t = new Uint16Array(size * nm);
  for (let i = 0; i < size; i++) for (let k = 0; k < nm; k++) t[i * nm + k] = step(i, MV[moves ? moves[k] : k]);
  return t;
}
function bfs(na, nb, A, B, moveCount, rootA, rootB) {
  const d = new Uint8Array(na * nb).fill(255), q = new Int32Array(na * nb);
  let head = 0, tail = 0;
  q[tail++] = rootA * nb + rootB; d[rootA * nb + rootB] = 0;
  while (head < tail) {
    const v = q[head++], a = (v / nb) | 0, b = v - a * nb, nd = d[v] + 1;
    for (let k = 0; k < moveCount; k++) {
      const w = A[a * moveCount + k] * nb + B[b * moveCount + k];
      if (d[w] === 255) { d[w] = nd; q[tail++] = w; }
    }
  }
  return d;
}
function masks(d, na, nb, A, B) {
  const down = new Int32Array(na * nb), nonup = new Int32Array(na * nb);
  for (let a = 0; a < na; a++) for (let b = 0; b < nb; b++) {
    const v = a * nb + b, dv = d[v];
    let dm = 0, nm = 0;
    for (let m = 0; m < 18; m++) {
      const dc = d[A[a * 18 + m] * nb + B[b * 18 + m]];
      if (dc < dv) dm |= 1 << m;
      if (dc <= dv) nm |= 1 << m;
    }
    down[v] = dm; nonup[v] = nm;
  }
  return [down, nonup];
}
// ---- 16 symmetries (rotations about the U-D axis, half turn about F, mirror R<->L) ----
const FACE_Y = [0, 2, 4, 3, 5, 1], FACE_Z = [3, 4, 2, 0, 1, 5], FACE_M = [0, 4, 2, 3, 1, 5];
function symMoves() {
  const out = [];
  for (let s = 0; s < 16; s++) {
    const a = s & 3, b = (s >> 2) & 1, c = s >> 3;
    const mv = new Int8Array(18);
    for (let m = 0; m < 18; m++) {
      let f = (m / 3) | 0, p = m % 3;
      for (let i = 0; i < a; i++) f = FACE_Y[f];
      if (b) f = FACE_Z[f];
      if (c) { f = FACE_M[f]; p = 2 - p; }
      mv[m] = f * 3 + p;
    }
    out.push(mv);
  }
  return out;
}
// conjugation of a move-table coordinate by every symmetry, propagated along the moves
function symCoord(T, n, SM) {
  const out = new Int16Array(16 * n);
  for (let s = 0; s < 16; s++) {
    const map = out.subarray(s * n, (s + 1) * n).fill(-1), q = [0];
    map[0] = 0;
    for (let h = 0; h < q.length; h++) {
      const t = q[h];
      for (let m = 0; m < 18; m++) {
        const c = T[t * 18 + m], img = T[map[t] * 18 + SM[s][m]];
        if (map[c] < 0) { map[c] = img; q.push(c); } else if (map[c] !== img) throw new Error('symmetry mismatch n=' + n + ' s=' + s);
      }
    }
  }
  return out;
}
const canonT = (c, t) => {
  const mk = STABA[c];
  if (mk === 1) return t;
  let b = t;
  for (let s = 1; s < 16; s++) if ((mk >> s) & 1) { const u = STW[s * 2187 + t]; if (u < b) b = u; }
  return b;
};
function buildExact(R) {
  const SM = symMoves();
  const sTW = symCoord(TW, 2187, SM);
  STW = sTW;
  const NF = 2048 * 495;
  // generators of the 16 symmetries as maps on the (flip, slice) pair: y (s=1), z2 (s=4), mirror (s=8)
  const gen = (g) => {
    const map = new Int32Array(NF).fill(-1), q = new Int32Array(NF);
    let hd = 0, tl = 1;
    map[0] = 0;
    while (hd < tl) {
      const v = q[hd++], fl = (v / 495) | 0, sl = v - fl * 495, iv = map[v], ifl = (iv / 495) | 0, isl = iv - ifl * 495;
      for (let m = 0; m < 18; m++) {
        const c = FL[fl * 18 + m] * 495 + SL[sl * 18 + m], img = FL[ifl * 18 + SM[g][m]] * 495 + SL[isl * 18 + SM[g][m]];
        if (map[c] < 0) { map[c] = img; q[tl++] = c; } else if (map[c] !== img) throw new Error('pair symmetry mismatch ' + g);
      }
    }
    return map;
  };
  const GY = gen(1), GZ = gen(4), GM = gen(8);
  CLC = new Int32Array(NF).fill(-1); CLS = new Uint8Array(NF); CLX = new Int32Array(NF);
  const repFl = [], repSl = [];
  STAB = [];
  for (let v = 0; v < NF; v++) {
    let best = NF, bs = 0, x = v, stab = 0;
    for (let a = 0; a < 4; a++) {
      for (let b = 0; b < 2; b++) {
        const x2 = b ? GZ[x] : x;
        for (let c = 0; c < 2; c++) {
          const img = c ? GM[x2] : x2;
          if (img === v) stab |= 1 << (a + 4 * b + 8 * c);
          if (img < best) { best = img; bs = a + 4 * b + 8 * c; }
        }
      }
      x = GY[x];
    }
    if (CLC[best] < 0) { CLC[best] = repFl.length; repFl.push((best / 495) | 0); repSl.push(best % 495); STAB.push(stab); }
    CLC[v] = CLC[best]; CLS[v] = bs; CLX[v] = CLC[v] * 16 + bs;
  }
  const nc = repFl.length;
  STABA = Uint16Array.from(STAB);
  CMV = new Int32Array(nc * 18);
  for (let c = 0; c < nc; c++) for (let m = 0; m < 18; m++) {
    const v1 = FL[repFl[c] * 18 + m] * 495 + SL[repSl[c] * 18 + m];
    CMV[c * 18 + m] = CLC[v1] * 16 + CLS[v1];
  }
  DX = new Uint8Array(nc * 2187).fill(255);
  let cur = new Int32Array(1 << 23), nxt = new Int32Array(1 << 23), n = 1;
  DX[CLC[0] * 2187] = 0; cur[0] = CLC[0] * 2187;
  for (let d = 0; d < R; d++) {
    let k = 0;
    for (let i = 0; i < n; i++) {
      const idx = cur[i], c = (idx / 2187) | 0, t = idx - c * 2187;
      for (let m = 0; m < 18; m++) {
        const cm = CMV[c * 18 + m], c1 = cm >> 4, w = c1 * 2187 + canonT(c1, sTW[(cm & 15) * 2187 + TW[t * 18 + m]]);
        if (DX[w] === 255) { DX[w] = d + 1; nxt[k++] = w; }
      }
    }
    const tmp = cur; cur = nxt; nxt = tmp; n = k;
  }
  EXR = R;
}
const exactDist = (tw, fl, sl) => {
  const v = fl * 495 + sl;
  const x = CLX[v], c = x >> 4;
  let t = STW[(x & 15) * 2187 + tw];
  if (STABA[c] !== 1) t = canonT(c, t);
  return DX[c * 2187 + t];
};
function initTables() {
  TW = table(2187, 18, null, (i, M) => { const c = decTwist(i); return encTwist(c.map((_, k) => (c[M.cp[k]] + M.co[k]) % 3)); });
  FL = table(2048, 18, null, (i, M) => { const e = decFlip(i); return encFlip(e.map((_, k) => e[M.ep[k]] ^ M.eo[k])); });
  SL = table(495, 18, null, (i, M) => { const e = decSlice(i); return encSlice(e.map((_, k) => e[M.ep[k]])); });
  // permutation move tables for the corners (all 18 moves) and the eight U/D edges (phase-2 moves)
  const P8 = new Int8Array(40320 * 8), q8 = new Int8Array(8);
  for (let i = 0; i < 40320; i++) P8.set(permUnrank(i, 8), i * 8);
  const rank8 = () => {
    let r = 0;
    for (let i = 0; i < 8; i++) { let k = 0; for (let j = i + 1; j < 8; j++) if (q8[j] < q8[i]) k++; r = r * (8 - i) + k; }
    return r;
  };
  C18 = new Uint16Array(40320 * 18); C2 = new Uint16Array(40320 * 10); E2 = new Uint16Array(40320 * 10);
  for (let i = 0; i < 40320; i++) {
    for (let m = 0; m < 18; m++) {
      for (let k = 0; k < 8; k++) q8[k] = P8[i * 8 + MV[m].cp[k]];
      C18[i * 18 + m] = rank8();
    }
    for (let j = 0; j < 10; j++) {
      C2[i * 10 + j] = C18[i * 18 + MOVES2[j]];
      for (let k = 0; k < 8; k++) q8[k] = P8[i * 8 + MV[MOVES2[j]].ep[k]];
      E2[i * 10 + j] = rank8();
    }
  }
  S2 = table(24, 10, MOVES2, (i, M) => { const p = [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(i, 4).map((x) => x + 8)); return permRank(p.map((_, k) => p[M.ep[k]]).slice(8).map((x) => x - 8), 4); });
  const zmask = (tab, n) => { const r = new Int32Array(n); for (let i = 0; i < n; i++) for (let m = 0; m < 18; m++) if (tab[i * 18 + m] === 0) r[i] |= 1 << m; return r; };
  T0 = zmask(TW, 2187); F0 = zmask(FL, 2048); S0 = zmask(SL, 495);
  PTS = bfs(2187, 495, TW, SL, 18, 0, 0);
  PFS = bfs(2048, 495, FL, SL, 18, 0, 0);
  [DTS, NTS] = masks(PTS, 2187, 495, TW, SL);
  [DFS, NFS] = masks(PFS, 2048, 495, FL, SL);
  PC = bfs(40320, 24, C2, S2, 10, 0, 0);
  PE = bfs(40320, 24, E2, S2, 10, 0, 0);
  PCPM = new Uint8Array(40320);
  for (let i = 0; i < 40320; i++) { let b = 255; for (let q = 0; q < 24; q++) b = Math.min(b, PC[i * 24 + q]); PCPM[i] = b; }
  for (let m = 0; m < 18; m++) if (!IN2[m]) NOT_H |= 1 << m;
  buildExact(EXR);
  buildTails();
}

// ---- search ----
const path = new Int8Array(64);
const rootTmp = ident();
let limE = 0, tailK = 0, tailMv = new Int8Array(8), nodes = 0, cap = 0, stop = false, limT = 0, lim1 = 0, bestLen = 99, bestMoves = null, rootCube = null;

let limDepth = 0;
const J2 = new Int8Array(18).fill(-1);
MOVES2.forEach((m, j) => { J2[m] = j; });

function phase2(togo, cp, ep, sp, last) {
  if (++nodes > cap) { stop = true; return false; }
  if (togo === 0) return cp === 0 && ep === 0 && sp === 0;
  const nxt = NEXT2[last];
  for (let k = 0; k < nxt.length; k++) {
    const m = nxt[k], j = J2[m];
    const c2 = C2[cp * 10 + j], e2 = E2[ep * 10 + j], s2 = S2[sp * 10 + j];
    if (PC[c2 * 24 + s2] >= togo || PE[e2 * 24 + s2] >= togo) continue;
    path[lim1 + (limDepth - togo)] = m;
    if (phase2(togo - 1, c2, e2, s2, (m / 3) | 0)) return true;
    if (stop) return false;
  }
  return false;
}

function leaf(depth, last) {
  nodes += 4;
  if (depth > 0 && IN2[path[depth - 1]]) return;
  let c = rootCube;
  for (let i = 0; i < depth; i++) c = mul(c, MV[path[i]]);
  const cp = permRank(c.cp, 8), ep = permRank(c.ep.slice(0, 8), 8);
  const sp = permRank([c.ep[8] - 8, c.ep[9] - 8, c.ep[10] - 8, c.ep[11] - 8], 4);
  const h = Math.max(PC[cp * 24 + sp], PE[ep * 24 + sp]);
  const lf = depth === 0 ? 6 : (path[depth - 1] / 3) | 0;
  for (let d2 = h; depth + d2 <= limE; d2++) {
    limDepth = d2;
    if (phase2(d2, cp, ep, sp, lf)) {
      bestLen = depth + d2 + tailK;
      bestMoves = Array.from(path.subarray(0, depth + d2));
      for (let i = 0; i < tailK; i++) bestMoves.push(tailMv[i]);
      limT = bestLen - 1;
      limE = limT - tailK;
      return;
    }
    if (stop) return;
  }
}

function phase1(depth, tw, fl, sl, last, cp, dn) {
  if (++nodes > cap) { stop = true; return; }
  const togo = lim1 - depth;
  if (togo === 1) {
    let mask = T0[tw] & F0[fl] & S0[sl] & ALLOW[last] & NOT_H;
    const need = limE - depth - 1;
    while (mask !== 0) {
      const m = 31 - Math.clz32(mask);
      mask ^= 1 << m;
      if (PCPM[C18[cp * 18 + m]] > need) continue;
      path[depth] = m; leaf(depth + 1, (m / 3) | 0); if (stop) return;
    }
    return;
  }
  if (togo === 2) {
    const need2 = limT - depth - 2;
    let mk = ALLOW[last];
    while (mk !== 0) {
      const m1 = 31 - Math.clz32(mk);
      mk ^= 1 << m1;
      const t2 = TW[tw * 18 + m1], f2 = FL[fl * 18 + m1], s2 = SL[sl * 18 + m1];
      let m2s = T0[t2] & F0[f2] & S0[s2] & ALLOW[(m1 / 3) | 0] & NOT_H;
      if (m2s === 0) continue;
      nodes++;
      const cp1 = C18[cp * 18 + m1];
      path[depth] = m1;
      while (m2s !== 0) {
        const m2 = 31 - Math.clz32(m2s);
        m2s ^= 1 << m2;
        if (PCPM[C18[cp1 * 18 + m2]] > need2) continue;
        path[depth + 1] = m2; leaf(depth + 2, (m2 / 3) | 0); if (stop) return;
      }
    }
    return;
  }
  let look = togo === EXR + 1;
  if (togo <= EXR) { if (dn < 0) dn = exactDist(tw, fl, sl); look = togo - dn < 2; }
  let mask = ALLOW[last];
  if (togo > EXR || look) {
    const i1 = tw * 495 + sl, i2 = fl * 495 + sl, i3 = tw * 2048 + fl;
    let d = PTS[i1];
    if (d === togo) mask &= DTS[i1]; else if (d === togo - 1) mask &= NTS[i1];
    d = PFS[i2];
    if (d === togo) mask &= DFS[i2]; else if (d === togo - 1) mask &= NFS[i2];
  }
  while (mask !== 0) {
    const m = 31 - Math.clz32(mask);
    mask ^= 1 << m;
    const t2 = TW[tw * 18 + m], f2 = FL[fl * 18 + m], s2 = SL[sl * 18 + m];
    let dd = -1;
    if (look) { dd = exactDist(t2, f2, s2); if (dd >= togo) continue; }
    path[depth] = m;
    phase1(depth + 1, t2, f2, s2, (m / 3) | 0, C18[cp * 18 + m], dd);
    if (stop) return;
  }
}

// one root (a view with a tail of k moves prepended on the solved end) at one phase-1 depth
function sweepRoot(cube, tw, fl, sl, d1, k) {
  rootCube = cube; tailK = k; limE = limT - k;
  if (d1 > limE) return;
  lim1 = d1;
  nodes += 2;
  if (d1 === 0) { if (tw === 0 && fl === 0 && sl === 0) leaf(0, 6); return; }
  if (Math.max(PTS[tw * 495 + sl], PFS[fl * 495 + sl]) > d1) return;
  if (d1 <= EXR && exactDist(tw, fl, sl) > d1) return;
  phase1(0, tw, fl, sl, 6, permRank(cube.cp, 8), -1);
}

let KT = 4;
const setKT = (k) => { KT = k; };
let TL = null;
function buildTails() {
  TL = [];
  let cur = [{ mv: [], st: ident(), last: 6 }];
  for (let k = 0; k <= KT; k++) {
    if (k > 0) {
      const next = [];
      for (const e of cur) for (const m of NEXT1[e.last]) {
        if (k === 1 && IN2[m]) continue;
        next.push({ mv: e.mv.concat([m]), st: mul(e.st, MV[m]), last: (m / 3) | 0 });
      }
      cur = next;
    }
    const n = cur.length, t = { n, mv: new Int8Array(n * k), cp: new Int8Array(n * 8), co: new Int8Array(n * 8), ep: new Int8Array(n * 12), eo: new Int8Array(n * 12) };
    cur.forEach((e, i) => { t.mv.set(e.mv, i * k); t.cp.set(e.st.cp, i * 8); t.co.set(e.st.co, i * 8); t.ep.set(e.st.ep, i * 12); t.eo.set(e.st.eo, i * 12); });
    TL.push(t);
  }
}
// Y = C * X: the tail's cubie multiplied on the front of the view's cube
const yCube = { cp: new Int8Array(8), co: new Int8Array(8), ep: new Int8Array(12), eo: new Int8Array(12) };
function tailRoot(t, i, X) {
  const y = yCube;
  // (C*X).cp[a] = C.cp[X.cp[a]]; orientation adds
  for (let a = 0; a < 8; a++) { const j = X.cp[a]; y.cp[a] = t.cp[i * 8 + j]; y.co[a] = (t.co[i * 8 + j] + X.co[a]) % 3; }
  for (let a = 0; a < 12; a++) { const j = X.ep[a]; y.ep[a] = t.ep[i * 12 + j]; y.eo[a] = (t.eo[i * 12 + j] + X.eo[a]) & 1; }
  return y;
}
function rootsOf(v, k) {
  if (v.roots[k]) return v.roots[k];
  const t = TL[k], n = t.n, tw = new Uint16Array(n), fl = new Uint16Array(n), sl = new Uint16Array(n), rd = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const y = tailRoot(t, i, v.cube);
    tw[i] = encTwist(y.co); fl[i] = encFlip(y.eo); sl[i] = encSlice(y.ep);
    rd[i] = exactDist(tw[i], fl[i], sl[i]);
  }
  return (v.roots[k] = { tw, fl, sl, rd });
}
function makeViews(cube) {
  const out = [];
  for (const inv of [false, true]) {
    const base = inv ? inverseCube(cube) : cube;
    for (const view of VIEWS) {
      const rc = rotatedCube(base, view);
      const roots = [];
      out.push({ cube: rc, inv, view, roots });
    }
  }
  return out;
}
const invMove = (m) => ((m / 3) | 0) * 3 + (2 - (m % 3));
const toOriginal = (v, moves) => {
  let r = moves.map((m) => v.view.invFace[(m / 3) | 0] * 3 + (m % 3));
  if (v.inv) r = r.reverse().map(invMove);
  return r;
};

export function newState(cube, kmax) { return { views: makeViews(cube), kmax, D: 7, k: 0, vi: 0, ti: 0 }; }

// Resumable: a sweep interrupted by the node cap is repeated on the next call. Level D = phase-1 depth + tail length.
export function solveCube(st, budget, startT) {
  let best = null;
  limT = startT; bestLen = 99; bestMoves = null; stop = false; nodes = 0; cap = budget;
  while (st.D <= 20 && st.D <= limT) {
    while (st.k <= st.kmax) {
      const k = st.k, d1 = st.D - k;
      if (d1 >= 0) {
        while (st.vi < st.views.length) {
          const v = st.views[st.vi], R = rootsOf(v, k), t = TL[k];
          while (st.ti < t.n) {
            const i = st.ti, rd = R.rd[i];
            if (rd <= d1 || (rd === 255 && d1 > EXR)) {
              const y = tailRoot(t, i, v.cube);
              for (let a = 0; a < k; a++) tailMv[a] = t.mv[i * k + a];
              const before = bestMoves;
              bestMoves = null;
              sweepRoot(y, R.tw[i], R.fl[i], R.sl[i], d1, k);
              if (bestMoves) best = toOriginal(v, bestMoves); else bestMoves = before;
              if (stop) return { moves: best, used: nodes, exhausted: true };
            }
            st.ti++;
          }
          st.ti = 0; st.vi++;
        }
        st.vi = 0;
      }
      st.k++;
    }
    st.k = 0; st.D++;
  }
  return { moves: best, used: nodes, exhausted: false };
}

const POOL = 46e6;
const ROUND1 = 0.5;

// Deep search: a first round for every cube (its first solution comes from the same search), then the rest of the
// pool on the cubes that can still improve. A cube still unanswered after round one gets a plain two-phase answer.
function solveAll(cubes, total, round1, write) {
  const n = cubes.length;
  const answers = cubes.map(() => null);
  const done = cubes.map(() => false);
  const states = cubes.map((c) => newState(c, KT));
  let pool = total;
  const deep = (i, share) => {
    const r = solveCube(states[i], share, answers[i] ? answers[i].length - 1 : 26);
    pool -= r.used;
    if (r.moves && isSolved(replay(cubes[i], r.moves)) && (!answers[i] || r.moves.length < answers[i].length)) { answers[i] = r.moves; write(i, answers[i]); }
    if (!r.exhausted) done[i] = true;
  };
  const first = Math.floor(pool * round1 / n);
  for (let i = 0; i < n; i++) deep(i, first);
  for (let i = 0; i < n; i++) {
    if (answers[i]) continue;
    let r = solveCube(newState(cubes[i], 0), 400000, 30);
    if (!r.moves) r = solveCube(newState(cubes[i], 0), 4000000, 40);
    answers[i] = r.moves;
    write(i, answers[i]);
  }
  const todo = cubes.map((_, i) => i).filter((i) => !done[i] && answers[i].length > 15).sort((x, y) => answers[y].length - answers[x].length || x - y);
  let weight = 0;
  for (const i of todo) weight += answers[i].length - 15;
  const rest = pool;
  for (const i of todo) deep(i, Math.floor(rest * (answers[i].length - 15) / weight));
  return answers;
}

if (process.argv[1] && process.argv[1].endsWith('main.ts')) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();
  const ids = readdirSync(I).sort();
  const cubes = ids.map((id) => fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim()));
  solveAll(cubes, POOL, ROUND1, (i, moves) => {
    mkdirSync(join(O, ids[i]), { recursive: true });
    writeFileSync(join(O, ids[i], 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  });
}
export { exactDist, initTables, fromFacelets, replay, isSolved, moveName, MV, ident, mul, faceletsOf, setKT, solveAll };
