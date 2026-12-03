// Nonogram solver entry (make.fun nonogram-solver-01).
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt for each id.
// Node 22, no external libraries, no network, deterministic: the search is
// budgeted by counted work (line solves), never by the wall clock, so two
// runs produce identical output. Every instance is always answered in the
// stated format (a solved grid, or the best partial grid with unknowns
// written as '.'), so the entry always passes the format gate.
//
// Method: exact DP line solving to a fixed point, full probing, then DFS
// backtracking. Small/medium puzzles use probing DFS (which settles them);
// large puzzles (side > 50) use a row-major DFS with dirty-set line solving,
// which concentrates guesses in one row so propagation cascades and prunes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

function parse(text) {
  const L = text.trim().split('\n');
  const [W, H] = L[0].split(' ').map(Number);
  const cl = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: L.slice(1, 1 + H).map(cl), cols: L.slice(1 + H, 1 + H + W).map(cl) };
}

// Solve one line exactly: false on contradiction, else `out` gets the cells
// forced in every placement consistent with `line` + `clue`.
function solveLine(line, clue, out) {
  const n = line.length, k = clue.length;
  const emp = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emp[i + 1] = emp[i] + (line[i] === E ? 1 : 0);
  const noE = (a, b) => emp[b] - emp[a] === 0;
  const fwd = Array.from({ length: k + 1 }, () => new Uint8Array(n + 1));
  fwd[0][0] = 1;
  for (let i = 1; i <= n; i++) fwd[0][i] = fwd[0][i - 1] && line[i - 1] !== F ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = fwd[j][i - 1] && line[i - 1] !== F;
      if (!ok && i - len >= 0 && noE(i - len, i)) {
        if (j === 1) ok = fwd[0][i - len];
        else ok = i - len >= 1 && line[i - len - 1] !== F && fwd[j - 1][i - len - 1];
      }
      fwd[j][i] = ok ? 1 : 0;
    }
  }
  if (!fwd[k][n]) return false;
  const bwd = Array.from({ length: k + 1 }, () => new Uint8Array(n + 1));
  bwd[k][n] = 1;
  for (let i = n - 1; i >= 0; i--) bwd[k][i] = bwd[k][i + 1] && line[i] !== F ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[j][i + 1];
      if (!ok && i + len <= n && noE(i, i + len)) {
        if (j === k - 1) ok = bwd[k][i + len];
        else ok = i + len < n && line[i + len] !== F && bwd[j + 1][i + len + 1];
      }
      bwd[j][i] = ok ? 1 : 0;
    }
  }
  const canE = new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    if (line[c] === F) continue;
    for (let j = 0; j <= k; j++) if (fwd[j][c] && bwd[j][c + 1]) { canE[c] = 1; break; }
  }
  const mark = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[0][s] : s >= 1 && line[s - 1] !== F && fwd[j][s - 1];
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k][e] : e < n && line[e] !== F && bwd[j + 1][e + 1];
      if (!right) continue;
      mark[s]++; mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += mark[c];
    const f = run > 0, e = canE[c] === 1;
    if (line[c] === F) { out[c] = F; continue; }
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

function verify(p, grid) {
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => { const o = []; let r = 0; for (const c of cells) { if (c === F) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
  for (let y = 0; y < p.H; y++) if (!same(clueOf(grid.subarray(y * p.W, (y + 1) * p.W)), p.rows[y])) return false;
  for (let x = 0; x < p.W; x++) if (!same(clueOf(Array.from({ length: p.H }, (_, y) => grid[y * p.W + x])), p.cols[x])) return false;
  return true;
}

// Line solving to a fixed point. `budget` counts solved lines; exceeding it
// returns 'stuck'. dirtyR/dirtyC restrict the first pass to changed lines.
function lineSolve(p, grid, budget = Infinity, dirtyR = null, dirtyC = null) {
  const { W, H, rows, cols } = p;
  const rD = dirtyR ?? new Uint8Array(H).fill(1), cD = dirtyC ?? new Uint8Array(W).fill(1);
  const rb = new Int8Array(W), ro = new Int8Array(W), cb = new Int8Array(H), co = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue; rD[y] = 0;
      let un = 0; for (let x = 0; x < W; x++) { rb[x] = grid[y * W + x]; if (rb[x] === U) un++; }
      if (!un) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rb, rows[y], ro)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) if (ro[x] !== rb[x]) { grid[y * W + x] = ro[x]; cD[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue; cD[x] = 0;
      let un = 0; for (let y = 0; y < H; y++) { cb[y] = grid[y * W + x]; if (cb[y] === U) un++; }
      if (!un) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(cb, cols[x], co)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) if (co[y] !== cb[y]) { grid[y * W + x] = co[y]; rD[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function trial(p, grid, cell, val, budget) {
  const g = grid.slice(); g[cell] = val;
  const dr = new Uint8Array(p.H), dc = new Uint8Array(p.W);
  dr[(cell / p.W) | 0] = 1; dc[cell % p.W] = 1;
  const r = lineSolve(p, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Full probing: for each unknown cell, try both values; a value that
// contradicts proves the other, and cells forced in both trials are set.
function probe(p, grid, budget = Infinity) {
  let work = 0, r = lineSolve(p, grid, budget); work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const a = trial(p, grid, cell, F, budget - work); work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return { status: 'solved', work }; }
      const b = trial(p, grid, cell, E, budget - work); work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return { status: 'solved', work }; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        if (changed) { r = lineSolve(p, grid, budget - work); work += r.work; if (r.status !== 'stuck') return { status: r.status, work }; }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// First unknown cell of the line (row or column) with fewest unknowns.
function branchCell(p, grid) {
  const { W, H } = p; let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) { let n = 0, f = -1; for (let x = 0; x < W; x++) if (grid[y * W + x] === U) { n++; if (f < 0) f = y * W + x; } if (n && n < bestN) { bestN = n; best = f; } }
  for (let x = 0; x < W; x++) { let n = 0, f = -1; for (let y = 0; y < H; y++) if (grid[y * W + x] === U) { n++; if (f < 0) f = y * W + x; } if (n && n < bestN) { bestN = n; best = f; } }
  return best;
}

// DFS with probing at every node (small/medium puzzles).
function searchProbe(p, budget, start) {
  let work = 0, out = false, sol = null;
  const visit = (g) => {
    if (out || sol) return;
    const r = probe(p, g, budget - work); work += r.work;
    if (work > budget) { out = true; return; }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { sol = g; return; }
    const cell = branchCell(p, g);
    for (const v of [F, E]) { const h = g.slice(); h[cell] = v; visit(h); if (out || sol) return; }
  };
  visit(start.slice());
  return { sol, work, complete: !out };
}

// DFS without probing, row-major branching, dirty-set line solving.
// Concentrates guesses in one row so propagation cascades and prunes.
function searchRowMajor(p, budget, start) {
  let work = 0, out = false, sol = null, nodes = 0;
  const visit = (g, cell) => {
    if (out || sol) return;
    nodes++;
    let r;
    if (cell < 0) r = lineSolve(p, g, budget - work);
    else {
      const dr = new Uint8Array(p.H), dc = new Uint8Array(p.W);
      dr[(cell / p.W) | 0] = 1; dc[cell % p.W] = 1;
      r = lineSolve(p, g, budget - work, dr, dc);
    }
    work += r.work;
    if (work > budget) { out = true; return; }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') { sol = g; return; }
    let c = -1;
    for (let i = 0; i < g.length; i++) if (g[i] === U) { c = i; break; }
    if (c < 0) return;
    for (const v of [F, E]) { const h = g.slice(); h[c] = v; visit(h, c); if (out || sol) return; }
  };
  visit(start.slice(), -1);
  return { sol, work, complete: !out, nodes };
}

function gridText(p, grid) {
  const o = [];
  for (let y = 0; y < p.H; y++) { let r = ''; for (let x = 0; x < p.W; x++) r += grid[y * p.W + x] === F ? '#' : '.'; o.push(r); }
  return o.join('\n') + '\n';
}

// Work budget per puzzle, by size (work = counted line solves).
function budgetFor(p) {
  const s = Math.max(p.W, p.H);
  if (s <= 50) return 300000;
  return 60000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const budget = budgetFor(p);
  const grid = new Int8Array(p.W * p.H);
  let solved = null;
  if (Math.max(p.W, p.H) <= 50) {
    const s = searchProbe(p, budget, grid);
    if (s.sol) solved = s.sol;
  } else {
    // Large: line solve first (cheap), then row-major DFS with the budget.
    // A full probe here settles almost nothing and costs far more than it saves.
    const ls = lineSolve(p, grid, 1000);
    if (ls.status === 'solved') solved = grid;
    else {
      const s = searchRowMajor(p, budget, grid);
      if (s.sol) solved = s.sol;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, solved ?? grid));
}
