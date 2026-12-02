// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Exact line solving (forward/backward DP over block placements) to a fixed
// point, probing (each unknown cell tried both ways at every search node,
// contradictions learned, agreed cells set), then depth-first search that
// branches on the placements of the most constrained line (fewest unknown
// cells), falling back to a single-cell guess when a line has too many
// placements to enumerate. All budgets are counted in line solves, never
// wall-clock time, so two runs write the same bytes. A puzzle left unsolved
// when its budget runs out is answered with its propagated partial grid
// (unknown cells empty): a valid answer worth no points, so every instance
// is always answered in the stated format.
//
// Written from scratch in this session. The kit only supplied the puzzle
// format, the checker and the house baseline's shallow strategy; the line
// DP, placement counting/enumeration, propagation and search below are this
// entry's own. Node 22 runs this file directly (erasable TypeScript syntax
// only).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  used: number;
  budget: number;
}

/**
 * Exact line solving over one line's block placements. The forward/backward
 * tables are shared by three uses: solving (cells every placement agrees
 * on), counting placements (saturating), and enumerating placements.
 * Scratch buffers are reused across calls; only the current line's range
 * is read, so stale values outside it cannot leak in.
 */
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;
  private fillMark: Int32Array;
  private canEmpty: Uint8Array;
  private cnt: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    const w = maxLen + 1;
    this.fwd = new Uint8Array((maxBlocks + 1) * w);
    this.bwd = new Uint8Array((maxBlocks + 1) * w);
    this.emptyBefore = new Int32Array(w);
    this.filledBefore = new Int32Array(w);
    this.fillMark = new Int32Array(w);
    this.canEmpty = new Uint8Array(maxLen);
    this.cnt = new Int32Array((maxBlocks + 1) * w);
  }

  private noEmpty(a: number, b: number): boolean {
    return this.emptyBefore[b] - this.emptyBefore[a] === 0;
  }

  private noFilled(a: number, b: number): boolean {
    return this.filledBefore[b] - this.filledBefore[a] === 0;
  }

  /**
   * Fill the prefix sums and the fwd/bwd placement tables. fwd[j][i]:
   * blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L).
   * Answers false when no placement fits (contradiction).
   */
  private tables(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { fwd, bwd } = this;
    for (let i = 0; i < L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // Cells never written by the recurrences below must not keep a previous
    // call's values: bwd[j][L] is 0 while blocks remain, fwd[j][0] is 0
    // while any block is placed. (A reused scratch buffer kept the last
    // call's bwd row for the same j, which over-approximated the suffix
    // and hid forced filled cells.)
    for (let j = 0; j < k; j++) bwd[j * W1 + L] = 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && this.noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W1 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  /**
   * One line solved exactly: every placement of the clue's blocks consistent
   * with the known cells is weighed; cells every placement agrees on are
   * written to `out`. Answers false when no placement fits.
   */
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    if (!this.tables(line, clue)) return false;
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { fwd, bwd, fillMark, canEmpty } = this;
    for (let c = 0; c < L; c++) {
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[c] = e;
    }
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const left =
          j === 0
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W1 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W1 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        if (!f) return false;
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        if (!e) return false;
        out[c] = EMPTY;
      } else {
        if (!f && !e) return false;
        out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
      }
    }
    return true;
  }

  /** Placements of the clue on the line, counted with saturation at cap+1. */
  private countFromTables(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { cnt } = this;
    for (let j = 0; j <= k; j++) cnt[j * W1] = j === 0 ? 1 : 0;
    for (let i = 0; i <= L; i++) cnt[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && this.noEmpty(s, i)) {
          let left = 0;
          if (j === 1) left = cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) left = cnt[prev + s - 1];
          v += left;
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * W1 + L]!;
  }

  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    if (!this.tables(line, clue)) return 0;
    return this.countFromTables(line, clue, cap);
  }

  /**
   * Every placement of the clue on the line (each a full line assignment),
   * or null when there are more than cap of them. An empty array means the
   * line is infeasible.
   */
  placements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
    if (!this.tables(line, clue)) return [];
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    const { fwd, bwd } = this;
    const n = this.countFromTables(line, clue, cap);
    if (n > cap) return null;
    const starts: number[] = new Array<number>(k).fill(0);
    const out: Int8Array[] = [];
    const place = (j: number, minStart: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        const p = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          const s = starts[b]!;
          for (let i = 0; i < clue[b]!; i++) p[s + i] = FILLED;
        }
        out.push(p);
        return;
      }
      const len = clue[j]!;
      for (let s = minStart; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        // The gap since the previous block (its separator cell included)
        // holds no filled cell of the line: the blocks placed so far are
        // the only cover for what came before, so an existence check on
        // the prefix tables would wrongly admit another start.
        const left = j === 0 ? this.noFilled(0, s) : this.noFilled(minStart - 1, s);
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W1 + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W1 + e + 1] === 1;
        if (!right) continue;
        starts[j] = s;
        place(j + 1, e + 1);
        if (out.length >= cap) return;
      }
    };
    place(0, 0);
    return out;
  }
}

/** The block lengths of one line of cells. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!sameClue(lineClue(col), puzzle.cols[x]!)) return false;
  }
  return true;
}

interface BranchLine {
  isRow: boolean;
  index: number;
  cells: Int8Array;
  clue: number[];
}

class Solver {
  private line: LineSolver;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private rowDirty: Uint8Array;
  private colDirty: Uint8Array;
  private oneRow: Uint8Array;
  private oneCol: Uint8Array;

  constructor(puzzle: Puzzle) {
    const maxLen = Math.max(puzzle.width, puzzle.height);
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.line = new LineSolver(maxLen, maxBlocks);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.rowDirty = new Uint8Array(puzzle.height);
    this.colDirty = new Uint8Array(puzzle.width);
    this.oneRow = new Uint8Array(puzzle.height);
    this.oneCol = new Uint8Array(puzzle.width);
  }

  /**
   * Line solving to a fixed point on `grid` (changed in place). A null
   * dirty set means every line of that orientation starts dirty; otherwise
   * only the marked lines do (a branch just changed those).
   */
  propagate(
    puzzle: Puzzle,
    grid: Int8Array,
    work: Work,
    rowInit: Uint8Array | null,
    colInit: Uint8Array | null,
  ): Status {
    const { width: W, height: H } = puzzle;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    if (rowInit) rowDirty.set(rowInit);
    else rowDirty.fill(1);
    if (colInit) colDirty.set(colInit);
    else colDirty.fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work.used > work.budget) return 'budget';
        if (!this.line.solve(this.rowBuf, puzzle.rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++work.used > work.budget) return 'budget';
        if (!this.line.solve(this.colBuf, puzzle.cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verify(puzzle, grid) ? 'solved' : 'contradiction';
  }

  /** The row or column with the fewest unknown cells (> 0). */
  private branchLine(puzzle: Puzzle, grid: Int8Array): BranchLine | null {
    const { width: W, height: H } = puzzle;
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowU[y]!++;
          colU[x]!++;
        }
      }
    }
    let best: BranchLine | null = null;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      if (rowU[y]! > 0 && rowU[y]! < bestCount) {
        bestCount = rowU[y]!;
        best = { isRow: true, index: y, cells: grid.slice(y * W, (y + 1) * W), clue: puzzle.rows[y]! };
      }
    }
    for (let x = 0; x < W; x++) {
      if (colU[x]! > 0 && colU[x]! < bestCount) {
        bestCount = colU[x]!;
        const cells = new Int8Array(H);
        for (let y = 0; y < H; y++) cells[y] = grid[y * W + x]!;
        best = { isRow: false, index: x, cells, clue: puzzle.cols[x]! };
      }
    }
    return best;
  }

  private singleRow(y: number): Uint8Array {
    this.oneRow.fill(0);
    this.oneRow[y] = 1;
    return this.oneRow;
  }

  private singleCol(x: number): Uint8Array {
    this.oneCol.fill(0);
    this.oneCol[x] = 1;
    return this.oneCol;
  }

  /**
   * Probing: try each unknown cell both ways, most constrained first.
   * A value that contradicts is ruled out (the other trial's grid, already
   * propagated under that value, becomes the grid); cells both trials
   * agree on are set. Passes repeat until a full pass moves nothing.
   * Trial grids are copies, so a contradiction never corrupts the grid.
   */
  private probe(puzzle: Puzzle, grid: Int8Array, work: Work, maxTrials: number): Status {
    const { width: W, height: H } = puzzle;
    let trials = 0;
    for (let pass = 0; pass < 8; pass++) {
      const rowU = new Int32Array(H);
      const colU = new Int32Array(W);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] === UNKNOWN) {
            rowU[y]!++;
            colU[x]!++;
          }
        }
      }
      const order: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
      order.sort((a, b) => {
        const sa = rowU[Math.floor(a / W)]! + colU[a % W]!;
        const sb = rowU[Math.floor(b / W)]! + colU[b % W]!;
        return sa - sb || a - b;
      });
      let changed = false;
      for (const cell of order) {
        if (grid[cell] !== UNKNOWN) continue;
        if (trials >= maxTrials) return 'stuck';
        if (work.used > work.budget) return 'budget';
        trials++;
        const y = Math.floor(cell / W);
        const x = cell % W;
        const gF = grid.slice();
        gF[cell] = FILLED;
        const sF = this.propagate(puzzle, gF, work, this.singleRow(y), this.singleCol(x));
        if (sF === 'solved') {
          grid.set(gF);
          return 'solved';
        }
        const gE = grid.slice();
        gE[cell] = EMPTY;
        const sE = this.propagate(puzzle, gE, work, this.singleRow(y), this.singleCol(x));
        if (sE === 'solved') {
          grid.set(gE);
          return 'solved';
        }
        if (sF === 'budget' || sE === 'budget') return 'budget';
        if (sF === 'contradiction' && sE === 'contradiction') return 'contradiction';
        if (sF === 'contradiction') {
          grid.set(gE);
          changed = true;
          continue;
        }
        if (sE === 'contradiction') {
          grid.set(gF);
          changed = true;
          continue;
        }
        let any = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            grid[i] = gF[i]!;
            any = true;
          }
        }
        if (any) {
          changed = true;
          const s = this.propagate(puzzle, grid, work, null, null);
          if (s !== 'stuck') return s;
        }
      }
      if (!changed) return 'stuck';
    }
    return 'stuck';
  }

  private dfs(
    puzzle: Puzzle,
    grid: Int8Array,
    work: Work,
    depth: number,
    rowInit: Uint8Array | null,
    colInit: Uint8Array | null,
  ): Int8Array | null {
    if (depth > 4000) return null;
    const status = this.propagate(puzzle, grid, work, rowInit, colInit);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    // Probing at every node (trial caps shrink with depth: shallow nodes
    // hold many unknowns, deep nodes few). A probe that contradicts or
    // agrees prunes far harder than a blind guess.
    const trials = depth === 0 ? 2000 : depth === 1 ? 1000 : 300;
    const pr = this.probe(puzzle, grid, work, trials);
    if (pr === 'solved') return grid;
    if (pr !== 'stuck') return null;
    const bl = this.branchLine(puzzle, grid);
    if (!bl) return verify(puzzle, grid) ? grid : null;
    const { width: W, height: H } = puzzle;
    const list = this.line.placements(bl.cells, bl.clue, 256);
    if (list === null) {
      // Too many placements for this line: guess its first unknown cell.
      let i = 0;
      while (i < bl.cells.length && bl.cells[i] !== UNKNOWN) i++;
      const cell = bl.isRow ? bl.index * W + i : i * W + bl.index;
      const y = Math.floor(cell / W);
      const x = cell % W;
      for (const v of [FILLED, EMPTY]) {
        const child = grid.slice();
        child[cell] = v;
        const found = this.dfs(puzzle, child, work, depth + 1, this.singleRow(y), this.singleCol(x));
        if (found) return found;
        if (work.used > work.budget) return null;
      }
      return null;
    }
    if (list.length === 0) return null;
    for (const p of list) {
      const child = grid.slice();
      if (bl.isRow) {
        for (let x = 0; x < W; x++) child[bl.index * W + x] = p[x]!;
      } else {
        for (let y = 0; y < H; y++) child[y * W + bl.index] = p[y]!;
      }
      const found = this.dfs(
        puzzle,
        child,
        work,
        depth + 1,
        bl.isRow ? this.singleRow(bl.index) : null,
        bl.isRow ? null : this.singleCol(bl.index),
      );
      if (found) return found;
      if (work.used > work.budget) return null;
    }
    return null;
  }

  solve(puzzle: Puzzle, budget: number): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(puzzle.width * puzzle.height);
    const work: Work = { used: 0, budget };
    const first = this.propagate(puzzle, grid, work, null, null);
    if (first === 'solved') return { grid, solved: true };
    if (first !== 'stuck') return { grid, solved: false };
    const found = this.dfs(puzzle, grid, work, 0, null, null);
    if (found) return { grid: found, solved: true };
    return { grid, solved: false };
  }
}

/** Work budget by puzzle size. Large puzzles get a modest budget: the
 *  practice set's 60-70s stay unsolved even at 800k work, so extra work
 *  there buys almost nothing and only risks the 60 s wall. */
function budgetFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return 60000;
  if (cells <= 2500) return 250000;
  return 200000;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const { grid } = solver.solve(puzzle, budgetFor(puzzle));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
