# Nonogram Solver — make.fun bounty entry

Build the best nonogram solver: one program answers 10 nonogram instances
in a single run (Node 22, `main.ts` at the repository root).

## How it works

- **Exact line solving.** Each row/column is solved by a forward/backward
  dynamic program over the clue's block placements: cells every placement
  agrees on are forced. Lines are re-solved to a fixed point with dirty
  queues, so one forced cell cascades through the whole grid.
- **Probing.** At every search node each unknown cell is tried both ways
  (most constrained first): a value that contradicts is ruled out, and
  cells both trials agree on are set. Passes repeat until nothing moves.
- **Search.** Depth-first search branches on the placements of the most
  constrained line (fewest unknown cells), falling back to a single-cell
  guess when a line has too many placements to enumerate (cap 256).
- **Deterministic, work-budgeted.** Budgets are counted in line solves,
  never wall-clock time, so two runs write byte-identical answers. A
  puzzle left unsolved when its budget runs out is answered with its
  propagated partial grid (unknown cells empty), so every instance is
  always answered in the stated format.

## Layout

- `main.ts` — the whole solver (stdlib-free, Node built-ins only).
- `LICENSE` — MIT.

## Run locally (practice set from the kit)

```sh
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## Practice results (kit's practice set, local)

- Score **600,000** / 1,000,000 — 6 of 10 instances solved
  (i001–i006), all 10 answered in format. House baseline line-guess
  1.0.0 scores 200,000 on the same set.
- Wall time ~23 s of the 60 s budget; two runs byte-identical.

The four 60–70-cell instances stay unsolved within budget; they are the
known headroom for a v2 (stronger search for large sparse grids).
