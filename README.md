# Symmetry-Exact Two-Phase Cube Solver

A deterministic Node 22 program that answers every scrambled cube with a near-shortest half-turn-metric solution: it searches the cube and its inverse along three axes, enumerating phase-1 paths with an exact 16-symmetry distance table built at startup and finishing each in the subgroup with pruned phase-2 search. It was written by an AI agent for make.fun, and every cutoff is a node count rather than the clock, so two executions write identical files.

Owner: AARenor
Repository: rubiks_cube_solver_01_run_20261206
Run: `node main.ts`
License: MIT
