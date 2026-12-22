# End-to-End 2D Calderon Uniqueness from Weak H^1(Q_L) DtN Data in Lean 4

Standalone Lean 4 (v4.36.0) + Mathlib end-to-end formalization of 2D Calderon global conductivity uniqueness (Nachman 1996 / Bukhgeim 2008) directly from non-vacuous Hilbert Sobolev weak H^1(Q_L) conormal Dirichlet-to-Neumann (DtN) pairings on the 2D square, via 2D mollification, Caccioppoli interior regularity, weak-to-exterior Cauchy data transfer, and 2D Liouville uniqueness.

## Verified Compared Theorems (`Palomar.Challenge` / `Palomar.Solution`)

- `Calderon2DEndToEndDtNChallenge.exists_unique_weakIsoDirichletLift2D`
- `Calderon2DEndToEndDtNChallenge.corner_trace_dirichlet_solvable_2D`
- `Calderon2DEndToEndDtNChallenge.liouville_2d_uniqueness`
- `Calderon2DEndToEndDtNChallenge.calderon_2d_end_to_end_dtn_H1`
- `Calderon2DEndToEndDtNChallenge.calderon_2d_nonvacuous_witness`

## Verification

Built and audited under Lean `4.36.0` and Mathlib `v4.36.0` (`335` `MathlibExt` modules, zero `sorry`, strictly standard axioms `{propext, Classical.choice, Quot.sound}`):

```bash
python3 check.py
lake build Palomar.Challenge
```

## License & Attribution

Original work Copyright 2026 Skyler Niedzielski, licensed under the Apache License, Version 2.0 (`LICENSE`).
Upstream helper modules from `facebookresearch/atlas-lean` retain their original Apache-2.0 notices (`NOTICE`, `LICENSE.atlas`).
