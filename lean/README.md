# Formal check of the algebraic steps of Theorem S1

`S1Algebra.lean` is checked with Lean 4 (v4.36.0) and Mathlib (revision fc4f59e577). It proves:

- `penalty_expansion`: the penalty expansion of Step 3 of the proof. For a symmetric Q,
  (a/2)[(θ+u/s)ᵀQ(θ+u/s) − θᵀQθ] = (a/s)uᵀQθ + (a/(2s²))uᵀQu.
- `drift_cancellation`: the recentering of Step 5.3. With ∇L_N = s·s̃ + s²·aQθ*, the linear term is
  s̃ − s(a_N/s² − a)Qθ*.
- `psd_kernel`: for a positive semidefinite Q, θᵀQθ = 0 implies Qθ = 0.
- `laplacian_zero_connected`: the Laplacian form Σᵢⱼ wᵢⱼ(θᵢ − θⱼ)² with nonnegative weights vanishes
  only for constant θ when the graph of positive weights is connected. This is the statement that
  the limit under the original scaling has constant intensities across the city.

Every theorem depends only on the standard axioms `propext`, `Classical.choice` and `Quot.sound`;
there is no `sorry`.

The asymptotic parts of the proof are not formalized. Those are the argmin theorem, the
epi-convergence argument and the central limit theorem, and Mathlib does not yet provide them.

To check, run `lake env lean S1Algebra.lean` inside any Lean project that depends on the Mathlib
revision above.
