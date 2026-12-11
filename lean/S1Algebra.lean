/-
Verificacao formal das partes algebricas e combinatorias do Teorema S1
(escala dos pesos da penalidade). As partes assintoticas (teorema do argmin,
epi-convergencia, TCL) nao sao formalizadas aqui.
-/
import Mathlib

open Matrix

namespace S1

set_option linter.unusedSectionVars false

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- Forma bilinear simetrica: `θ ⬝ Q u = u ⬝ Q θ` quando `Q` e simetrica. -/
lemma bilin_symm (Q : Matrix d d ℝ) (hQ : Q.IsSymm) (θ u : d → ℝ) :
    θ ⬝ᵥ (Q *ᵥ u) = u ⬝ᵥ (Q *ᵥ θ) := by
  simp only [dotProduct, mulVec, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  have h : Q j i = Q i j := by
    have := congrArg (fun M => M i j) hQ
    simpa [Matrix.transpose_apply] using this
  rw [h]; ring

/-- Passo 3: expansao da penalidade em `θ + u/s` (com `s = √N`). -/
theorem penalty_expansion (Q : Matrix d d ℝ) (hQ : Q.IsSymm) (θ u : d → ℝ)
    (a s : ℝ) (hs : s ≠ 0) :
    a / 2 * ((θ + s⁻¹ • u) ⬝ᵥ (Q *ᵥ (θ + s⁻¹ • u)) - θ ⬝ᵥ (Q *ᵥ θ))
      = a / s * (u ⬝ᵥ (Q *ᵥ θ)) + a / (2 * s ^ 2) * (u ⬝ᵥ (Q *ᵥ u)) := by
  have hsym := bilin_symm Q hQ θ u
  simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct,
    dotProduct_smul, smul_dotProduct, smul_eq_mul] at *
  rw [hsym]
  field_simp
  ring

/-- Passo 5.3: com `∇L_N = s·s̃ + N·∇L̄`, `∇L̄ = a·Qθ*` e `N = s²`, o termo linear
recentrado e `s̃ − s(a_N/N − a)Qθ*`. -/
theorem drift_cancellation (stil v : d → ℝ) (a aN s : ℝ) (hs : s ≠ 0) :
    s⁻¹ • (s • stil + s ^ 2 • (a • v)) - (aN / s) • v
      = stil - (s * (aN / s ^ 2 - a)) • v := by
  ext i
  simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  field_simp
  ring

/-- Para `Q` semidefinida positiva, `θᵀQθ = 0` implica `Qθ = 0`. -/
theorem psd_kernel (Q : Matrix d d ℝ) (hQ : Q.PosSemidef) (θ : d → ℝ)
    (h0 : θ ⬝ᵥ (Q *ᵥ θ) = 0) : Q *ᵥ θ = 0 := by
  have := (hQ.dotProduct_mulVec_zero_iff (x := θ)).1
  simpa using this (by simpa using h0)

/-- Forma de Laplaciano com pesos nao negativos: se ela se anula, os valores ligados
por um peso positivo sao iguais. -/
theorem laplacian_zero_edge (w : d → d → ℝ) (hw : ∀ i j, 0 ≤ w i j) (θ : d → ℝ)
    (h0 : ∑ i, ∑ j, w i j * (θ i - θ j) ^ 2 = 0) (i j : d) (hij : 0 < w i j) :
    θ i = θ j := by
  have hnn : ∀ k l, 0 ≤ w k l * (θ k - θ l) ^ 2 := fun k l => mul_nonneg (hw k l) (sq_nonneg _)
  have hrow : ∀ k, 0 ≤ ∑ l, w k l * (θ k - θ l) ^ 2 :=
    fun k => Finset.sum_nonneg (fun l _ => hnn k l)
  have hk := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => hrow k)).1 h0 i (Finset.mem_univ _)
  have hl := (Finset.sum_eq_zero_iff_of_nonneg (fun l _ => hnn i l)).1 hk j (Finset.mem_univ _)
  have hsq : (θ i - θ j) ^ 2 = 0 := by
    rcases mul_eq_zero.1 hl with h | h
    · exact absurd h (ne_of_gt hij)
    · exact h
  have := pow_eq_zero_iff (n := 2) (by norm_num) |>.1 hsq
  linarith

/-- Grafo conexo com pesos positivos nas arestas: a forma se anula so para θ constante
(a frase "intensidades constantes na cidade" do Teorema S1). -/
theorem laplacian_zero_connected (G : SimpleGraph d) (hconn : G.Connected)
    (w : d → d → ℝ) (hw : ∀ i j, 0 ≤ w i j) (hpos : ∀ i j, G.Adj i j → 0 < w i j)
    (θ : d → ℝ) (h0 : ∑ i, ∑ j, w i j * (θ i - θ j) ^ 2 = 0) (i j : d) :
    θ i = θ j := by
  obtain ⟨p⟩ := hconn.preconnected i j
  induction p with
  | nil => rfl
  | cons hadj _ ih =>
      exact (laplacian_zero_edge w hw θ h0 _ _ (hpos _ _ hadj)).trans ih

end S1
