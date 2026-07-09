/-
  Proposition 4 (collapse traps), machine-checked over ℚ with finite sample size K ≥ 2.

  With the leave-one-out (RLOO) baseline the advantage of a sample is zero whenever the sampled rewards
  agree, so the RLOO gradient estimator ∑ₖ Aₖ • scoreₖ vanishes for ANY scores. Hence a policy that is
  deterministic on an instance (all K sampled worlds coincide ⇒ equal rewards) is a stationary point of
  the RLOO surrogate, whether or not its prediction is correct: plain RLOO cannot leave it. This is the
  trap the entropy stabilizer removes (its gradient is nonzero on the deterministic boundary).
-/
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Field.Rat
import Mathlib.Algebra.Module.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic

open scoped BigOperators

namespace CollapseTrap

variable {K : ℕ}

/-- Leave-one-out baseline for sample `k`: mean reward of the other `K-1` samples. -/
def looBaseline (r : Fin K → ℚ) (k : Fin K) : ℚ := ((∑ j, r j) - r k) / (K - 1)

/-- RLOO advantage of sample `k`. -/
def advantage (r : Fin K → ℚ) (k : Fin K) : ℚ := r k - looBaseline r k

/-- **Zero advantage under agreement.** If all sampled rewards equal `c`, every advantage is `0`. -/
theorem advantage_eq_zero_of_const (hK : 2 ≤ K) {r : Fin K → ℚ} {c : ℚ}
    (h : ∀ j, r j = c) (k : Fin K) : advantage r k = 0 := by
  have hsum : (∑ j, r j) = (K : ℚ) * c := by
    calc (∑ j, r j) = ∑ _j : Fin K, c := by simp only [h]
      _ = (Finset.univ.card : ℕ) • c := Finset.sum_const c
      _ = (K : ℚ) * c := by rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hKne : ((K : ℚ) - 1) ≠ 0 := by
    have : (1 : ℚ) < (K : ℚ) := by exact_mod_cast lt_of_lt_of_le one_lt_two hK
    linarith
  unfold advantage looBaseline
  rw [hsum, h k]
  field_simp
  ring

/-- **Proposition 4 (collapse trap).** When the sampled rewards agree, the RLOO gradient estimator
    `∑ₖ Aₖ • scoreₖ` is zero for ANY scores: the deterministic policy is a stationary point. -/
theorem rloo_grad_eq_zero_of_const {M : Type*} [AddCommGroup M] [Module ℚ M]
    (hK : 2 ≤ K) {r : Fin K → ℚ} {c : ℚ} (h : ∀ j, r j = c) (score : Fin K → M) :
    ∑ k, advantage r k • score k = 0 := by
  refine Finset.sum_eq_zero (fun k _ => ?_)
  rw [advantage_eq_zero_of_const hK h k, zero_smul]

end CollapseTrap

#print axioms CollapseTrap.rloo_grad_eq_zero_of_const
