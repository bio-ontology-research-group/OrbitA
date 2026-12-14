import OrbitSGD

/-!
# Finite-M ratio bound in the symmetrized tuple model

`p` is a finite base probability law, `S` the sum of positive importance weights,
and `A` the centered score numerator (one arbitrary scalar direction).
The symmetrized anchored tuple law has mass `p(o) * S(o) / M`.

This file checks normalization, zero centered mean, the exact second-moment
identity, and the 1/M rate. The iid tuple moment identities and the equivalence
between this tilted law and the implementation's fixed identity anchor are
explicit premises / external obligations, NOT silently asserted as proved.
-/

open scoped BigOperators
namespace OrbitFiniteM
open OrbitSGD

variable {Ω : Type*} [Fintype Ω]

noncomputable def tilted (p S : Ω → ℝ) (m : ℝ) : Ω → ℝ :=
  fun o => p o * S o / m

omit [Fintype Ω] in
theorem tilted_nonneg (p S : Ω → ℝ) (m : ℝ)
    (hp : ∀ o, 0 ≤ p o) (hS : ∀ o, 0 ≤ S o) (hm : 0 ≤ m) :
    ∀ o, 0 ≤ tilted p S m o := by
  intro o
  exact div_nonneg (mul_nonneg (hp o) (hS o)) hm

theorem tilted_normalized (p S : Ω → ℝ) (m : ℝ) (hm : 0 < m)
    (hmean : avg p S = m) : ∑ o, tilted p S m o = 1 := by
  simp only [tilted, ← Finset.sum_div]
  change avg p S / m = 1
  rw [hmean]
  exact div_self (ne_of_gt hm)

theorem centered_mean (p S A : Ω → ℝ) (m : ℝ)
    (hS : ∀ o, S o ≠ 0) (hA : avg p A = 0) :
    avg (tilted p S m) (fun o => A o / S o) = 0 := by
  calc _ = avg p A / m := by
          simp only [avg, tilted, Finset.sum_div]
          apply Finset.sum_congr rfl
          intro o _
          field_simp [hS o]
    _ = 0 := by rw [hA]; simp

theorem centered_second_moment (p S A : Ω → ℝ) (m : ℝ)
    (hS : ∀ o, S o ≠ 0) :
    avg (tilted p S m) (fun o => (A o / S o) ^ 2) =
      avg p (fun o => A o ^ 2 / S o) / m := by
  simp only [avg, tilted, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro o _
  field_simp [hS o]

/-- The iid second-moment premise is `E[A^2] <= m*a2`; the denominator is
bounded below by `m*zmin`. The conclusion is an actual second-moment bound
under the tilted law, not a premise restating that conclusion. -/
theorem finite_M_rate (p S A : Ω → ℝ) (m zmin a2 : ℝ)
    (hp : ∀ o, 0 ≤ p o) (hm : 0 < m) (hz : 0 < zmin)
    (hS : ∀ o, m * zmin ≤ S o)
    (hsecond : avg p (fun o => A o ^ 2) ≤ m * a2) :
    avg (tilted p S m) (fun o => (A o / S o) ^ 2) ≤ a2 / (m * zmin) := by
  have hden : 0 < m * zmin := mul_pos hm hz
  have hSpos : ∀ o, 0 < S o := fun o => lt_of_lt_of_le hden (hS o)
  rw [centered_second_moment p S A m (fun o => ne_of_gt (hSpos o))]
  have hpoint : ∀ o, A o ^ 2 / S o ≤ A o ^ 2 / (m * zmin) := by
    intro o
    exact div_le_div_of_nonneg_left (_root_.sq_nonneg _) hden (hS o)
  have he := avg_mono hp hpoint
  have hid : avg p (fun o => A o ^ 2 / (m * zmin)) =
      avg p (fun o => A o ^ 2) / (m * zmin) := by
    simp [avg, Finset.sum_div, mul_div_assoc]
  rw [hid] at he
  have hh := div_le_div_of_nonneg_right hsecond (le_of_lt hden)
  calc _ ≤ ((m * a2) / (m * zmin)) / m :=
      div_le_div_of_nonneg_right (he.trans hh) (le_of_lt hm)
    _ = a2 / (m * zmin) := by field_simp

/-- Replacing the second moment constant by zmax times the orbit variance
gives the weight-ratio-dependent bound used in the analysis. -/
theorem finite_M_kappa_rate (p S A : Ω → ℝ) (m zmin zmax v a2 : ℝ)
    (hp : ∀ o, 0 ≤ p o) (hm : 0 < m) (hz : 0 < zmin)
    (hS : ∀ o, m * zmin ≤ S o)
    (hsecond : avg p (fun o => A o ^ 2) ≤ m * a2)
    (ha2 : a2 ≤ zmax * v) :
    avg (tilted p S m) (fun o => (A o / S o) ^ 2) ≤
      (zmax / zmin) / m * v := by
  calc _ ≤ a2 / (m * zmin) := finite_M_rate p S A m zmin a2 hp hm hz hS hsecond
    _ ≤ (zmax * v) / (m * zmin) :=
      div_le_div_of_nonneg_right ha2 (le_of_lt (mul_pos hm hz))
    _ = _ := by ring

#print axioms tilted_normalized
#print axioms centered_mean
#print axioms centered_second_moment
#print axioms finite_M_rate
#print axioms finite_M_kappa_rate

end OrbitFiniteM
