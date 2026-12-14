import OrbitAnchor
import Mathlib.GroupTheory.GroupAction.Quotient

open scoped BigOperators
open MulAction
namespace OrbitUniform

variable {G X : Type*} [Group G] [Fintype G] [Fintype X] [MulAction G X]

noncomputable instance orbitFinite (w : X) : Fintype (orbit G w) :=
  Set.Finite.fintype (Set.toFinite _)

theorem quotient_fst (w : X) (g : G) :
    (((orbitProdStabilizerEquivGroup G w).symm g).1 : X) = g • w := by
  simp [orbitProdStabilizerEquivGroup, Subgroup.groupEquivQuotientProdSubgroup,
    orbitEquivQuotientStabilizer]

/-- Uniform group transformations induce the uniform law on distinct orbit
worlds, regardless of stabilizer multiplicity. -/
theorem uniform_group_orbit (w : X) (f : X → ℝ) :
    (∑ g : G, f (g • w)) / (Fintype.card G : ℝ) =
      (∑ y : orbit G w, f y) / (Fintype.card (orbit G w) : ℝ) := by
  classical
  have he : (∑ g : G, f (g • w)) =
      ∑ y : orbit G w × stabilizer G w, f y.1 := by
    apply Fintype.sum_equiv (orbitProdStabilizerEquivGroup G w).symm
    intro g
    rw [quotient_fst]
  rw [he, Fintype.sum_prod_type]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]
  have hc := card_orbit_mul_card_stabilizer_eq_card_group G w
  have hcr : (Fintype.card G : ℝ) =
      (Fintype.card (orbit G w) : ℝ) * (Fintype.card (stabilizer G w) : ℝ) := by
    exact_mod_cast hc.symm
  have hs : (Fintype.card (stabilizer G w) : ℝ) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  rw [hcr]
  field_simp

#print axioms uniform_group_orbit
end OrbitUniform
