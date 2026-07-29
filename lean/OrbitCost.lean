import OrbitRB
import Mathlib.Data.Finset.Card

/-!
# Reward-evaluation cost of orbit-averaging is independent of M

The program `φ` (equivalently the reward `r = 1[φ = y]`) is the expensive symbolic component; group
relabelings `g • w` and score evaluations are cheap. The orbit-averaged estimator over `K` sampled
worlds, each expanded by `M` relabelings, touches the worlds `{w^k} ∪ {g^k_i • w^k}`. Because every
relabeling stays in its world's orbit and the reward is `G`-invariant (constant on orbits), a
memoized evaluator keyed on the orbit class calls `φ` exactly once per distinct class among the `K`
worlds — **independent of `M`**. So the reward-evaluation cost is `≤ K`, with no dependence on `M`,
whereas a naive implementation would make `M · K` calls.

This file proves only the call-count bound: the reward-evaluation cost is `≤ K` and independent of
`M`. It says nothing about the SIZE of the variance reduction; that quantity (exactly the r²-weighted
within-orbit variance of the score) is proved separately in `OrbitRB.lean` (`var_gap_eq`), and how the
reduction compares to spending the same budget on more sampled worlds is not bounded anywhere.
-/

open scoped BigOperators
open MulAction

namespace OrbitCost

variable {G X : Type*} [Group G] [MulAction G X] [Fintype X] [DecidableEq X]
  [DecidableEq (orbitRel.Quotient G X)]

/-- A relabeling never changes the orbit class: `g • x` and `x` are in the same orbit. -/
theorem class_relabel (g : G) (x : X) :
    (Quotient.mk'' (g • x) : orbitRel.Quotient G X) = Quotient.mk'' x := by
  rw [Quotient.eq'']
  exact ⟨g, rfl⟩

/-- Memoization soundness: a `G`-invariant reward takes one value per orbit class. -/
theorem reward_const_on_class {r : X → ℚ} (hr : OrbitRB.IsInvariant (G := G) r) {x y : X}
    (h : (Quotient.mk'' x : orbitRel.Quotient G X) = Quotient.mk'' y) : r x = r y := by
  rw [Quotient.eq''] at h
  obtain ⟨g, hg⟩ := h
  rw [← hg]; exact hr g y

/-- Reward-evaluation cost of touching a set `S` of worlds: the number of DISTINCT orbit classes in
`S` (φ is called once per class, sound because the reward is `G`-invariant). -/
noncomputable def rewardEvalCost (S : Finset X) : ℕ :=
  (S.image (fun x => (Quotient.mk'' x : orbitRel.Quotient G X))).card

/-- Worlds the orbit estimator touches: `K` sampled worlds, each with its `M` relabelings applied. -/
noncomputable def touchedWorlds {K M : ℕ} (w : Fin K → X) (g : Fin K → Fin M → G) : Finset X :=
  Finset.univ.biUnion (fun k => insert (w k) (Finset.image (fun i => g k i • w k) Finset.univ))

/-- The orbit classes touched are exactly the `K` sampled worlds' classes — no dependence on `M`,
because every relabeling shares its world's class (`class_relabel`). -/
theorem touched_classes {K M : ℕ} (w : Fin K → X) (g : Fin K → Fin M → G) :
    (touchedWorlds w g).image (fun x => (Quotient.mk'' x : orbitRel.Quotient G X))
      = Finset.univ.image (fun k => (Quotient.mk'' (w k) : orbitRel.Quotient G X)) := by
  ext c
  simp only [touchedWorlds, Finset.mem_image, Finset.mem_biUnion, Finset.mem_univ, true_and,
    Finset.mem_insert]
  constructor
  · rintro ⟨z, ⟨k, hz⟩, rfl⟩
    rcases hz with hz | ⟨i, _, rfl⟩
    · exact ⟨k, by rw [hz]⟩
    · exact ⟨k, (class_relabel (g k i) (w k)).symm⟩
  · rintro ⟨k, rfl⟩
    exact ⟨w k, ⟨k, Or.inl rfl⟩, rfl⟩

/-- **Reward-evaluation cost is independent of `M`.** However many relabelings `M` the estimator
averages, the cost equals the number of distinct orbit classes among the `K` sampled worlds. -/
theorem rewardEvalCost_indep_M {K M : ℕ} (w : Fin K → X) (g : Fin K → Fin M → G) :
    rewardEvalCost (G := G) (touchedWorlds w g)
      = (Finset.univ.image (fun k => (Quotient.mk'' (w k) : orbitRel.Quotient G X))).card := by
  unfold rewardEvalCost; rw [touched_classes]

/-- Consequently the cost is at most `K` and does not depend on `M` (contrast the naive `M · K`). -/
theorem rewardEvalCost_le_K {K M : ℕ} (w : Fin K → X) (g : Fin K → Fin M → G) :
    rewardEvalCost (G := G) (touchedWorlds w g) ≤ K := by
  rw [rewardEvalCost_indep_M]
  calc (Finset.univ.image (fun k => (Quotient.mk'' (w k) : orbitRel.Quotient G X))).card
      ≤ (Finset.univ : Finset (Fin K)).card := Finset.card_image_le
    _ = K := by simp

end OrbitCost

#print axioms OrbitCost.rewardEvalCost_le_K
#print axioms OrbitCost.rewardEvalCost_indep_M
