/-
  Rao–Blackwell for the orbit-averaged score estimator (finite, exact over ℚ).

  Orbit-averaging the REINFORCE/RLOO score over the reward's symmetry group is a
  Rao–Blackwellization: it keeps the estimator unbiased and does not increase its variance.
  The variance it removes is exactly the WITHIN-ORBIT variance of the reward-weighted score:
  large under a diffuse belief over a large orbit, near zero once the belief has settled or on
  orbits the reward rejects. Both estimators are unbiased; the vanilla one is noise-dominated,
  not misdirected, and these results concern the exact orbit average, not the self-normalized
  M-sample estimate the released training code deploys (biased at finite M).

  Setting: worlds `X`, finite group `G` acting on `X`, strictly-positive belief `q : X → ℚ`,
  score `s : X → ℚ`, reward `r : X → ℚ` that is `G`-invariant. Estimators (world `w ~ q`):
    vanilla     V(w) = r(w)·s(w)
    orbit (RB)  O(w) = r(w)·s̄(w),  s̄(w) = (Σ_{orbit} q·s)/(Σ_{orbit} q)  =  E[s | orbit].

  The development is self-contained: it reuses only standard group-action lemmas from Mathlib.
-/
import Mathlib.GroupTheory.GroupAction.Quotient
import Mathlib.Algebra.Field.Rat
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators
open MulAction

namespace OrbitRB

set_option linter.unusedSectionVars false

variable {G X : Type*} [Group G] [Fintype G] [MulAction G X] [Fintype X] [DecidableEq X]
  [Fintype (orbitRel.Quotient G X)]

noncomputable local instance instFintypeOrbit (x : X) : Fintype (orbit G x) :=
  Set.Finite.fintype (Set.toFinite _)

/-- The reward is `G`-invariant: constant along the action (hence on orbits). -/
def IsInvariant (r : X → ℚ) : Prop := ∀ (g : G) (x : X), r (g • x) = r x

/-- A `G`-invariant function is constant on each orbit. -/
theorem const_on_orbit {r : X → ℚ} (hr : IsInvariant (G := G) r)
    (ω : orbitRel.Quotient G X) (y : orbit G ω.out) : r (y : X) = r ω.out := by
  obtain ⟨g, hg⟩ := mem_orbit_iff.mp y.2
  rw [← hg]; exact hr g ω.out

/-- General orbit regrouping (from the reference development): a flat sum over `X` splits into
    a sum over orbits of a sum over the orbit's elements. Works for ANY `F : X → ℚ`. -/
theorem sum_regroup (F : X → ℚ) :
    ∑ x : X, F x = ∑ ω : orbitRel.Quotient G X, ∑ y : orbit G ω.out, F (y : X) := by
  rw [Fintype.sum_equiv (selfEquivSigmaOrbits G X) F (fun p => F ((p.2 : X))) (fun _ => rfl)]
  rw [← Finset.univ_sigma_univ, Finset.sum_sigma]

/-- Orbit weight: total belief on the orbit of the class representative. -/
noncomputable def W (q : X → ℚ) (ω : orbitRel.Quotient G X) : ℚ :=
  ∑ y : orbit G ω.out, q (y : X)

/-- Belief-weighted score sum on the orbit. -/
noncomputable def Ssum (q s : X → ℚ) (ω : orbitRel.Quotient G X) : ℚ :=
  ∑ y : orbit G ω.out, q (y : X) * s (y : X)

variable (G) in
/-- Orbit-average score `s̄` = `E[s | orbit]`, evaluated via the class of `x`.
    `G` is explicit since `x : X` alone does not determine the acting group. -/
noncomputable def sbar (q s : X → ℚ) (x : X) : ℚ :=
  Ssum q s (Quotient.mk'' x : orbitRel.Quotient G X) /
    W q (Quotient.mk'' x : orbitRel.Quotient G X)

/-- Positivity of the belief on every world. -/
def Pos (q : X → ℚ) : Prop := ∀ x, 0 < q x

variable (q s : X → ℚ)

/-- The class of any element of an orbit is that orbit's class. -/
theorem mk_of_mem_orbit (ω : orbitRel.Quotient G X) (y : orbit G ω.out) :
    (Quotient.mk'' (y : X) : orbitRel.Quotient G X) = ω := by
  have h : (Quotient.mk'' (y : X) : orbitRel.Quotient G X) = Quotient.mk'' ω.out := by
    rw [Quotient.eq'', orbitRel_apply]; exact y.2
  rw [h]; exact Quotient.out_eq' ω

/-- Orbit-average simplifies on the orbit of a class representative. -/
theorem sbar_eq (ω : orbitRel.Quotient G X) (y : orbit G ω.out) :
    sbar G q s (y : X) = Ssum q s ω / W q ω := by
  unfold sbar; rw [mk_of_mem_orbit ω y]

/-- Orbit weight is strictly positive when the belief is. -/
theorem W_pos (hq : Pos q) (ω : orbitRel.Quotient G X) : 0 < W q ω := by
  have : Nonempty (orbit G ω.out) := ⟨⟨ω.out, mem_orbit_self ω.out⟩⟩
  exact Finset.sum_pos (fun y _ => hq _) Finset.univ_nonempty

/-- **Proposition 1 (unbiased).** The orbit-averaged estimator has the same mean as vanilla,
    namely the exact gradient `Σ_x q(x) r(x) s(x)`. -/
theorem unbiased {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q) :
    ∑ x : X, q x * (r x * sbar G q s x) = ∑ x : X, q x * (r x * s x) := by
  rw [sum_regroup (G := G) (fun x => q x * (r x * sbar G q s x)),
      sum_regroup (G := G) (fun x => q x * (r x * s x))]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  have hW : W q ω ≠ 0 := (W_pos q hq ω).ne'
  calc ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * sbar G q s (y:X))
      = ∑ y : orbit G ω.out, q (y:X) * (r ω.out * (Ssum q s ω / W q ω)) := by
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [sbar_eq q s ω y, const_on_orbit hr ω y]
    _ = (∑ y : orbit G ω.out, q (y:X)) * (r ω.out * (Ssum q s ω / W q ω)) := by
        rw [← Finset.sum_mul]
    _ = W q ω * (r ω.out * (Ssum q s ω / W q ω)) := rfl
    _ = r ω.out * Ssum q s ω := by field_simp
    _ = ∑ y : orbit G ω.out, q (y:X) * (r ω.out * s (y:X)) := by
        rw [Ssum, Finset.mul_sum]
        exact (Finset.sum_congr rfl (fun y _ => by ring)).symm
    _ = ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * s (y:X)) := by
        refine Finset.sum_congr rfl (fun y _ => ?_); rw [const_on_orbit hr ω y]

/-- **Proposition 2 (variance reduction).** The second moment of the orbit-averaged estimator
    does not exceed that of vanilla; the gap is the within-orbit variance (≥ 0). -/
theorem second_moment_le {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q) :
    ∑ x : X, q x * (r x * sbar G q s x) ^ 2 ≤ ∑ x : X, q x * (r x * s x) ^ 2 := by
  rw [sum_regroup (G := G) (fun x => q x * (r x * sbar G q s x) ^ 2),
      sum_regroup (G := G) (fun x => q x * (r x * s x) ^ 2)]
  refine Finset.sum_le_sum (fun ω _ => ?_)
  have hW : (0:ℚ) < W q ω := W_pos q hq ω
  have hWne : W q ω ≠ 0 := hW.ne'
  -- per-orbit second moments in closed form
  have hLHS : ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * sbar G q s (y:X)) ^ 2
            = r ω.out ^ 2 * (Ssum q s ω ^ 2 / W q ω) := by
    calc ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * sbar G q s (y:X)) ^ 2
        = ∑ y : orbit G ω.out, q (y:X) * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := by
          refine Finset.sum_congr rfl (fun y _ => ?_)
          rw [sbar_eq q s ω y, const_on_orbit hr ω y]
      _ = (∑ y : orbit G ω.out, q (y:X)) * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := by
          rw [← Finset.sum_mul]
      _ = W q ω * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := rfl
      _ = r ω.out ^ 2 * (Ssum q s ω ^ 2 / W q ω) := by field_simp
  have hRHS : ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * s (y:X)) ^ 2
            = r ω.out ^ 2 * (∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun y _ => ?_)
    rw [const_on_orbit hr ω y]; ring
  rw [hLHS, hRHS]
  -- reduce to Cauchy–Schwarz (Titu): Ssum² / W ≤ Σ q·s²
  have hcs : Ssum q s ω ^ 2 / W q ω ≤ ∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2 := by
    have h := Finset.sq_sum_div_le_sum_sq_div (Finset.univ : Finset (orbit G ω.out))
      (fun y => q (y:X) * s (y:X)) (g := fun y => q (y:X)) (fun y _ => hq _)
    calc Ssum q s ω ^ 2 / W q ω
        = (∑ y : orbit G ω.out, q (y:X) * s (y:X)) ^ 2 / (∑ y : orbit G ω.out, q (y:X)) := rfl
      _ ≤ ∑ y : orbit G ω.out, (q (y:X) * s (y:X)) ^ 2 / q (y:X) := h
      _ = ∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2 := by
          refine Finset.sum_congr rfl (fun y _ => ?_)
          have hqy : q (y:X) ≠ 0 := (hq (y:X)).ne'
          rw [mul_pow]; field_simp
  have hr2 : (0:ℚ) ≤ r ω.out ^ 2 := sq_nonneg _
  exact mul_le_mul_of_nonneg_left hcs hr2

/-- **Proposition 3 (closer to the exact gradient).** Since both estimators are unbiased with
    the same mean `μ`, and the orbit-averaged one has no larger second moment, its mean-squared
    error to the exact gradient is no larger: orbit-averaging moves the estimate toward `μ`. -/
theorem mse_le {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q) :
    (∑ x : X, q x * (r x * sbar G q s x) ^ 2) - (∑ x : X, q x * (r x * sbar G q s x)) ^ 2
      ≤ (∑ x : X, q x * (r x * s x) ^ 2) - (∑ x : X, q x * (r x * s x)) ^ 2 := by
  rw [unbiased q s hr hq]
  exact sub_le_sub_right (second_moment_le q s hr hq) _

/-- Per-orbit second moment of the ORBIT-AVERAGED estimator, in closed form. -/
theorem orbit_sm_bar {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q)
    (ω : orbitRel.Quotient G X) :
    ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * sbar G q s (y:X)) ^ 2
      = r ω.out ^ 2 * (Ssum q s ω ^ 2 / W q ω) := by
  calc ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * sbar G q s (y:X)) ^ 2
      = ∑ y : orbit G ω.out, q (y:X) * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := by
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [sbar_eq q s ω y, const_on_orbit hr ω y]
    _ = (∑ y : orbit G ω.out, q (y:X)) * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := by
        rw [← Finset.sum_mul]
    _ = W q ω * (r ω.out * (Ssum q s ω / W q ω)) ^ 2 := rfl
    _ = r ω.out ^ 2 * (Ssum q s ω ^ 2 / W q ω) := by
        have hWne : W q ω ≠ 0 := (W_pos q hq ω).ne'
        field_simp

/-- Per-orbit second moment of the VANILLA estimator, in closed form. -/
theorem orbit_sm {r : X → ℚ} (hr : IsInvariant (G := G) r) (ω : orbitRel.Quotient G X) :
    ∑ y : orbit G ω.out, q (y:X) * (r (y:X) * s (y:X)) ^ 2
      = r ω.out ^ 2 * (∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun y _ => ?_)
  rw [const_on_orbit hr ω y]; ring

/-- **Proposition 2, exact form.** The second-moment reduction is EXACTLY the `r²`-weighted
    within-orbit spread `Σ q·s² − Ssum²/W` (= belief-weighted within-orbit variance of the score),
    summed over orbits — not merely `≥ 0`. This is the equality the paper asserts. -/
theorem second_moment_gap_eq {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q) :
    (∑ x : X, q x * (r x * s x) ^ 2) - (∑ x : X, q x * (r x * sbar G q s x) ^ 2)
      = ∑ ω : orbitRel.Quotient G X,
          r ω.out ^ 2 * ((∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2) - Ssum q s ω ^ 2 / W q ω) := by
  rw [sum_regroup (G := G) (fun x => q x * (r x * s x) ^ 2),
      sum_regroup (G := G) (fun x => q x * (r x * sbar G q s x) ^ 2),
      ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  rw [orbit_sm q s hr ω, orbit_sm_bar q s hr hq ω]; ring

/-- **Variance-gap equality.** `Var[V] − Var[O]` equals exactly the `r²`-weighted within-orbit
    variance (same means by `unbiased`, so the gap is purely the second-moment gap). -/
theorem var_gap_eq {r : X → ℚ} (hr : IsInvariant (G := G) r) (hq : Pos q) :
    ((∑ x : X, q x * (r x * s x) ^ 2) - (∑ x : X, q x * (r x * s x)) ^ 2)
      - ((∑ x : X, q x * (r x * sbar G q s x) ^ 2) - (∑ x : X, q x * (r x * sbar G q s x)) ^ 2)
      = ∑ ω : orbitRel.Quotient G X,
          r ω.out ^ 2 * ((∑ y : orbit G ω.out, q (y:X) * s (y:X) ^ 2) - Ssum q s ω ^ 2 / W q ω) := by
  rw [unbiased q s hr hq, sub_sub_sub_cancel_right]
  exact second_moment_gap_eq q s hr hq

-- Trust check: only standard axioms, no sorryAx.
#print axioms unbiased
#print axioms second_moment_le
#print axioms mse_le
#print axioms second_moment_gap_eq
#print axioms var_gap_eq

end OrbitRB
