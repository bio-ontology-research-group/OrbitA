import OrbitIID
import Mathlib.Data.Fin.Tuple.Basic

/-! Fixed-anchor versus symmetrized law. All tuple positions are explicit. -/
open scoped BigOperators
namespace OrbitAnchor
open OrbitSGD OrbitFiniteM OrbitIID

variable {X : Type} [Fintype X]

noncomputable def pmass {M : ℕ} (p : X → ℝ) (x : Fin M → X) : ℝ := ∏ i, p (x i)
noncomputable def psum {M : ℕ} (f : X → ℝ) (x : Fin M → X) : ℝ := ∑ i, f (x i)

def tuplePerm {M : ℕ} (e : Equiv.Perm (Fin M)) : (Fin M → X) ≃ (Fin M → X) where
  toFun x i := x (e i)
  invFun x i := x (e.symm i)
  left_inv x := by funext i; simp
  right_inv x := by funext i; simp

theorem pmass_perm {M : ℕ} (p : X → ℝ) (e : Equiv.Perm (Fin M)) (x : Fin M → X) :
    pmass p (tuplePerm e x) = pmass p x := by
  exact Equiv.prod_comp e (fun i => p (x i))

theorem psum_perm {M : ℕ} (f : X → ℝ) (e : Equiv.Perm (Fin M)) (x : Fin M → X) :
    psum f (tuplePerm e x) = psum f x := by
  exact Equiv.sum_comp e (fun i => f (x i))

theorem anchor_position {M : ℕ} (p z : X → ℝ) (F : (Fin M → X) → ℝ)
    (hF : ∀ e x, F (tuplePerm e x) = F x) (i j : Fin M) :
    avg (pmass p) (fun x => z (x i) * F x) =
      avg (pmass p) (fun x => z (x j) * F x) := by
  classical
  apply Fintype.sum_equiv (tuplePerm (Equiv.swap i j))
  intro x
  dsimp only
  rw [pmass_perm, hF]
  simp [tuplePerm]

/-- Replacing a fixed anchor by a uniformly randomized anchor does not change
the expectation of a symmetric statistic. This is an equality of expectations,
not an assertion that the unsymmetrized tuple laws themselves are equal. -/
theorem anchor_tilt {M : ℕ} (p z : X → ℝ) (F : (Fin M → X) → ℝ)
    (hF : ∀ e x, F (tuplePerm e x) = F x) (i : Fin M) :
    avg (fun x => pmass p x * z (x i)) F =
      avg (tilted (pmass p) (psum z) (M : ℝ)) F := by
  have hm : (M : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt (Nat.zero_lt_of_lt i.isLt))
  have hex : avg (tilted (pmass p) (psum z) (M : ℝ)) F =
      (∑ j : Fin M, avg (pmass p) (fun x => z (x j) * F x)) / (M : ℝ) := by
    simp only [avg, tilted, psum, Finset.sum_div, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro x _
    ring
  rw [hex]
  have hj : ∀ j : Fin M, avg (pmass p) (fun x => z (x j) * F x) =
      avg (pmass p) (fun x => z (x i) * F x) := fun j => anchor_position p z F hF j i
  simp_rw [hj]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [mul_div_cancel_left₀ _ hm]
  simp only [avg]
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- Equivalence to the recursive iid tuples, preserving all existing proofs. -/
def sampleEquiv (X : Type) : (M : ℕ) → Samples X M ≃ (Fin M → X)
  | 0 => {
      toFun := fun _ i => Fin.elim0 i
      invFun := fun _ => ()
      left_inv := fun x => by cases x; rfl
      right_inv := fun x => by funext i; exact Fin.elim0 i }
  | n + 1 => (Equiv.prodCongr (Equiv.refl X) (sampleEquiv X n)).trans
      (Fin.consEquiv (fun _ => X))

theorem mass_equiv (p : X → ℝ) (M : ℕ) (x : Samples X M) :
    pmass p (sampleEquiv X M x) = mass p M x := by
  induction M with
  | zero => simp [pmass, mass]
  | succ n ih =>
    simp [pmass, sampleEquiv, Fin.prod_univ_succ, mass] at *
    exact congrArg (fun v => p x.1 * v) (ih x.2)

theorem sum_equiv (f : X → ℝ) (M : ℕ) (x : Samples X M) :
    psum f (sampleEquiv X M x) = total f M x := by
  induction M with
  | zero => simp [psum, total]
  | succ n ih =>
    simp [psum, sampleEquiv, Fin.sum_univ_succ, total] at *
    exact congrArg (fun v => f x.1 + v) (ih x.2)

theorem tilted_transfer (p z : X → ℝ) (M : ℕ) (F : (Fin M → X) → ℝ) :
    avg (tilted (pmass p) (psum z) (M : ℝ)) F =
      avg (tilted (mass p M) (total z M) (M : ℝ))
        (fun x => F (sampleEquiv X M x)) := by
  symm
  apply Fintype.sum_equiv (sampleEquiv X M)
  intro x
  simp [tilted, mass_equiv, sum_equiv]

/-- Centered mean and variance rate for the fixed-anchor law itself. Under
normalization of p and E_p[z]=1, its first coordinate has law p*z, and the other
coordinates have law p. For orbit sampling p is uniform and p*z is the model's
conditional belief on that orbit. -/
theorem fixed_anchor_score
    (p z s : X → ℝ) (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hzmean : avg p z = 1) (mu : ℝ) (hmu : avg p (fun x => z x * s x) = mu)
    (M : ℕ) (i : Fin M) (zmin zmax : ℝ) (hzmin : 0 < zmin)
    (hzlo : ∀ x, zmin ≤ z x) (hzhi : ∀ x, z x ≤ zmax) :
    let P := fun x => pmass p x * z (x i)
    let H := fun x => psum (fun y => z y * s y) x / psum z x
    (∑ x, P x = 1) ∧ avg P (fun x => H x - mu) = 0 ∧
    avg P (fun x => (H x - mu) ^ 2) ≤
      (zmax / zmin) / (M : ℝ) * avg p (fun x => z x * (s x - mu) ^ 2) := by
  dsimp only
  have hM : 0 < M := Nat.zero_lt_of_lt i.isLt
  have h := iid_orbit_score p z s hp hp0 hzmean mu hmu M hM zmin zmax hzmin hzlo hzhi
  have hs : ∀ (e : Equiv.Perm (Fin M)) (x : Fin M → X), psum (fun y => z y * s y) (tuplePerm e x) /
      psum z (tuplePerm e x) = psum (fun y => z y * s y) x / psum z x := by
    intro e x; rw [psum_perm, psum_perm]
  refine ⟨?_, ?_, ?_⟩
  · have hconst := anchor_tilt p z (fun _ => 1) (fun _ _ => rfl) i
    rw [tilted_transfer] at hconst
    simpa [avg] using hconst.trans (by simpa [avg] using h.1)
  · rw [anchor_tilt p z _ (fun e x => by rw [hs]), tilted_transfer]
    simpa only [sum_equiv] using h.2.1
  · rw [anchor_tilt p z _ (fun e x => by rw [hs]), tilted_transfer]
    simpa only [sum_equiv] using h.2.2

#print axioms anchor_tilt
#print axioms fixed_anchor_score
end OrbitAnchor
