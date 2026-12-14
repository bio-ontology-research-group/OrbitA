import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Conditional SGD bridge for the TsQ9 discussion

Real, finite-dimensional algebra. `sq` is the squared Euclidean norm.
The descent-model premise below is the usual smoothness upper bound at an SGD
step. No assumption that the deployed Adam/ReLU training satisfies it is made.
Finite-M estimator premises must be discharged separately; see the coverage note.
-/

open scoped BigOperators

namespace OrbitSGD

variable {D Ω : Type*} [Fintype D] [Fintype Ω]

noncomputable def sq (v : D → ℝ) : ℝ := ∑ d, v d ^ 2
noncomputable def dot (v w : D → ℝ) : ℝ := ∑ d, v d * w d
noncomputable def avg (p : Ω → ℝ) (f : Ω → ℝ) : ℝ := ∑ o, p o * f o
noncomputable def mean (p : Ω → ℝ) (g : Ω → D → ℝ) : D → ℝ :=
  fun d => avg p (fun o => g o d)
noncomputable def variance (p : Ω → ℝ) (g : Ω → D → ℝ) : ℝ :=
  avg p (fun o => sq (fun d => g o d - mean p g d))

theorem sq_nonneg (v : D → ℝ) : 0 ≤ sq v :=
  Finset.sum_nonneg (fun d _ => _root_.sq_nonneg (v d))

theorem avg_mono {p : Ω → ℝ} (hp : ∀ o, 0 ≤ p o) {f h : Ω → ℝ}
    (hfh : ∀ o, f o ≤ h o) : avg p f ≤ avg p h :=
  Finset.sum_le_sum (fun o _ => mul_le_mul_of_nonneg_left (hfh o) (hp o))

theorem avg_const (p : Ω → ℝ) (hn : ∑ o, p o = 1) (c : ℝ) :
    avg p (fun _ => c) = c := by
  simp [avg, ← Finset.sum_mul, hn]

theorem avg_add (p : Ω → ℝ) (f h : Ω → ℝ) :
    avg p (fun o => f o + h o) = avg p f + avg p h := by
  simp [avg, mul_add, Finset.sum_add_distrib]

theorem avg_sub (p : Ω → ℝ) (f h : Ω → ℝ) :
    avg p (fun o => f o - h o) = avg p f - avg p h := by
  simp [avg, mul_sub, Finset.sum_sub_distrib]

theorem avg_mul (p : Ω → ℝ) (c : ℝ) (f : Ω → ℝ) :
    avg p (fun o => c * f o) = c * avg p f := by
  simp only [avg, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro o _
  ring

theorem avg_sum {J : Type*} [Fintype J] (p : Ω → ℝ) (f : J → Ω → ℝ) :
    avg p (fun o => ∑ j, f j o) = ∑ j, avg p (f j) := by
  simp only [avg, Finset.mul_sum]
  exact Finset.sum_comm

theorem avg_dot (p : Ω → ℝ) (a : D → ℝ) (g : Ω → D → ℝ) :
    avg p (fun o => dot a (g o)) = dot a (mean p g) := by
  simp only [avg, dot, mean, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro d _
  apply Finset.sum_congr rfl
  intro o _
  ring

theorem sq_sub (u v : D → ℝ) :
    sq (fun d => u d - v d) = sq u - 2 * dot u v + sq v := by
  simp only [sq, dot, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro d _
  ring

theorem dot_self (v : D → ℝ) : dot v v = sq v := by
  simp [dot, sq, pow_two]

theorem second_moment (p : Ω → ℝ) (hn : ∑ o, p o = 1)
    (g : Ω → D → ℝ) :
    avg p (fun o => sq (g o)) = sq (mean p g) + variance p g := by
  have hdot : avg p (fun o => dot (g o) (mean p g)) = sq (mean p g) := by
    have heq : (fun o => dot (g o) (mean p g)) =
        (fun o => dot (mean p g) (g o)) := by
      funext o
      simp [dot, mul_comm]
    rw [heq, avg_dot, dot_self]
  unfold variance
  simp_rw [sq_sub]
  rw [avg_add, avg_sub, avg_mul, hdot, avg_const p hn]
  ring

/-- Exact cancellation used in the biased-SGD descent proof. -/
theorem bias_identity (a m : D → ℝ) :
    -dot a m + sq m / 2 = -sq a / 2 + sq (fun d => m d - a d) / 2 := by
  rw [sq_sub]
  have : dot m a = dot a m := by simp [dot, mul_comm]
  rw [this]
  ring

/-- One stochastic SGD step. The premise is a pointwise quadratic upper model
of the objective, evaluated at `theta - eta * g o`. The conclusion keeps the
actual squared bias and variance, without assuming unbiasedness. -/
theorem expected_descent
    (p : Ω → ℝ) (hp : ∀ o, 0 ≤ p o) (hn : ∑ o, p o = 1)
    (g : Ω → D → ℝ) (a : D → ℝ) (f : ℝ) (next : Ω → ℝ)
    (L eta : ℝ) (heta : 0 ≤ eta) (hstep : L * eta ≤ 1)
    (hmodel : ∀ o, next o ≤ f - eta * dot a (g o) +
      (L * eta ^ 2 / 2) * sq (g o)) :
    avg p next ≤ f - eta / 2 * sq a +
      eta / 2 * sq (fun d => mean p g d - a d) +
      L * eta ^ 2 / 2 * variance p g := by
  have h := avg_mono hp hmodel
  rw [avg_add, avg_sub, avg_const p hn, avg_mul, avg_dot, avg_mul,
    second_moment p hn] at h
  have hc : L * eta ^ 2 / 2 ≤ eta / 2 := by nlinarith
  have hm := mul_le_mul_of_nonneg_right hc (sq_nonneg (mean p g))
  have hi := bias_identity a (mean p g)
  nlinarith

/-- Telescoping over expected objective values. `grad2`, `bias2`, `var` are
unconditional expected squared gradients, squared conditional biases and
conditional variances. The only stochastic input is the per-step descent
inequality, supplied by `expected_descent` and averaging over the current state. -/
theorem telescope
    (T : ℕ) (f grad2 bias2 var : ℕ → ℝ) (L eta lower : ℝ)
    (hlower : lower ≤ f T)
    (hdescent : ∀ t < T, f (t + 1) ≤ f t - eta / 2 * grad2 t +
      eta / 2 * bias2 t + L * eta ^ 2 / 2 * var t) :
    (eta / 2) * (∑ t ∈ Finset.range T, grad2 t) ≤
      f 0 - lower + (eta / 2) * (∑ t ∈ Finset.range T, bias2 t) +
      (L * eta ^ 2 / 2) * (∑ t ∈ Finset.range T, var t) := by
  have hsum : f T ≤ f 0 - (eta / 2) * (∑ t ∈ Finset.range T, grad2 t) +
      (eta / 2) * (∑ t ∈ Finset.range T, bias2 t) +
      (L * eta ^ 2 / 2) * (∑ t ∈ Finset.range T, var t) := by
    have aux : ∀ n ≤ T, f n ≤ f 0 -
        (eta / 2) * (∑ t ∈ Finset.range n, grad2 t) +
        (eta / 2) * (∑ t ∈ Finset.range n, bias2 t) +
        (L * eta ^ 2 / 2) * (∑ t ∈ Finset.range n, var t) := by
      intro n
      induction n with
      | zero => simp
      | succ n ih =>
        intro hn
        have hprev := ih (by omega)
        have hnext := hdescent n (by omega)
        simp only [Finset.sum_range_succ]
        linarith
    exact aux T le_rfl
  linarith

/-- The displayed bound in the discussion, with an explicitly assumed
uniform estimator variance bound V0 + C/M and squared-bias bound B2. -/
theorem finite_M_stationarity
    (T M : ℕ) (hT : 0 < T) (f grad2 bias2 var : ℕ → ℝ)
    (L eta lower B2 V0 C : ℝ) (hL : 0 ≤ L) (heta : 0 < eta)
    (hlower : lower ≤ f T)
    (hdescent : ∀ t < T, f (t + 1) ≤ f t - eta / 2 * grad2 t +
      eta / 2 * bias2 t + L * eta ^ 2 / 2 * var t)
    (hbias : ∀ t < T, bias2 t ≤ B2)
    (hvar : ∀ t < T, var t ≤ V0 + C / (M : ℝ)) :
    (∑ t ∈ Finset.range T, grad2 t) / (T : ℝ) ≤
      2 * (f 0 - lower) / (eta * (T : ℝ)) + B2 + L * eta * (V0 + C / (M : ℝ)) := by
  have ht : (0 : ℝ) < T := by exact_mod_cast hT
  have hb : (∑ t ∈ Finset.range T, bias2 t) ≤ (T : ℝ) * B2 := by
    calc _ ≤ ∑ _t ∈ Finset.range T, B2 :=
        Finset.sum_le_sum (fun t ht => hbias t (Finset.mem_range.mp ht))
      _ = _ := by simp
  have hv : (∑ t ∈ Finset.range T, var t) ≤ (T : ℝ) * (V0 + C / (M : ℝ)) := by
    calc _ ≤ ∑ _t ∈ Finset.range T, (V0 + C / (M : ℝ)) :=
        Finset.sum_le_sum (fun t ht => hvar t (Finset.mem_range.mp ht))
      _ = _ := by simp; ring
  have h := telescope T f grad2 bias2 var L eta lower hlower hdescent
  have hb' := mul_le_mul_of_nonneg_left hb (by positivity : 0 ≤ eta / 2)
  have hv' := mul_le_mul_of_nonneg_left hv (by positivity : 0 ≤ L * eta ^ 2 / 2)
  apply (div_le_iff₀ ht).2
  have he : eta ≠ 0 := ne_of_gt heta
  have ht' : (T : ℝ) ≠ 0 := ne_of_gt ht
  have hid : (2 * (f 0 - lower) / (eta * (T : ℝ)) + B2 +
      L * eta * (V0 + C / (M : ℝ))) * (T : ℝ) =
      2 * (f 0 - lower) / eta + (T : ℝ) * B2 +
      L * eta * ((T : ℝ) * (V0 + C / (M : ℝ))) := by field_simp
  rw [hid]
  apply (mul_le_mul_iff_right₀ heta).mp
  have hdiv : eta * (2 * (f 0 - lower) / eta) = 2 * (f 0 - lower) := by
    field_simp
  nlinarith

/-- One-step bound with uniform squared-bias and variance bounds. -/
theorem expected_descent_bounded
    (p : Ω → ℝ) (hp : ∀ o, 0 ≤ p o) (hn : ∑ o, p o = 1)
    (g : Ω → D → ℝ) (a : D → ℝ) (f : ℝ) (next : Ω → ℝ)
    (L eta B2 V : ℝ) (hL : 0 ≤ L) (heta : 0 ≤ eta) (hstep : L * eta ≤ 1)
    (hmodel : ∀ o, next o ≤ f - eta * dot a (g o) +
      (L * eta ^ 2 / 2) * sq (g o))
    (hbias : sq (fun d => mean p g d - a d) ≤ B2)
    (hvar : variance p g ≤ V) :
    avg p next ≤ f - eta / 2 * sq a + eta / 2 * B2 + L * eta ^ 2 / 2 * V := by
  have h := expected_descent p hp hn g a f next L eta heta hstep hmodel
  have hb := mul_le_mul_of_nonneg_left hbias (by positivity : 0 ≤ eta / 2)
  have hv := mul_le_mul_of_nonneg_left hvar (by positivity : 0 ≤ L * eta ^ 2 / 2)
  linarith

/-- A finite stochastic-process formulation. `w t` is the distribution of the
current state; `p t s` is the conditional gradient-sampling distribution.
`hflow` is the law of total expectation for the next objective value. The
quadratic upper model is imposed for each sampled SGD step. Thus the theorem
does not assume the expected-descent conclusion it is meant to establish.

The bias/variance bounds are estimator hypotheses, not claims about OrbitA's
Python implementation. `a` represents the true gradient; its identification
with a derivative is captured by the supplied objective upper model.
-/
theorem finite_process_stationarity
    {S : Type*} [Fintype S]
    (T M : ℕ) (hT : 0 < T)
    (w : ℕ → S → ℝ) (hw : ∀ t s, 0 ≤ w t s) (hwn : ∀ t, ∑ s, w t s = 1)
    (p : ℕ → S → Ω → ℝ) (hp : ∀ t s o, 0 ≤ p t s o)
    (hpn : ∀ t s, ∑ o, p t s o = 1)
    (g : ℕ → S → Ω → D → ℝ) (a : ℕ → S → D → ℝ)
    (value : ℕ → S → ℝ) (next : ℕ → S → Ω → ℝ)
    (L eta lower B2 V0 C : ℝ) (hL : 0 ≤ L) (heta : 0 < eta)
    (hstep : L * eta ≤ 1)
    (hlower : lower ≤ avg (w T) (value T))
    (hflow : ∀ t < T, avg (w (t + 1)) (value (t + 1)) =
      avg (w t) (fun s => avg (p t s) (next t s)))
    (hmodel : ∀ t < T, ∀ s o, next t s o ≤ value t s -
      eta * dot (a t s) (g t s o) + L * eta ^ 2 / 2 * sq (g t s o))
    (hbias : ∀ t < T, ∀ s, sq (fun d => mean (p t s) (g t s) d - a t s d) ≤ B2)
    (hvar : ∀ t < T, ∀ s, variance (p t s) (g t s) ≤ V0 + C / (M : ℝ)) :
    (∑ t ∈ Finset.range T, avg (w t) (fun s => sq (a t s))) / (T : ℝ) ≤
      2 * (avg (w 0) (value 0) - lower) / (eta * (T : ℝ)) +
      B2 + L * eta * (V0 + C / (M : ℝ)) := by
  apply finite_M_stationarity T M hT
    (fun t => avg (w t) (value t))
    (fun t => avg (w t) (fun s => sq (a t s)))
    (fun _ => B2) (fun _ => V0 + C / (M : ℝ))
    L eta lower B2 V0 C hL heta hlower
  · intro t ht
    rw [hflow t ht]
    have hlocal : ∀ s, avg (p t s) (next t s) ≤ value t s -
        eta / 2 * sq (a t s) + eta / 2 * B2 +
        L * eta ^ 2 / 2 * (V0 + C / (M : ℝ)) := by
      intro s
      exact expected_descent_bounded (p t s) (hp t s) (hpn t s)
        (g t s) (a t s) (value t s) (next t s) L eta B2
        (V0 + C / (M : ℝ)) hL (le_of_lt heta) hstep
        (hmodel t ht s) (hbias t ht s) (hvar t ht s)
    have h := avg_mono (hw t) hlocal
    rw [avg_add, avg_add, avg_sub, avg_mul,
      avg_const (w t) (hwn t), avg_const (w t) (hwn t)] at h
    exact h
  · intro _ _; exact le_rfl
  · intro _ _; exact le_rfl

#print axioms expected_descent
#print axioms telescope
#print axioms finite_M_stationarity
#print axioms finite_process_stationarity

end OrbitSGD
