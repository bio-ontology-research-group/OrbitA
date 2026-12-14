import OrbitAnchor
open scoped BigOperators
namespace OrbitNLL
open OrbitSGD OrbitIID

/-! ### A. product-law iteration (pure algebra) -/
variable {X Y : Type} [Fintype X] [Fintype Y]

theorem avg_prod_iter (p : X → ℝ) (q : Y → ℝ) (F : X × Y → ℝ) :
    avg (fun x : X × Y => p x.1 * q x.2) F =
      avg p (fun a => avg q (fun b => F (a, b))) := by
  simp only [avg, Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]

theorem avg_prod_iter' (p : X → ℝ) (q : Y → ℝ) (F : X × Y → ℝ) :
    avg (fun x : X × Y => p x.1 * q x.2) F =
      avg q (fun b => avg p (fun a => F (a, b))) := by
  rw [avg_prod_iter]; simp only [avg, Finset.mul_sum]; rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro b _; apply Finset.sum_congr rfl; intro a _; ring

/-! ### B. Boolean patterns under a Bernoulli product law -/
noncomputable def bern (p : ℝ) : Bool → ℝ := fun b => if b then p else 1 - p
noncomputable def ind : Bool → ℝ := fun b => if b then 1 else 0
noncomputable def cnt (n : ℕ) : Samples Bool n → ℝ := total ind n   -- N as a real

theorem bern_sum (p : ℝ) : ∑ b, bern p b = 1 := by simp [bern, Fintype.sum_bool]
theorem cnt_nonneg (n : ℕ) : ∀ y, 0 ≤ cnt n y := by
  intro y; simpa using total_lower ind 0 (fun b => by cases b <;> simp [ind]) n y

/-- Code's coefficients; zero at N = 0 (clamped update) and N = K (zero advantages). -/
noncomputable def coef (K : ℕ) (N : ℝ) : Bool → ℝ := fun b =>
  if N = 0 ∨ N = (K : ℝ) then 0
  else if b then -((K : ℝ) - N) / (((K : ℝ) - 1) * N) else 1 / ((K : ℝ) - 1)

noncomputable def cK (K : ℕ) (p : ℝ) : ℝ :=
  (K : ℝ) / ((K : ℝ) - 1) * (1 - (1 - p) ^ (K - 1))


/-- Σ_i f(r_i) depends on the pattern only through N. -/
theorem total_bool (f : Bool → ℝ) (n : ℕ) :
    ∀ y, total f n y = f true * cnt n y + f false * ((n : ℝ) - cnt n y) := by
  induction n with
  | zero => intro y; simp [total, cnt]
  | succ n ih =>
    intro y
    change f y.1 + total f n y.2 = _
    rw [ih y.2]
    change _ = f true * (ind y.1 + cnt n y.2) +
      f false * (((n + 1 : ℕ) : ℝ) - (ind y.1 + cnt n y.2))
    cases y.1 <;> simp [ind] <;> push_cast <;> ring

/-- Exact conditional mean given the pattern, as a function of N only. -/
theorem condG_eq (K : ℕ) (hK : 2 ≤ K) (m : Bool → ℝ) (y : Samples Bool K) :
    total (fun b => coef K (cnt K y) b * m b) K y =
      -((m true - m false) / ((K : ℝ) - 1)) *
        (((K : ℝ) - cnt K y) - (K : ℝ) * (if cnt K y = 0 then 1 else 0)) := by
  rw [total_bool]
  have hK1 : (K : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ K := by exact_mod_cast hK
    linarith
  by_cases h0 : cnt K y = 0
  · simp [coef, h0]
  by_cases hKN : cnt K y = (K : ℝ)
  · have hk0 : (K : ℝ) ≠ 0 := by exact_mod_cast (by omega : K ≠ 0)
    simp [coef, hKN, hk0]
  · simp [coef, h0, hKN]
    field_simp [h0, hK1]
    <;> ring

theorem allzero_mean (p : ℝ) (n : ℕ) :
    avg (mass (bern p) n) (fun y => if cnt n y = 0 then (1 : ℝ) else 0) = (1 - p) ^ n := by
  induction n with
  | zero => simp [avg, Samples, mass, cnt, total]
  | succ n ih =>
    change avg (fun y : Bool × Samples Bool n => bern p y.1 * mass (bern p) n y.2)
      (fun y => if ind y.1 + cnt n y.2 = 0 then (1 : ℝ) else 0) = _
    have hsplit : ∀ y : Bool × Samples Bool n,
        (if ind y.1 + cnt n y.2 = 0 then (1 : ℝ) else 0) =
          (if y.1 then 0 else 1) * (if cnt n y.2 = 0 then 1 else 0) := by
      intro y; have := cnt_nonneg n y.2
      cases y.1
      · simp [ind]
      · simp [ind]; linarith
    simp_rw [hsplit]
    rw [avg_product (bern p) (fun b => if b then (0 : ℝ) else 1)
      (mass (bern p) n) (fun y => if cnt n y = 0 then 1 else 0), ih]
    simp [avg, bern, Fintype.sum_bool, pow_succ]; ring

/-- Pattern-level mean: no binomial coefficients, no division by p or 1-p. -/
theorem pattern_mean (K : ℕ) (hK : 2 ≤ K) (p : ℝ) (m : Bool → ℝ) :
    avg (mass (bern p) K) (fun y => total (fun b => coef K (cnt K y) b * m b) K y) =
      -(cK K p) * ((1 - p) * (m true - m false)) := by
  simp_rw [condG_eq K hK m]
  rw [avg_mul, avg_sub, avg_sub, avg_const _ (mass_normalized _ (bern_sum p) K),
    avg_mul, allzero_mean]
  have hc : avg (mass (bern p) K) (cnt K) = (K : ℝ) * p := by
    rw [cnt, total_mean _ _ (bern_sum p)]; simp [avg, bern, ind, Fintype.sum_bool]
  rw [hc]
  obtain ⟨n, rfl⟩ : ∃ n, K = n + 1 := ⟨K - 1, by omega⟩
  simp only [cK, Nat.add_sub_cancel]
  rw [pow_succ]
  ring


/-! ### C. K iid worlds: condition on the pattern, push forward to Bernoulli -/
variable {W : Type} [Fintype W]

noncomputable def pat (r : W → Bool) : (n : ℕ) → Samples W n → Samples Bool n
  | 0, _ => ()
  | n + 1, x => (r x.1, pat r n x.2)

noncomputable def lin (r : W → Bool) (c : Bool → ℝ) (h : W → ℝ) (n : ℕ) :
    Samples W n → ℝ := total (fun w => c (r w) * h w) n

/-- The deployed per-input, per-direction estimator (vanilla, or any per-world score h). -/
noncomputable def G (r : W → Bool) (h : W → ℝ) (K : ℕ) (x : Samples W K) : ℝ :=
  lin r (coef K (cnt K (pat r K x))) h K x

theorem lin_pat (r : W → Bool) (c m : Bool → ℝ) (n : ℕ) :
    ∀ x, lin r c (fun w => m (r w)) n x = total (fun b => c b * m b) n (pat r n x) := by
  induction n with
  | zero => intro x; rfl
  | succ n ih =>
    intro x
    change c (r x.1) * m (r x.1) + lin r c (fun w => m (r w)) n x.2 = _
    rw [ih]; rfl

/-- m b is a reward-conditional mean of h (unnormalised; valid even if P(r=b)=0). -/
def CondMean (q : W → ℝ) (r : W → Bool) (h : W → ℝ) (m : Bool → ℝ) : Prop :=
  ∀ b, avg q (fun w => if r w = b then h w else 0) =
       m b * avg q (fun w => if r w = b then 1 else 0)

theorem replace_one (q : W → ℝ) (r : W → Bool) (h : W → ℝ) (m : Bool → ℝ)
    (hm : CondMean q r h m) (ψ : Bool → ℝ) :
    avg q (fun w => ψ (r w) * h w) = avg q (fun w => ψ (r w) * m (r w)) := by
  have e1 : ∀ w, ψ (r w) * h w = ψ true * (if r w = true then h w else 0) +
      ψ false * (if r w = false then h w else 0) := by intro w; cases r w <;> simp
  have e2 : ∀ w, ψ (r w) * m (r w) = ψ true * (m true * (if r w = true then 1 else 0)) +
      ψ false * (m false * (if r w = false then 1 else 0)) := by intro w; cases r w <;> simp
  simp_rw [e1, e2]
  rw [avg_add, avg_add, avg_mul, avg_mul, avg_mul, avg_mul, avg_mul, avg_mul, hm true, hm false]

/-- Core: coefficients may depend on the WHOLE pattern; each world's score may still be
replaced by its reward-conditional mean. This is where iid-ness of worlds is consumed. -/
theorem replace_tuple (q : W → ℝ) (r : W → Bool) (h : W → ℝ) (m : Bool → ℝ)
    (hm : CondMean q r h m) (n : ℕ) :
    ∀ C : Samples Bool n → Bool → ℝ,
      avg (mass q n) (fun x => lin r (C (pat r n x)) h n x) =
      avg (mass q n) (fun x => lin r (C (pat r n x)) (fun w => m (r w)) n x) := by
  induction n with
  | zero => intro C; simp [avg, Samples, mass, lin, total]
  | succ n ih =>
    intro C
    change avg (fun x : W × Samples W n => q x.1 * mass q n x.2)
        (fun x => C (r x.1, pat r n x.2) (r x.1) * h x.1 +
          lin r (C (r x.1, pat r n x.2)) h n x.2) =
      avg (fun x : W × Samples W n => q x.1 * mass q n x.2)
        (fun x => C (r x.1, pat r n x.2) (r x.1) * m (r x.1) +
          lin r (C (r x.1, pat r n x.2)) (fun w => m (r w)) n x.2)
    rw [avg_add, avg_add]
    congr 1
    · rw [avg_prod_iter', avg_prod_iter']
      apply Finset.sum_congr rfl; intro y _; congr 1
      exact replace_one q r h m hm (fun b => C (b, pat r n y) b)
    · rw [avg_prod_iter, avg_prod_iter]
      apply Finset.sum_congr rfl; intro w _; congr 1
      exact ih (fun py => C (r w, py))

noncomputable def pr (q : W → ℝ) (r : W → Bool) : Bool → ℝ :=
  fun b => avg q (fun w => if r w = b then 1 else 0)

theorem push_one (q : W → ℝ) (r : W → Bool) (F : Bool → ℝ) :
    avg q (fun w => F (r w)) = avg (pr q r) F := by
  have e : ∀ w, F (r w) = F true * (if r w = true then 1 else 0) +
      F false * (if r w = false then 1 else 0) := by intro w; cases r w <;> simp
  simp_rw [e]; rw [avg_add, avg_mul, avg_mul]
  simp [avg, pr, Fintype.sum_bool]; ring

theorem push_tuple (q : W → ℝ) (r : W → Bool) (n : ℕ) :
    ∀ Ψ : Samples Bool n → ℝ,
      avg (mass q n) (fun x => Ψ (pat r n x)) = avg (mass (pr q r) n) Ψ := by
  induction n with
  | zero => intro Ψ; simp [avg, Samples, mass, pat]
  | succ n ih =>
    intro Ψ
    change avg (fun x : W × Samples W n => q x.1 * mass q n x.2)
        (fun x => Ψ (r x.1, pat r n x.2)) =
      avg (fun y : Bool × Samples Bool n => pr q r y.1 * mass (pr q r) n y.2) Ψ
    rw [avg_prod_iter, avg_prod_iter]
    have hin : ∀ w, avg (mass q n) (fun y => Ψ (r w, pat r n y)) =
        avg (mass (pr q r) n) (fun y' => Ψ (r w, y')) := fun w => ih (fun y' => Ψ (r w, y'))
    simp_rw [hin]
    exact push_one q r (fun b => avg (mass (pr q r) n) (fun y' => Ψ (b, y')))

theorem pr_eq_bern (q : W → ℝ) (hq : ∑ w, q w = 1) (r : W → Bool) :
    pr q r = bern (pr q r true) := by
  funext b; cases b
  · -- pr false = 1 - pr true: pointwise [r w = false] = 1 - [r w = true], then avg_sub/avg_const
    have he : (fun w => if r w = false then (1 : ℝ) else 0) =
        (fun w => 1 - (if r w = true then (1 : ℝ) else 0)) := by
      funext w; cases r w <;> simp
    change avg q (fun w => if r w = false then (1 : ℝ) else 0) = 1 - pr q r true
    rw [he, avg_sub, avg_const q hq]
    rfl
  · rfl

/-- MAIN: exact finite-K mean, any per-world score with reward-conditional means m. -/
theorem rloo_mean (K : ℕ) (hK : 2 ≤ K) (q : W → ℝ) (hq : ∑ w, q w = 1)
    (r : W → Bool) (h : W → ℝ) (m : Bool → ℝ) (hm : CondMean q r h m) :
    avg (mass q K) (G r h K) =
      -(cK K (pr q r true)) * ((1 - pr q r true) * (m true - m false)) := by
  unfold G
  rw [replace_tuple q r h m hm K (fun y => coef K (cnt K y))]
  simp_rw [lin_pat]
  rw [push_tuple q r K (fun y => total (fun b => coef K (cnt K y) b * m b) K y),
    pr_eq_bern q hq r]
  exact pattern_mean K hK _ m

/-- NLL form: with the score identity, (1-p)(m1-m0) = m1 = ∇log p in this direction. -/
theorem rloo_mean_nll (K : ℕ) (hK : 2 ≤ K) (q : W → ℝ) (hq : ∑ w, q w = 1)
    (r : W → Bool) (h : W → ℝ) (m : Bool → ℝ) (hm : CondMean q r h m)
    (hscore : avg q h = 0) :
    avg (mass q K) (G r h K) = cK K (pr q r true) * (-(m true)) := by
  rw [rloo_mean K hK q hq r h m hm]
  -- h w = (if r w = true then h w else 0) + (if r w = false then h w else 0)  ⇒
  -- 0 = m1 * p + m0 * (1 - p)   via hm, pr_eq_bern
  have hex : h = fun w => (if r w = true then h w else 0) +
      (if r w = false then h w else 0) := by
    funext w; cases r w <;> simp
  have hs := hscore
  rw [hex, avg_add, hm true, hm false] at hs
  change m true * pr q r true + m false * pr q r false = 0 at hs
  have hf := congrFun (pr_eq_bern q hq r) false
  change pr q r false = 1 - pr q r true at hf
  rw [hf] at hs
  have hi : (1 - pr q r true) * (m true - m false) = m true := by nlinarith
  rw [hi]; ring

/-! ### D. shared pool: Fubini + orbit-mean preservation -/
variable {P O : Type} [Fintype P] [Fintype O] [DecidableEq O]

noncomputable def GM (r : W → Bool) (H : W → P → ℝ) (K : ℕ) (z : Samples W K × P) : ℝ :=
  lin r (coef K (cnt K (pat r K z.1))) (fun w => H w z.2) K z.1

theorem lin_avg_pool (rho : P → ℝ) (r : W → Bool) (c : Bool → ℝ) (H : W → P → ℝ) (n : ℕ) :
    ∀ x, avg rho (fun ρ => lin r c (fun w => H w ρ) n x) =
         lin r c (fun w => avg rho (H w)) n x := by
  induction n with
  | zero => intro x; simp [lin, total, avg]
  | succ n ih =>
    intro x
    change avg rho (fun ρ => c (r x.1) * H x.1 ρ + lin r c (fun w => H w ρ) n x.2) = _
    rw [avg_add, avg_mul, ih]; rfl

/-- The shared pool is invisible to the mean: only product structure and linearity. -/
theorem GM_mean_eq (q : W → ℝ) (rho : P → ℝ) (r : W → Bool) (H : W → P → ℝ) (K : ℕ) :
    avg (fun z : Samples W K × P => mass q K z.1 * rho z.2) (GM r H K) =
      avg (mass q K) (G r (fun w => avg rho (H w)) K) := by
  rw [avg_prod_iter]
  apply Finset.sum_congr rfl; intro x _; congr 1
  exact lin_avg_pool rho r (coef K (cnt K (pat r K x))) H K x

def OrbitMeanPreserved (q : W → ℝ) (orb : W → O) (hbar s : W → ℝ) : Prop :=
  ∀ C, avg q (fun w => if orb w = C then hbar w else 0) =
       avg q (fun w => if orb w = C then s w else 0)

theorem condMean_of_orbit (q : W → ℝ) (orb : W → O) (rO : O → Bool) (hbar s : W → ℝ)
    (m : Bool → ℝ) (hpres : OrbitMeanPreserved q orb hbar s)
    (hms : CondMean q (fun w => rO (orb w)) s m) :
    CondMean q (fun w => rO (orb w)) hbar m := by
  intro b
  rw [← hms b]
  have e : ∀ f : W → ℝ, (fun w => if rO (orb w) = b then f w else 0) =
      (fun w => ∑ C, if orb w = C then (if rO C = b then f w else 0) else 0) := by
    intro f; funext w; simp [Finset.sum_ite_eq']
  rw [e hbar, e s, avg_sum, avg_sum]
  apply Finset.sum_congr rfl; intro C _
  by_cases hb : rO C = b
  · simp only [hb, if_true]; exact hpres C
  · simp [hb]

/-- Finite-M, arbitrary shared pool law rho, mean independent of M and of rho. -/
theorem rloo_mean_finiteM (K : ℕ) (hK : 2 ≤ K) (q : W → ℝ) (hq : ∑ w, q w = 1)
    (rho : P → ℝ) (orb : W → O) (rO : O → Bool) (H : W → P → ℝ) (s : W → ℝ) (m : Bool → ℝ)
    (hpres : OrbitMeanPreserved q orb (fun w => avg rho (H w)) s)
    (hms : CondMean q (fun w => rO (orb w)) s m) :
    avg (fun z : Samples W K × P => mass q K z.1 * rho z.2) (GM (fun w => rO (orb w)) H K) =
      -(cK K (pr q (fun w => rO (orb w)) true)) *
        ((1 - pr q (fun w => rO (orb w)) true) * (m true - m false)) := by
  rw [GM_mean_eq]
  exact rloo_mean K hK q hq _ _ m (condMean_of_orbit q orb rO _ s m hpres hms)

#print axioms rloo_mean
#print axioms rloo_mean_nll
#print axioms rloo_mean_finiteM
end OrbitNLL
