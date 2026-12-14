import OrbitPool

/-! Nonasymptotic concentration bound for identity-anchored importance averaging.
All expectations are finite sums. No estimator moment is assumed: iid moments
and the fixed-anchor sampling law are discharged by existing verified lemmas. -/
open scoped BigOperators
namespace OrbitConcentration
open OrbitSGD OrbitFiniteM OrbitIID OrbitAnchor

/-- The good/bad denominator split, expressed without event probabilities. -/
theorem ratio_pointwise (Q S m r2 : ℝ) (hQ : 0 ≤ Q) (hS : 0 < S)
    (hm : 0 < m) (hr : 0 ≤ r2) (hbound : Q ≤ r2 * S^2) :
    Q / S ≤ 2 * Q / m + 2 * r2 * (S-m)^2 / m := by
  by_cases hg : m / 2 ≤ S
  · have h1 : Q / S ≤ 2 * Q / m := by
      apply (div_le_div_iff₀ hS hm).mpr
      have h := mul_le_mul_of_nonneg_left hg hQ
      nlinarith
    have h2 : 0 ≤ 2 * r2 * (S-m)^2 / m := by positivity
    linarith
  · have hsmall : S < m / 2 := lt_of_not_ge hg
    have h1 : Q / S ≤ r2 * S := by
      apply (div_le_iff₀ hS).mpr
      nlinarith
    have h2 : r2 * S ≤ 2 * r2 * (S-m)^2 / m := by
      apply (le_div_iff₀ hm).mpr
      have hbase : S*m ≤ 2*(S-m)^2 := by nlinarith [sq_nonneg (S-m)]
      have h := mul_le_mul_of_nonneg_left hbase hr
      nlinarith
    have h3 : 0 ≤ 2*Q/m := by positivity
    linarith

variable {I : Type*} [Fintype I]

/-- Weighted scalar Cauchy-Schwarz, derived directly from nonnegative residuals. -/
theorem weighted_square (z d : I → ℝ) (hz : ∀ i, 0 ≤ z i)
    (hS : 0 < ∑ i, z i) :
    (∑ i, z i * d i)^2 ≤ (∑ i, z i) * ∑ i, z i * d i^2 := by
  let S := ∑ i, z i
  let A := ∑ i, z i * d i
  have hnon : 0 ≤ ∑ i, z i * (d i - A/S)^2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hz i) (_root_.sq_nonneg _))
  have he : (∑ i, z i * (d i - A/S)^2) =
      (∑ i, z i*d i^2) - 2*(A/S)*A + (A/S)^2*S := by
    dsimp [S, A]
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _; ring
  rw [he] at hnon
  have hS0 : S ≠ 0 := ne_of_gt hS
  have hc : ((∑ i, z i*d i^2) - 2*(A/S)*A + (A/S)^2*S)*S =
      S*(∑ i, z i*d i^2) - A^2 := by field_simp; ring
  have hh := mul_nonneg hnon (le_of_lt hS)
  rw [hc] at hh
  dsimp [S, A] at hh
  linarith

variable {X : Type} [Fintype X]

theorem psum_mean (p f : X → ℝ) (hp : ∑ x, p x = 1) (M : ℕ) :
    avg (pmass p) (psum (M := M) f) = (M : ℝ) * avg p f := by
  have h : avg (pmass p) (psum (M := M) f) = avg (mass p M) (total f M) := by
    symm; apply Fintype.sum_equiv (sampleEquiv X M)
    intro x; simp [mass_equiv, sum_equiv]
  rw [h, total_mean p f hp]

theorem psum_second (p a : X → ℝ) (hp : ∑ x, p x = 1)
    (ha : avg p a = 0) (M : ℕ) :
    avg (pmass p) (fun x : Fin M → X => psum a x ^ 2) =
      (M : ℝ) * avg p (fun x => a x ^ 2) := by
  have h : avg (pmass p) (fun x : Fin M → X => psum a x ^ 2) =
      avg (mass p M) (fun x => total a M x ^ 2) := by
    symm; apply Fintype.sum_equiv (sampleEquiv X M)
    intro x; simp [mass_equiv, sum_equiv]
  rw [h, total_second_centered p a hp ha]

variable {D : Type*} [Fintype D]

/-- A vector-valued weighted sum satisfies the same radius bound. -/
theorem vector_weighted_square (z : I → ℝ) (d : I → D → ℝ)
    (hz : ∀ i, 0 ≤ z i) (hS : 0 < ∑ i, z i) :
    OrbitSGD.sq (fun k => ∑ i, z i * d i k) ≤
      (∑ i, z i) * ∑ i, z i * OrbitSGD.sq (d i) := by
  unfold OrbitSGD.sq
  have h := Finset.sum_le_sum (fun k (_ : k ∈ (Finset.univ : Finset D)) =>
    weighted_square z (fun i => d i k) hz hS)
  rw [← Finset.mul_sum, Finset.sum_comm] at h
  simpa only [Finset.mul_sum] using h

/-- Squared norm of the centered numerator on a tuple. -/
noncomputable def numSq {M : ℕ} (z : X → ℝ) (d : X → D → ℝ)
    (x : Fin M → X) : ℝ := OrbitSGD.sq (fun k => psum (fun y => z y*d y k) x)

omit [Fintype X] in
theorem tuple_positive (z : X → ℝ) (hz : ∀ x, 0 < z x)
    {M : ℕ} (i : Fin M) (x : Fin M → X) : 0 < psum z x := by
  unfold psum
  exact Finset.sum_pos' (fun j _ => le_of_lt (hz (x j)))
    ⟨i, Finset.mem_univ i, hz (x i)⟩

theorem numerator_bound (z : X → ℝ) (d : X → D → ℝ) (r2 : ℝ)
    (hz : ∀ x, 0 < z x) (hr : ∀ x, OrbitSGD.sq (d x) ≤ r2)
    {M : ℕ} (i : Fin M) (x : Fin M → X) :
    numSq z d x ≤ r2 * psum z x ^ 2 := by
  have hS := tuple_positive z hz i x
  have hcs := vector_weighted_square (fun j => z (x j)) (fun j => d (x j))
    (fun j => le_of_lt (hz (x j))) hS
  have hsum : (∑ j, z (x j)*OrbitSGD.sq (d (x j))) ≤ r2 * psum z x := by
    rw [psum, Finset.mul_sum]
    exact Finset.sum_le_sum (fun j _ => by
      simpa only [mul_comm] using mul_le_mul_of_nonneg_left (hr (x j)) (le_of_lt (hz (x j))))
  have hh := mul_le_mul_of_nonneg_left hsum (le_of_lt hS)
  change numSq z d x ≤ psum z x * _ at hcs
  nlinarith

theorem numerator_second (p z : X → ℝ) (d : X → D → ℝ)
    (hp : ∑ x, p x = 1) (hc : ∀ k, avg p (fun x => z x*d x k) = 0)
    (M : ℕ) :
    avg (pmass p) (numSq (M := M) z d) =
      (M : ℝ) * avg p (fun x => z x ^ 2 * OrbitSGD.sq (d x)) := by
  unfold numSq OrbitSGD.sq
  rw [avg_sum]
  simp_rw [psum_second p _ hp (hc _) M]
  rw [← Finset.mul_sum]
  congr 1
  rw [← avg_sum]
  congr 1
  funext x
  simp only [Finset.mul_sum, mul_pow]

/-- Variance of the denominator: derived from iid centering, not a premise. -/
theorem denominator_second (p z : X → ℝ) (hp : ∑ x, p x = 1)
    (hz : avg p z = 1) (M : ℕ) :
    avg (pmass p) (fun x : Fin M → X => (psum z x - (M : ℝ))^2) =
      (M : ℝ) * (avg p (fun x => z x ^ 2) - 1) := by
  have hc : avg p (fun x => z x - 1) = 0 := by
    rw [avg_sub, hz, avg_const p hp]; ring
  have ht : ∀ x : Fin M → X, psum (fun y => z y - 1) x = psum z x - (M : ℝ) := by
    intro x; simp [psum, Finset.sum_sub_distrib]
  have h := psum_second p (fun x => z x - 1) hp hc M
  simp_rw [ht] at h
  rw [h]
  congr 1
  have he : (fun x => (z x - 1)^2) = (fun x => z x^2 - 2*z x + 1) := by
    funext x; ring
  rw [he, avg_add, avg_sub, avg_mul, hz, avg_const p hp]
  ring

/-- Exact finite-M concentration rate under the explicitly tilted iid law. -/
theorem tilted_rate (p z : X → ℝ) (d : X → D → ℝ)
    (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hz : ∀ x, 0 < z x) (hzmean : avg p z = 1)
    (hc : ∀ k, avg p (fun x => z x*d x k) = 0)
    (r2 : ℝ) (hr0 : 0 ≤ r2) (hr : ∀ x, OrbitSGD.sq (d x) ≤ r2)
    (M : ℕ) (i : Fin M) :
    avg (tilted (pmass (M := M) p) (psum z) (M : ℝ))
      (fun x => numSq z d x / psum z x ^ 2) ≤
      (2 * avg p (fun x => z x^2 * OrbitSGD.sq (d x)) +
        2*r2*(avg p (fun x => z x^2) - 1)) / (M : ℝ) := by
  have hm : (0 : ℝ) < M := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
  have hpp : ∀ x : Fin M → X, 0 ≤ pmass p x :=
    fun x => Finset.prod_nonneg (fun j _ => hp0 (x j))
  have hid : avg (tilted (pmass (M := M) p) (psum z) (M : ℝ))
      (fun x => numSq z d x / psum z x ^ 2) =
      avg (pmass p) (fun x : Fin M → X => numSq z d x / psum z x) / (M : ℝ) := by
    simp only [avg, tilted, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro x _
    field_simp [ne_of_gt (tuple_positive z hz i x)]
  rw [hid]
  have hh := avg_mono hpp (fun x => ratio_pointwise (numSq z d x) (psum z x)
    (M : ℝ) r2 (OrbitSGD.sq_nonneg _) (tuple_positive z hz i x) hm hr0
    (numerator_bound z d r2 hz hr i x))
  have havgdiv (f : (Fin M → X) → ℝ) (a : ℝ) :
      avg (pmass p) (fun x => f x/a) = avg (pmass p) f/a := by
    simp [avg, Finset.sum_div, mul_div_assoc]
  rw [avg_add, havgdiv, havgdiv, avg_mul, avg_mul,
    numerator_second p z d hp hc M, denominator_second p z hp hzmean M] at hh
  have hh' := div_le_div_of_nonneg_right hh (le_of_lt hm)
  calc _ ≤ _ := hh'
       _ = _ := by field_simp

/-- Conditional-mean contraction checked directly by weighted Cauchy-Schwarz. -/
theorem tilted_contraction (p z : X → ℝ) (d : X → D → ℝ)
    (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x) (hz : ∀ x, 0 < z x)
    (M : ℕ) (i : Fin M) :
    avg (tilted (pmass (M := M) p) (psum z) (M : ℝ))
      (fun x => numSq z d x / psum z x ^ 2) ≤
      avg p (fun x => z x * OrbitSGD.sq (d x)) := by
  have hm : (0 : ℝ) < M := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
  have hid : avg (tilted (pmass (M := M) p) (psum z) (M : ℝ))
      (fun x => numSq z d x / psum z x ^ 2) =
      avg (pmass p) (fun x : Fin M → X => numSq z d x / psum z x) / (M : ℝ) := by
    simp only [avg, tilted, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro x _
    field_simp [ne_of_gt (tuple_positive z hz i x)]
  rw [hid]
  have hpp : ∀ x : Fin M → X, 0 ≤ pmass p x :=
    fun x => Finset.prod_nonneg (fun j _ => hp0 (x j))
  have hpoint : ∀ x : Fin M → X, numSq z d x / psum z x ≤
      psum (fun y => z y*OrbitSGD.sq (d y)) x := by
    intro x
    have hS := tuple_positive z hz i x
    apply (div_le_iff₀ hS).mpr
    have h := vector_weighted_square (fun j => z (x j)) (fun j => d (x j))
      (fun j => le_of_lt (hz (x j))) hS
    simpa only [numSq, psum, mul_comm] using h
  have h := avg_mono hpp hpoint
  rw [psum_mean p _ hp] at h
  have hh := div_le_div_of_nonneg_right h (le_of_lt hm)
  simpa only [mul_div_cancel_left₀ _ (ne_of_gt hm)] using hh

/-- Squared error of the actual weighted score, not an abstract numerator. -/
noncomputable def err {M : ℕ} (z : X → ℝ) (s : X → D → ℝ) (mu : D → ℝ)
    (x : Fin M → X) : ℝ :=
  OrbitSGD.sq (fun k => psum (fun y => z y*s y k) x / psum z x - mu k)

theorem error_identity (z : X → ℝ) (s : X → D → ℝ) (mu : D → ℝ)
    (hz : ∀ x, 0 < z x) {M : ℕ} (i : Fin M) (x : Fin M → X) :
    err z s mu x = numSq z (fun y k => s y k - mu k) x / psum z x ^ 2 := by
  unfold err numSq OrbitSGD.sq
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro k _
  have hc : psum (fun y => z y*(s y k - mu k)) x =
      psum (fun y => z y*s y k) x - mu k * psum z x := by
    simp only [psum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _; ring
  dsimp only
  rw [hc]
  field_simp [ne_of_gt (tuple_positive z hz i x)]

theorem error_perm (z : X → ℝ) (s : X → D → ℝ) (mu : D → ℝ)
    {M : ℕ} (e : Equiv.Perm (Fin M)) (x : Fin M → X) :
    err z s mu (tuplePerm e x) = err z s mu x := by
  unfold err
  simp only [psum_perm]

/-- Main vector theorem: a model-distributed original world at the fixed identity
position, M-1 independent proposal draws, and the exact stated min bound.
The proposal p is uniform for orbit sampling, and p*z is the model law on the orbit. -/
theorem fixed_anchor_rate (p z : X → ℝ) (s : X → D → ℝ) (mu : D → ℝ)
    (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hz : ∀ x, 0 < z x) (hzmean : avg p z = 1)
    (hmu : ∀ k, avg p (fun x => z x*s x k) = mu k)
    (r2 : ℝ) (hr0 : 0 ≤ r2) (hr : ∀ x, OrbitSGD.sq (fun k => s x k-mu k) ≤ r2)
    (M : ℕ) (i : Fin M) :
    avg (fun x : Fin M → X => pmass p x*z (x i)) (err z s mu) ≤
      min (avg p (fun x => z x*OrbitSGD.sq (fun k => s x k-mu k)))
      ((2*avg p (fun x => z x^2*OrbitSGD.sq (fun k => s x k-mu k)) +
        2*r2*(avg p (fun x => z x^2)-1))/(M : ℝ)) := by
  have hc : ∀ k, avg p (fun x => z x*(s x k-mu k)) = 0 := by
    intro k
    have he : (fun x => z x*(s x k-mu k)) =
        (fun x => z x*s x k - mu k*z x) := by funext x; ring
    rw [he, avg_sub, avg_mul, hmu k, hzmean]; ring
  rw [anchor_tilt p z _ (error_perm z s mu) i]
  have he : err (M := M) z s mu =
      fun x => numSq z (fun y k => s y k-mu k) x / psum z x^2 := by
    funext x; exact error_identity z s mu hz i x
  rw [he]
  exact le_min (tilted_contraction p z _ hp hp0 hz M i)
    (tilted_rate p z _ hp hp0 hz hzmean hc r2 hr0 hr M i)

section Group
variable {G : Type} [Group G] [Fintype G] [MulAction G X] [Nonempty X]
open OrbitPool OrbitSampling MulAction

/-- End-to-end on one orbit: the original world is drawn from pi, identity is
kept, and n additional uniform independent group elements are applied to it.
X is the set of distinct worlds in this orbit; the action need not be free. -/
theorem group_anchored_rate
    (htrans : ∀ w y : X, y ∈ orbit G w)
    (pi : X → ℝ) (s : X → D → ℝ) (mu : D → ℝ)
    (hpi : ∑ x, pi x = 1) (hpi0 : ∀ x, 0 < pi x)
    (hmu : ∀ k, avg pi (fun x => s x k) = mu k)
    (r2 : ℝ) (hr0 : 0 ≤ r2) (hr : ∀ x, OrbitSGD.sq (fun k => s x k-mu k) ≤ r2)
    (n : ℕ) :
    avg (fun x : X × Samples G n => pi x.1 * mass (uG : G → ℝ) n x.2)
      (fun x => OrbitSGD.sq (fun k => H pi (fun y => s y k) n x.1 x.2 - mu k)) ≤
      min (avg pi (fun x => OrbitSGD.sq (fun k => s x k-mu k)))
      ((2*(Fintype.card X : ℝ)*(∑ x, pi x^2*OrbitSGD.sq (fun k => s x k-mu k)) +
        2*r2*((Fintype.card X : ℝ)*(∑ x, pi x^2)-1))/((n+1 : ℕ) : ℝ)) := by
  classical
  let N : ℝ := Fintype.card X
  let p : X → ℝ := fun _ => 1/N
  let z : X → ℝ := fun x => N*pi x
  have hN : 0 < N := by dsimp [N]; exact_mod_cast Fintype.card_pos
  have hpz : ∀ x, p x*z x = pi x := by
    intro x; dsimp [p, z]; field_simp
  have hp : ∑ x, p x = 1 := by
    simp only [p, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    change N*(1/N)=1
    field_simp
  have hp0 : ∀ x, 0 ≤ p x := by intro x; dsimp [p]; positivity
  have hz : ∀ x, 0 < z x := fun x => mul_pos hN (hpi0 x)
  have hav (f : X → ℝ) : avg p (fun x => z x*f x) = avg pi f := by
    simp only [avg, ← mul_assoc, hpz]
  have hzmean : avg p z = 1 := by
    have h := hav (fun _ => 1)
    simpa [avg, hpi] using h
  have hmu' : ∀ k, avg p (fun x => z x*s x k) = mu k := by
    intro k; rw [hav, hmu k]
  have h := fixed_anchor_rate p z s mu hp hp0 hz hzmean hmu' r2 hr0 hr (n+1) 0
  have hact : ∀ w, ∀ F : X → ℝ,
      avg (uG : G → ℝ) (fun g => F (g • w)) = avg p F := by
    intro w F
    have hf : Fibered (G := G) (fun _ : X => ()) := by
      intro w y
      exact iff_of_true rfl (htrans w y)
    have hh := group_push (fun _ : X => ()) hf w F
    have hu : uC (fun _ : X => ()) () = p := by
      funext x; simp [uC, nC, p, N]
    rw [hu] at hh
    exact hh
  have ht := anchored_transfer p z (uG : G → ℝ) (fun w g => g • w)
    hact n (err z s mu)
  simp only [hpz] at ht
  have he : ∀ x : X × Samples G n,
      err z s mu (sampleEquiv X (n+1) (x.1, mapSamples (fun g : G => g • x.1) n x.2)) =
      OrbitSGD.sq (fun k => H pi (fun y => s y k) n x.1 x.2 - mu k) := by
    intro x
    unfold err H
    congr 1
    funext k
    rw [show z = fun y => N*pi y from rfl]
    rw [Hc_scale pi (fun y => s y k) N (ne_of_gt hN)]
  simp_rw [he] at ht
  rw [← ht, hav] at h
  have hsecond (f : X → ℝ) : avg p (fun x => z x^2*f x) =
      N*∑ x, pi x^2*f x := by
    simp only [avg, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro x _; dsimp [p, z]; field_simp
  rw [hsecond] at h
  have hz2 : avg p (fun x => z x^2) = N*∑ x, pi x^2 := by
    simpa only [mul_one] using hsecond (fun _ => 1)
  rw [hz2] at h
  simpa only [N, mul_assoc] using h
end Group

#print axioms fixed_anchor_rate
#print axioms group_anchored_rate
end OrbitConcentration
