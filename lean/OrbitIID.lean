import OrbitFiniteM

/-! Finite iid tuple moments used to discharge the finite-M ratio premises. -/
open scoped BigOperators
namespace OrbitIID
open OrbitSGD OrbitFiniteM

def Samples (X : Type) : ℕ → Type _
  | 0 => Unit
  | n + 1 => X × Samples X n

instance samplesFintype (X : Type) [Fintype X] (n : ℕ) : Fintype (Samples X n) := by
  induction n with
  | zero => exact inferInstanceAs (Fintype Unit)
  | succ n ih => exact @instFintypeProd X (Samples X n) _ ih

noncomputable def mass {X : Type} (p : X → ℝ) : (n : ℕ) → Samples X n → ℝ
  | 0, _ => 1
  | n + 1, x => p x.1 * mass p n x.2

noncomputable def total {X : Type} (f : X → ℝ) : (n : ℕ) → Samples X n → ℝ
  | 0, _ => 0
  | n + 1, x => f x.1 + total f n x.2

variable {X Y : Type} [Fintype X] [Fintype Y]

theorem avg_product (p f : X → ℝ) (q h : Y → ℝ) :
    avg (fun x : X × Y => p x.1 * q x.2) (fun x => f x.1 * h x.2) =
      avg p f * avg q h := by
  simp only [avg, Fintype.sum_prod_type, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  apply Finset.sum_congr rfl
  intro y _
  ring

theorem avg_first (p f : X → ℝ) (q : Y → ℝ) (hq : ∑ y, q y = 1) :
    avg (fun x : X × Y => p x.1 * q x.2) (fun x => f x.1) = avg p f := by
  simpa [avg, hq] using avg_product p f q (fun _ => 1)

theorem avg_second (p : X → ℝ) (q h : Y → ℝ) (hp : ∑ x, p x = 1) :
    avg (fun x : X × Y => p x.1 * q x.2) (fun x => h x.2) = avg q h := by
  simpa [avg, hp] using avg_product p (fun _ => 1) q h

theorem mass_normalized (p : X → ℝ) (hp : ∑ x, p x = 1) (n : ℕ) :
    ∑ x, mass p n x = 1 := by
  induction n with
  | zero => simp [Samples, mass]
  | succ n ih =>
    change (∑ x : X × Samples X n, p x.1 * mass p n x.2) = 1
    simp [Fintype.sum_prod_type, ← Finset.mul_sum, ih, hp]

omit [Fintype X] in
theorem mass_nonneg (p : X → ℝ) (hp : ∀ x, 0 ≤ p x) (n : ℕ) :
    ∀ x, 0 ≤ mass p n x := by
  induction n with
  | zero => intro x; exact zero_le_one
  | succ n ih => intro x; exact mul_nonneg (hp x.1) (ih x.2)

theorem total_mean (p f : X → ℝ) (hp : ∑ x, p x = 1) (n : ℕ) :
    avg (mass p n) (total f n) = (n : ℝ) * avg p f := by
  induction n with
  | zero => simp [avg, Samples, mass, total]
  | succ n ih =>
    change avg (fun x : X × Samples X n => p x.1 * mass p n x.2)
      (fun x => f x.1 + total f n x.2) = _
    rw [avg_add, avg_first p f (mass p n) (mass_normalized p hp n),
      avg_second p (mass p n) (total f n) hp, ih]
    push_cast
    ring

theorem total_second_centered (p a : X → ℝ) (hp : ∑ x, p x = 1)
    (ha : avg p a = 0) (n : ℕ) :
    avg (mass p n) (fun x => total a n x ^ 2) =
      (n : ℝ) * avg p (fun x => a x ^ 2) := by
  induction n with
  | zero => simp [avg, Samples, mass, total]
  | succ n ih =>
    change avg (fun x : X × Samples X n => p x.1 * mass p n x.2)
      (fun x => (a x.1 + total a n x.2) ^ 2) = _
    have hexp : (fun x : X × Samples X n => (a x.1 + total a n x.2) ^ 2) =
        (fun x => a x.1 ^ 2 + 2 * (a x.1 * total a n x.2) + total a n x.2 ^ 2) := by
      funext x; ring
    rw [hexp, avg_add, avg_add, avg_mul, avg_product, ha, zero_mul,
      avg_first p (fun x => a x ^ 2) (mass p n) (mass_normalized p hp n),
      avg_second p (mass p n) (fun x => total a n x ^ 2) hp, ih]
    push_cast
    ring

omit [Fintype X] in
theorem total_lower (z : X → ℝ) (zmin : ℝ) (hz : ∀ x, zmin ≤ z x) (n : ℕ) :
    ∀ x, (n : ℝ) * zmin ≤ total z n x := by
  induction n with
  | zero => intro x; simp [total]
  | succ n ih =>
    intro x
    have h1 := hz x.1
    have h2 := ih x.2
    change ((n + 1 : ℕ) : ℝ) * zmin ≤ z x.1 + total z n x.2
    push_cast
    linarith

/-- A fully instantiated iid base law: its tilt is normalized and the centered
ratio has exactly zero mean. The fixed-anchor equivalence is a separate issue. -/
theorem iid_tilt_normalized (p z : X → ℝ) (hp : ∑ x, p x = 1)
    (hz : avg p z = 1) (M : ℕ) (hM : 0 < M) :
    ∑ x, tilted (mass p M) (total z M) (M : ℝ) x = 1 := by
  apply tilted_normalized
  · exact_mod_cast hM
  · rw [total_mean p z hp, hz, mul_one]

theorem iid_centered_mean (p z a : X → ℝ) (hp : ∑ x, p x = 1)
    (ha : avg p a = 0) (M : ℕ) (hM : 0 < M)
    (zmin : ℝ) (hzmin : 0 < zmin) (hz : ∀ x, zmin ≤ z x) :
    avg (tilted (mass p M) (total z M) (M : ℝ))
      (fun x => total a M x / total z M x) = 0 := by
  apply centered_mean
  · intro x
    have hm : (0 : ℝ) < M := by exact_mod_cast hM
    exact ne_of_gt (lt_of_lt_of_le (mul_pos hm hzmin) (total_lower z zmin hz M x))
  · rw [total_mean p a hp, ha, mul_zero]

theorem iid_finite_M_rate (p z a : X → ℝ)
    (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x) (ha : avg p a = 0)
    (M : ℕ) (hM : 0 < M) (zmin : ℝ) (hzmin : 0 < zmin)
    (hz : ∀ x, zmin ≤ z x) :
    avg (tilted (mass p M) (total z M) (M : ℝ))
      (fun x => (total a M x / total z M x) ^ 2) ≤
      avg p (fun x => a x ^ 2) / ((M : ℝ) * zmin) := by
  apply finite_M_rate
  · exact mass_nonneg p hp0 M
  · exact_mod_cast hM
  · exact hzmin
  · exact total_lower z zmin hz M
  · exact le_of_eq (total_second_centered p a hp ha M)

omit [Fintype X] in
theorem total_centered (z s : X → ℝ) (mu : ℝ) (M : ℕ) :
    ∀ x, total (fun y => z y * (s y - mu)) M x =
      total (fun y => z y * s y) M x - mu * total z M x := by
  induction M with
  | zero => intro x; simp [total]
  | succ M ih =>
    intro x
    change z x.1 * (s x.1 - mu) + total (fun y => z y * (s y - mu)) M x.2 = _
    rw [ih x.2]
    simp only [total]
    ring

/-- Explicit importance-weighted orbit score in the symmetrized anchored law.
`p` is the proposal (uniform for orbit sampling), `z` the normalized importance
weight and `mu` the target score mean. No independence moment premise remains.
This scalar theorem applies to any fixed score direction. -/
theorem iid_orbit_score
    (p z s : X → ℝ) (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hzmean : avg p z = 1) (mu : ℝ) (hmu : avg p (fun x => z x * s x) = mu)
    (M : ℕ) (hM : 0 < M) (zmin zmax : ℝ) (hzmin : 0 < zmin)
    (hzlo : ∀ x, zmin ≤ z x) (hzhi : ∀ x, z x ≤ zmax) :
    let P := tilted (mass p M) (total z M) (M : ℝ)
    let H := fun x => total (fun y => z y * s y) M x / total z M x
    (∑ x, P x = 1) ∧
    avg P (fun x => H x - mu) = 0 ∧
    avg P (fun x => (H x - mu) ^ 2) ≤
      (zmax / zmin) / (M : ℝ) * avg p (fun x => z x * (s x - mu) ^ 2) := by
  dsimp only
  let a : X → ℝ := fun x => z x * (s x - mu)
  have ha : avg p a = 0 := by
    have hexp : a = fun x => z x * s x - mu * z x := by funext x; dsimp [a]; ring
    rw [hexp, avg_sub, avg_mul, hmu, hzmean]
    ring
  have hm : (0 : ℝ) < M := by exact_mod_cast hM
  have hS : ∀ x, total z M x ≠ 0 := fun x =>
    ne_of_gt (lt_of_lt_of_le (mul_pos hm hzmin) (total_lower z zmin hzlo M x))
  have hid : (fun x => total (fun y => z y * s y) M x / total z M x - mu) =
      (fun x => total a M x / total z M x) := by
    funext x
    dsimp only [a]
    rw [total_centered]
    field_simp [hS x]
  refine ⟨iid_tilt_normalized p z hp hzmean M hM, ?_, ?_⟩
  · rw [hid]
    exact iid_centered_mean p z a hp ha M hM zmin hzmin hzlo
  · have hsq : (fun x => (total (fun y => z y * s y) M x / total z M x - mu) ^ 2) =
        (fun x => (total a M x / total z M x) ^ 2) := by
      funext x
      rw [congrFun hid x]
    rw [hsq]
    apply finite_M_kappa_rate (mass p M) (total z M) (total a M)
      (M : ℝ) zmin zmax (avg p (fun x => z x * (s x - mu) ^ 2))
      (avg p (fun x => a x ^ 2))
      (mass_nonneg p hp0 M) hm hzmin (total_lower z zmin hzlo M)
      (le_of_eq (total_second_centered p a hp ha M))
    rw [← avg_mul]
    apply avg_mono hp0
    intro x
    have hz0 : 0 ≤ z x := le_of_lt (lt_of_lt_of_le hzmin (hzlo x))
    have hh := mul_le_mul_of_nonneg_right (hzhi x)
      (mul_nonneg hz0 (_root_.sq_nonneg (s x - mu)))
    dsimp [a]
    nlinarith

/-- Summing the directional result gives the squared Euclidean error bound
for a vector-valued score, not only a one-dimensional diagnostic. -/
theorem iid_vector_orbit_rate {D : Type*} [Fintype D]
    (p z : X → ℝ) (s : X → D → ℝ)
    (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hzmean : avg p z = 1) (mu : D → ℝ)
    (hmu : ∀ d, avg p (fun x => z x * s x d) = mu d)
    (M : ℕ) (hM : 0 < M) (zmin zmax : ℝ) (hzmin : 0 < zmin)
    (hzlo : ∀ x, zmin ≤ z x) (hzhi : ∀ x, z x ≤ zmax) :
    avg (tilted (mass p M) (total z M) (M : ℝ))
      (fun x => OrbitSGD.sq (fun d => total (fun y => z y * s y d) M x / total z M x - mu d)) ≤
      (zmax / zmin) / (M : ℝ) *
        avg p (fun x => z x * OrbitSGD.sq (fun d => s x d - mu d)) := by
  simp only [OrbitSGD.sq]
  rw [avg_sum]
  have hright : avg p (fun x => z x * ∑ d, (s x d - mu d) ^ 2) =
      ∑ d, avg p (fun x => z x * (s x d - mu d) ^ 2) := by
    simp only [Finset.mul_sum]
    exact avg_sum p _
  rw [hright, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro d _
  exact (iid_orbit_score p z (fun x => s x d) hp hp0 hzmean (mu d) (hmu d)
    M hM zmin zmax hzmin hzlo hzhi).2.2

#print axioms iid_tilt_normalized
#print axioms iid_centered_mean
#print axioms iid_finite_M_rate
#print axioms iid_orbit_score
#print axioms iid_vector_orbit_rate
end OrbitIID
