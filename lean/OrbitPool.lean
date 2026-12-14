import OrbitUniform
import OrbitSampling
import OrbitNLL

open scoped BigOperators
open OrbitSGD OrbitFiniteM OrbitIID OrbitAnchor OrbitSampling MulAction
namespace OrbitPool
variable {G W O : Type} [Group G] [Fintype G] [Fintype W] [MulAction G W]
  [Fintype O] [DecidableEq O]

def Fibered (orb : W → O) : Prop := ∀ w y, orb y = orb w ↔ y ∈ orbit G w
noncomputable def nC (orb : W → O) (C : O) : ℝ :=
  ((Finset.univ.filter fun v => orb v = C).card : ℝ)
noncomputable def uC (orb : W → O) (C : O) : W → ℝ :=
  fun y => if orb y = C then 1 / nC orb C else 0
noncomputable def uG : G → ℝ := fun _ => 1 / (Fintype.card G : ℝ)
noncomputable def fs (orb : W → O) (C : O) (f : W → ℝ) : ℝ :=
  ∑ w, if orb w = C then f w else 0
noncomputable def Q (orb : W → O) (q : W → ℝ) (C : O) : ℝ := fs orb C q
noncomputable def mu (orb : W → O) (q s : W → ℝ) (C : O) : ℝ :=
  fs orb C (fun w => q w * s w) / Q orb q C
noncomputable def zC (orb : W → O) (q : W → ℝ) (C : O) : W → ℝ :=
  fun w => (nC orb C / Q orb q C) * q w
noncomputable def Hc (q s : W → ℝ) {M : ℕ} (x : Fin M → W) : ℝ :=
  psum (fun y => q y * s y) x / psum q x
noncomputable def H (q s : W → ℝ) (n : ℕ) (w : W) (pool : Samples G n) : ℝ :=
  Hc q s (sampleEquiv W (n+1) (w, mapSamples (fun g : G => g • w) n pool))

theorem group_push (orb : W → O) (hf : Fibered (G := G) orb) (w : W) (f : W → ℝ) :
    avg (uG : G → ℝ) (fun g => f (g • w)) = avg (uC orb (orb w)) f := by
  classical
  have h := OrbitUniform.uniform_group_orbit (G := G) w f
  have hl : avg (uG : G → ℝ) (fun g => f (g • w)) =
      (∑ g : G, f (g • w)) / (Fintype.card G : ℝ) := by
    simp [avg, uG, Finset.sum_div, div_eq_mul_inv, mul_comm]
    rw [← Finset.sum_mul]; ring
  have hs : (∑ y : orbit G w, f y) =
      ∑ y ∈ Finset.univ.filter (fun y => orb y = orb w), f y := by
    rw [Finset.sum_subtype (Finset.univ.filter fun y => orb y = orb w)
      (p := fun y => y ∈ orbit G w)]
    intro y; simp [hf w y]
  have hc : (Fintype.card (orbit G w) : ℝ) = nC orb (orb w) := by
    unfold nC
    rw [Fintype.card_of_subtype (Finset.univ.filter fun y => orb y = orb w)
      (fun y => by simp [hf w y])]
  rw [hl, h, hs, hc]
  simp [avg, uC, Finset.sum_filter, Finset.sum_div, ite_mul, div_eq_mul_inv, mul_comm]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro y _; split_ifs <;> ring

theorem uG_normalized : ∑ g : G, uG g = 1 := by
  simp [uG, Fintype.card_ne_zero]

theorem fs_div (orb : W → O) (C : O) (f : W → ℝ) (a : ℝ) :
    fs orb C (fun w => f w / a) = fs orb C f / a := by
  simp [fs, Finset.sum_div, ite_div]

theorem fs_sub (orb : W → O) (C : O) (f h : W → ℝ) :
    fs orb C (fun w => f w - h w) = fs orb C f - fs orb C h := by
  unfold fs
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro w _; split_ifs <;> simp

theorem fs_mul (orb : W → O) (C : O) (f : W → ℝ) (a : ℝ) :
    fs orb C (fun w => f w * a) = fs orb C f * a := by
  simp [fs, Finset.sum_mul, ite_mul]

theorem pz (orb : W → O) (q : W → ℝ) (C : O) (hn : nC orb C ≠ 0) (w : W) :
    uC orb C w * zC orb q C w = if orb w = C then q w / Q orb q C else 0 := by
  unfold uC zC
  split_ifs <;> field_simp
  <;> ring

theorem fiber_avg (orb : W → O) (q : W → ℝ) (C : O) (hn : nC orb C ≠ 0) (f : W → ℝ) :
    avg (uC orb C) (fun w => zC orb q C w * f w) =
      fs orb C (fun w => q w * f w) / Q orb q C := by
  unfold avg
  simp only [← mul_assoc, pz orb q C hn, ite_mul, zero_mul]
  rw [← fs_div]
  apply Finset.sum_congr rfl
  intro w _
  split_ifs <;> ring

theorem fiber_joint {P : Type} [Fintype P] (orb : W → O) (q : W → ℝ) (C : O)
    (hn : nC orb C ≠ 0) (rho : P → ℝ) (F : W → P → ℝ) :
    avg (fun x : W × P => (uC orb C x.1 * zC orb q C x.1) * rho x.2)
      (fun x => F x.1 x.2) =
      fs orb C (fun w => q w * avg rho (F w)) / Q orb q C := by
  rw [OrbitSampling.avg_prod (fun w => uC orb C w * zC orb q C w) rho]
  change (∑ w, (uC orb C w * zC orb q C w) * avg rho (F w)) = _
  have := fiber_avg orb q C hn (fun w => avg rho (F w))
  simpa only [avg, mul_assoc] using this

theorem Hc_scale (q s : W → ℝ) (c : ℝ) (hc : c ≠ 0) {M : ℕ} (x : Fin M → W) :
    psum (fun y => (c * q y) * s y) x / psum (fun y => c * q y) x = Hc q s x := by
  unfold Hc psum
  simp only [mul_assoc, ← Finset.mul_sum]
  field_simp

theorem fiber_positive (orb : W → O) (q : W → ℝ) (C : O)
    (hC : ∃ w, orb w = C) (hq : ∀ w, 0 < q w) :
    0 < nC orb C ∧ 0 < Q orb q C := by
  classical
  obtain ⟨w, hw⟩ := hC
  constructor
  · unfold nC
    exact_mod_cast Finset.card_pos.mpr ⟨w, by simp [hw]⟩
  · unfold Q fs
    apply Finset.sum_pos'
    · intro x _; split_ifs
      · exact le_of_lt (hq x)
      · exact le_rfl
    · exact ⟨w, Finset.mem_univ w, by simpa [hw] using hq w⟩

theorem fiber_moments (orb : W → O) (hf : Fibered (G := G) orb)
    (q s : W → ℝ) (qmin qmax : ℝ) (hqmin : 0 < qmin)
    (hlo : ∀ w, qmin ≤ q w) (hhi : ∀ w, q w ≤ qmax)
    (n : ℕ) (C : O) (hC : ∃ w, orb w = C) :
    fs orb C (fun w => q w * avg (mass (uG : G → ℝ) n)
      (fun pool => H q s n w pool - mu orb q s C)) = 0 ∧
    fs orb C (fun w => q w * avg (mass (uG : G → ℝ) n)
      (fun pool => (H q s n w pool - mu orb q s C)^2)) ≤
      (qmax / qmin) / ((n+1 : ℕ) : ℝ) *
        fs orb C (fun w => q w * (s w - mu orb q s C)^2) := by
  classical
  have hq0 : ∀ w, 0 < q w := fun w => lt_of_lt_of_le hqmin (hlo w)
  obtain ⟨hn, hQ⟩ := fiber_positive orb q C hC hq0
  have hn0 := ne_of_gt hn
  have hQ0 := ne_of_gt hQ
  have hp : ∑ x, uC orb C x = 1 := by
    have hs : (∑ x, uC orb C x) = nC orb C / nC orb C := by
      simp [uC, nC, Finset.sum_ite, div_eq_mul_inv]
    rw [hs]; exact div_self hn0
  have hp0 : ∀ x, 0 ≤ uC orb C x := by
    intro x; unfold uC; split_ifs <;> positivity
  have hzmean : avg (uC orb C) (zC orb q C) = 1 := by
    have h := fiber_avg orb q C hn0 (fun _ => 1)
    simp only [mul_one] at h
    rw [h]; exact div_self hQ0
  have hmu : avg (uC orb C) (fun x => zC orb q C x * s x) = mu orb q s C :=
    fiber_avg orb q C hn0 s
  have hc : 0 < nC orb C / Q orb q C := div_pos hn hQ
  have hzlo : ∀ x, (nC orb C / Q orb q C) * qmin ≤ zC orb q C x := by
    intro x; exact mul_le_mul_of_nonneg_left (hlo x) (le_of_lt hc)
  have hzhi : ∀ x, zC orb q C x ≤ (nC orb C / Q orb q C) * qmax := by
    intro x; exact mul_le_mul_of_nonneg_left (hhi x) (le_of_lt hc)
  have hfa := fixed_anchor_score (uC orb C) (zC orb q C) s hp hp0 hzmean
    (mu orb q s C) hmu (n+1) 0
    ((nC orb C / Q orb q C) * qmin) ((nC orb C / Q orb q C) * qmax)
    (mul_pos hc hqmin) hzlo hzhi
  have hratio : ∀ xs : Fin (n+1) → W,
      psum (fun x => zC orb q C x * s x) xs / psum (zC orb q C) xs = Hc q s xs := by
    intro xs; exact Hc_scale q s _ (ne_of_gt hc) xs
  dsimp only at hfa
  simp_rw [hratio] at hfa
  have hact : ∀ w, uC orb C w * zC orb q C w ≠ 0 → ∀ F : W → ℝ,
      avg (uG : G → ℝ) (fun g => F (g • w)) = avg (uC orb C) F := by
    intro w hw F
    have hwC : orb w = C := by
      by_contra hbad
      simp [uC, hbad] at hw
    simpa [hwC] using group_push orb hf w F
  have ht1 := anchored_transfer_supported (uC orb C) (zC orb q C) (uG : G → ℝ)
    (fun w g => g • w) hact n (fun xs => Hc q s xs - mu orb q s C)
  have ht2 := anchored_transfer_supported (uC orb C) (zC orb q C) (uG : G → ℝ)
    (fun w g => g • w) hact n (fun xs => (Hc q s xs - mu orb q s C)^2)
  have hm0 := ht1.trans hfa.2.1
  have hv := ht2.trans_le hfa.2.2
  change avg _ (fun x : W × Samples G n => H q s n x.1 x.2 - mu orb q s C) = 0 at hm0
  change avg _ (fun x : W × Samples G n => (H q s n x.1 x.2 - mu orb q s C)^2) ≤ _ at hv
  rw [fiber_joint orb q C hn0 (mass uG n) (fun w pool => H q s n w pool - mu orb q s C)] at hm0
  rw [fiber_joint orb q C hn0 (mass uG n) (fun w pool => (H q s n w pool - mu orb q s C)^2)] at hv
  rw [fiber_avg orb q C hn0] at hv
  have hk : ((nC orb C / Q orb q C) * qmax) / ((nC orb C / Q orb q C) * qmin) =
      qmax / qmin := by field_simp
  rw [hk] at hv
  constructor
  · exact (div_eq_zero_iff).mp hm0 |>.resolve_right hQ0
  · have hh := (div_le_iff₀ hQ).mp hv
    calc _ ≤ ((qmax / qmin) / ((n+1 : ℕ) : ℝ) *
        (fs orb C (fun w => q w * (s w - mu orb q s C)^2) / Q orb q C)) * Q orb q C := hh
      _ = _ := by field_simp


theorem fs_empty (orb : W → O) (C : O) (hC : ¬ ∃ w, orb w = C) (f : W → ℝ) :
    fs orb C f = 0 := by
  unfold fs
  apply Finset.sum_eq_zero
  intro w _
  exact if_neg (fun hw => hC ⟨w, hw⟩)

theorem fs_partition (orb : W → O) (f : W → ℝ) : ∑ C, fs orb C f = ∑ w, f w := by
  classical
  unfold fs
  rw [Finset.sum_comm]
  simp

theorem pool_mean_preserved (orb : W → O) (hf : Fibered (G := G) orb)
    (q s : W → ℝ) (qmin qmax : ℝ) (hqmin : 0 < qmin)
    (hlo : ∀ w, qmin ≤ q w) (hhi : ∀ w, q w ≤ qmax) (n : ℕ) :
    OrbitNLL.OrbitMeanPreserved q orb (fun w => avg (mass (uG : G → ℝ) n) (H q s n w)) s := by
  classical
  intro C
  have he : ∀ f : W → ℝ, avg q (fun w => if orb w = C then f w else 0) =
      fs orb C (fun w => q w * f w) := by
    intro f; simp [avg, fs, mul_ite]
  rw [he, he]
  by_cases hC : ∃ w, orb w = C
  · have hm := (fiber_moments orb hf q s qmin qmax hqmin hlo hhi n C hC).1
    have hQ := (fiber_positive orb q C hC (fun w => lt_of_lt_of_le hqmin (hlo w))).2
    simp_rw [avg_sub, avg_const _ (mass_normalized uG uG_normalized n), mul_sub] at hm
    rw [fs_sub, fs_mul] at hm
    have hc : fs orb C q * mu orb q s C = fs orb C (fun w => q w * s w) := by
      have hQ0 : fs orb C q ≠ 0 := ne_of_gt hQ
      unfold mu Q
      field_simp [hQ0]
    rw [hc] at hm
    linarith
  · rw [fs_empty orb C hC, fs_empty orb C hC]

theorem pool_error (orb : W → O) (hf : Fibered (G := G) orb)
    (q s : W → ℝ) (qmin qmax : ℝ) (hqmin : 0 < qmin)
    (hlo : ∀ w, qmin ≤ q w) (hhi : ∀ w, q w ≤ qmax) (n : ℕ) :
    avg q (fun w => avg (mass (uG : G → ℝ) n)
      (fun pool => (H q s n w pool - mu orb q s (orb w))^2)) ≤
      (qmax/qmin) / ((n+1 : ℕ) : ℝ) * avg q (fun w => (s w - mu orb q s (orb w))^2) := by
  classical
  have hc : ∀ C, fs orb C (fun w => q w * avg (mass (uG : G → ℝ) n)
      (fun pool => (H q s n w pool - mu orb q s (orb w))^2)) ≤
      (qmax/qmin) / ((n+1 : ℕ) : ℝ) * fs orb C (fun w => q w * (s w - mu orb q s (orb w))^2) := by
    intro C
    have he : ∀ f : W → O → ℝ, fs orb C (fun w => f w (orb w)) = fs orb C (fun w => f w C) := by
      intro f; unfold fs; apply Finset.sum_congr rfl; intro w _
      split_ifs with hw
      · simp only [hw]
      · rfl
    rw [he (fun w C => q w * avg (mass (uG : G → ℝ) n) (fun pool => (H q s n w pool - mu orb q s C)^2)),
      he (fun w C => q w * (s w - mu orb q s C)^2)]
    by_cases hC : ∃ w, orb w = C
    · exact (fiber_moments orb hf q s qmin qmax hqmin hlo hhi n C hC).2
    · rw [fs_empty orb C hC, fs_empty orb C hC]; simp
  have hh := Finset.sum_le_sum (fun C (_ : C ∈ (Finset.univ : Finset O)) => hc C)
  simpa only [← Finset.mul_sum, fs_partition, avg] using hh


theorem mu_preserves (orb : W → O) (q s : W → ℝ) (hq : ∀ w, 0 < q w) :
    OrbitNLL.OrbitMeanPreserved q orb (fun w => mu orb q s (orb w)) s := by
  classical
  intro C
  have he : ∀ f : W → ℝ, avg q (fun w => if orb w = C then f w else 0) =
      fs orb C (fun w => q w * f w) := by
    intro f; simp [avg, fs, mul_ite]
  rw [he, he]
  by_cases hC : ∃ w, orb w = C
  · have hQ : fs orb C q ≠ 0 := ne_of_gt (fiber_positive orb q C hC hq).2
    have hh : fs orb C (fun w => q w * mu orb q s (orb w)) =
        fs orb C (fun w => q w * mu orb q s C) := by
      unfold fs; apply Finset.sum_congr rfl; intro w _
      split_ifs with hw <;> simp only [hw]
    rw [hh, fs_mul]
    unfold mu Q
    field_simp [hQ]
  · rw [fs_empty orb C hC, fs_empty orb C hC]

#print axioms mu_preserves
#print axioms fiber_moments
#print axioms pool_mean_preserved
#print axioms pool_error
end OrbitPool
