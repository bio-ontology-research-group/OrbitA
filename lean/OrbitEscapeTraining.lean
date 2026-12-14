import OrbitEscapeDynamics
namespace OrbitEscape
noncomputable section

/-- Explicit model/optimizer assumptions, not an assumed escape comparison. -/
structure TrainingSetup (z c η : ℝ) : Prop where
  eta_pos : 0<η
  eta_lt : η<z
  threshold : z<c
  exp_bound : Real.exp c≤2

theorem train_pos {z c η : ℝ} (h : TrainingSetup z c η) : 0<z ∧ 0<c := by
  constructor <;> linarith [h.eta_pos,h.eta_lt,h.threshold]

/-- A vanilla trajectory can stay in the two safe states z and z-η. This bounds
terminal failure without imposing absorbing barriers on the actual process. -/
theorem vanilla_survival {z c η : ℝ} (h : TrainingSetup z c η) (t : ℕ) :
    (3/5:ℝ)^t ≤ vanillaFailure c η t z ∧
    (3/5:ℝ)^t ≤ vanillaFailure c η t (z-η) := by
  have hz := (train_pos h).1
  have hzlow : 0<z-η := by linarith [h.eta_lt]
  have hsafe := accuracy_low hz h.threshold
  have hsafelow := accuracy_low hzlow (show z-η<c by linarith [h.threshold,h.eta_pos])
  have a0 := rate_bounds z c
  have a1 := rate_bounds (z-η) c
  have hf0 := forward_upper (le_of_lt h.threshold) h.exp_bound
  have hf1 : 1/2≤forward (z-η) := le_of_lt ((sigmoid_half _).2 (by linarith))
  have f0 := sigmoid_bounds (2*z)
  have f1 := sigmoid_bounds (2*(z-η))
  have row0 : (3:ℝ)/5 ≤ 1-rate z c*forward z := by
    have : rate z c*forward z ≤ (1/2:ℝ)*(4/5) :=
      mul_le_mul a0.2 hf0 (le_of_lt f0.1) (by norm_num)
    linarith
  have row1 : (3:ℝ)/5 ≤ 1-rate (z-η) c*(1-forward (z-η)) := by
    have : rate (z-η) c*(1-forward (z-η)) ≤ (1/2:ℝ)*(1/2) :=
      mul_le_mul a1.2 (by linarith) (by exact sub_nonneg.mpr (le_of_lt f1.2)) (by norm_num)
    linarith
  induction t with
  | zero => norm_num [vanillaFailure,hsafe,hsafelow]
  | succ t ih =>
    have hr : 0≤(3/5:ℝ)^t := by positivity
    constructor
    · rw [vanillaFailure,pow_succ]
      have hs := mul_le_mul_of_nonneg_left ih.1 (show 0≤1-rate z c by linarith)
      have hd := mul_le_mul_of_nonneg_left ih.2
        (mul_nonneg a0.1 (sub_nonneg.mpr (le_of_lt f0.2)))
      have hu := mul_nonneg (mul_nonneg a0.1 (le_of_lt f0.1)) (vanillaFailure_nonneg c η t (z+η))
      have hm := mul_le_mul_of_nonneg_right row0 hr
      dsimp only [forward] at *
      nlinarith [hs,hd,hu,hm]
    · rw [vanillaFailure,pow_succ,show z-η+η=z by ring]
      have hs := mul_le_mul_of_nonneg_left ih.2 (show 0≤1-rate (z-η) c by linarith)
      have hu := mul_le_mul_of_nonneg_left ih.1 (mul_nonneg a1.1 (le_of_lt f1.1))
      have hd := mul_nonneg (mul_nonneg a1.1 (sub_nonneg.mpr (le_of_lt f1.2)))
        (vanillaFailure_nonneg c η t (z-η-η))
      have hm := mul_le_mul_of_nonneg_right row1 hr
      dsimp only [forward] at *
      nlinarith [hs,hd,hu,hm]

def path (η z : ℝ) : ℕ → ℝ
  | 0 => z
  | n+1 => advance η (path η z n)

theorem path_growth {z η : ℝ} (hz : 0<z) (hη : 0<η) (n : ℕ) :
    z+(n:ℝ)*(η*drift z) ≤ path η z n := by
  have hd := (drift_bounds hz).1
  induction n with
  | zero => simp [path]
  | succ n ih =>
    have hn : (0:ℝ)≤n := Nat.cast_nonneg n
    have hbase : z≤path η z n := by nlinarith [mul_nonneg hn (le_of_lt (mul_pos hη hd))]
    have hm := mul_le_mul_of_nonneg_left (drift_mono hbase) (le_of_lt hη)
    simp only [path,advance,Nat.cast_add,Nat.cast_one]
    nlinarith

theorem path_step_le {z η : ℝ} (hz : 0<z) (hη : 0<η) (n : ℕ) :
    path η z n≤path η z (n+1) := by
  have hg := path_growth hz hη n
  have hb : z≤path η z n := by
    have := mul_nonneg (Nat.cast_nonneg n) (le_of_lt (mul_pos hη (drift_bounds hz).1))
    linarith
  have hd := (drift_bounds (show 0<path η z n by linarith)).1
  dsimp [path,advance]; nlinarith

theorem path_mono {z η : ℝ} (hz : 0<z) (hη : 0<η) : Monotone (path η z) :=
  monotone_nat_of_le_succ (path_step_le hz hη)

theorem path_crosses {z c η : ℝ} (h : TrainingSetup z c η) : ∃ n, c<path η z n := by
  have hb := mul_pos h.eta_pos (drift_bounds (train_pos h).1).1
  obtain ⟨n,hn⟩ := exists_nat_gt ((c-z)/(η*drift z))
  refine ⟨n,?_⟩
  have ht := (div_lt_iff₀ hb).mp hn
  have hg := path_growth (train_pos h).1 h.eta_pos n
  nlinarith

theorem exactFailure_above {z c η : ℝ} (hz : 0<z) (hc : 0≤c) (hzc : c<z) (hη : 0<η) :
    ∀ t, exactFailure c η t z=0 := by
  intro t
  induction t generalizing z with
  | zero => norm_num [exactFailure,accuracy_high hz hc hzc]
  | succ t ih =>
    have hd := mul_pos hη (drift_bounds hz).1
    have ha : z<advance η z := by dsimp [advance]; linarith
    rw [exactFailure,ih hz hzc,ih (by linarith) (by linarith)]
    ring

/-- A conservative exponentially decaying bound, valid along the changing path. -/
theorem exact_training_bound {z c η : ℝ} (h : TrainingSetup z c η)
    (L : ℕ) (hL : c<path η z L) (hpre : ∀ k<L, path η z k≤c) :
    ∀ t k, k<L → exactFailure c η t (path η z k) ≤ (16:ℝ)^(L-k)*(7/12:ℝ)^t := by
  have hz := (train_pos h).1
  have hc := (train_pos h).2
  have hbase (k : ℕ) : z≤path η z k := by
    simpa only [path] using path_mono hz h.eta_pos (Nat.zero_le k)
  intro t
  induction t with
  | zero =>
    intro k hk
    have hw : (1:ℝ)≤16^(L-k) := one_le_pow₀ (by norm_num)
    simp only [exactFailure,pow_zero,mul_one]
    split_ifs <;> linarith
  | succ t ih =>
    intro k hk
    have ha := rate_bounds (path η z k) c
    have hal := rate_lower (show 0≤path η z k by linarith [hbase k]) (hpre k hk) h.exp_bound
    have hw : (0:ℝ)≤16^(L-k) := by positivity
    have hq : (0:ℝ)≤(7/12)^t := by positivity
    have hs := mul_le_mul_of_nonneg_left (ih k hk) (show 0≤1-rate (path η z k) c by linarith)
    have hn : exactFailure c η t (path η z (k+1)) ≤ (16:ℝ)^(L-k)/16*(7/12:ℝ)^t := by
      by_cases hk1 : k+1<L
      · have hp : (16:ℝ)^(L-k) = 16^(L-(k+1))*16 := by
          rw [show L-k=L-(k+1)+1 by omega,pow_succ]
        rw [hp]; convert ih (k+1) hk1 using 1 <;> ring
      · have hlk : L≤k+1 := by omega
        have hh : c<path η z (k+1) := lt_of_lt_of_le hL (path_mono hz h.eta_pos hlk)
        rw [exactFailure_above (by linarith [hbase (k+1)]) (le_of_lt hc) hh h.eta_pos]
        positivity
    have hn' := mul_le_mul_of_nonneg_left hn ha.1
    have hm := mul_nonneg (show 0≤rate (path η z k) c-4/9 by linarith) (mul_nonneg hw hq)
    rw [exactFailure,pow_succ]
    change (1-rate (path η z k) c)*exactFailure c η t (path η z k) +
      rate (path η z k) c*exactFailure c η t (path η z (k+1)) ≤ _
    nlinarith [hs,hn',hm]


theorem ratio_growth (t : ℕ) : 1+(t:ℝ)/35 ≤ (36/35:ℝ)^t := by
  induction t with
  | zero => norm_num
  | succ t ih =>
    rw [pow_succ]; push_cast
    calc
      1+((t:ℝ)+1)/35 ≤ (1+(t:ℝ)/35)*(36/35) := by have := Nat.cast_nonneg (α := ℝ) t; nlinarith
      _ ≤ _ := mul_le_mul_of_nonneg_right ih (by norm_num)

theorem geometric_separation (L t : ℕ) (ht : (35:ℝ)*16^L < t) :
    (16:ℝ)^L*(7/12:ℝ)^t < (3/5:ℝ)^t := by
  have hq : 0<(7/12:ℝ)^t := by positivity
  have hk : (16:ℝ)^L < 1+(t:ℝ)/35 := by linarith
  calc
    _ < (1+(t:ℝ)/35)*(7/12:ℝ)^t := mul_lt_mul_of_pos_right hk hq
    _ ≤ (36/35:ℝ)^t*(7/12:ℝ)^t := mul_le_mul_of_nonneg_right (ratio_growth t) (le_of_lt hq)
    _ = _ := by rw [← mul_pow]; norm_num

/-- Actual terminal success, not merely a bound on gradient variance. All model
sampling is recomputed along each trajectory. The horizon bound is conservative. -/
theorem training_advantage {z c η : ℝ} (h : TrainingSetup z c η) :
    ∃ T0 : ℕ, ∀ T : ℕ, T0≤T →
      1-sampledFailure false c η T z < 1-sampledFailure true c η T z := by
  let L := Nat.find (path_crosses h)
  have hL : c<path η z L := Nat.find_spec (path_crosses h)
  have hpre : ∀ k<L, path η z k≤c := by
    intro k hk; exact le_of_not_gt (Nat.find_min (path_crosses h) hk)
  have hLpos : 0<L := by
    by_contra hn
    have hl0 : L=0 := by omega
    rw [hl0,path] at hL; linarith [h.threshold]
  obtain ⟨T0,hT0⟩ := exists_nat_gt ((35:ℝ)*16^L)
  refine ⟨T0,?_⟩
  intro T hT
  have hcast : (T0:ℝ)≤T := by exact_mod_cast hT
  have hsep := geometric_separation L T (lt_of_lt_of_le hT0 hcast)
  have he := exact_training_bound h L hL hpre T 0 hLpos
  simp only [path,Nat.sub_zero] at he
  have hv := (vanilla_survival h T).1
  rw [sampled_vanilla,sampled_exact]
  linarith


/-- The previously discussed numerical configuration satisfies all family assumptions. -/
theorem example_setup : TrainingSetup (1/2) (13/20) (1/10) := by
  have he := Real.exp_bound' (x := (13:ℝ)/20) (by norm_num) (by norm_num) (n := 3) (by norm_num)
  norm_num [Finset.sum_range_succ,Nat.factorial] at he
  refine ⟨by norm_num,by norm_num,by norm_num,?_⟩
  linarith

theorem example_eventual_advantage : ∃ T0 : ℕ, ∀ T : ℕ, T0≤T →
    1-sampledFailure false (13/20) (1/10) T (1/2) <
      1-sampledFailure true (13/20) (1/10) T (1/2) := training_advantage example_setup

#print axioms example_setup
#print axioms example_eventual_advantage

#print axioms training_advantage
#print axioms exact_training_bound
#print axioms vanilla_survival
#print axioms sampled_exact
#print axioms sampled_vanilla
#print axioms sampledFailure_bounds
end
end OrbitEscape
