import OrbitEscapeGuarantee
namespace OrbitEscape
open OrbitSGD OrbitNLL
noncomputable section

/-- Probability of a mixed-reward pair, averaged over the four inputs. -/
def rate (z c : ℝ) : ℝ := dataAvg (fun i =>
  2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))
def forward (z : ℝ) : ℝ := sigmoid (2*z)
def advance (η z : ℝ) : ℝ := z+η*drift z

theorem dataAvg_nonneg {f : Input → ℝ} (h : ∀ i, 0≤f i) : 0≤dataAvg f := by
  unfold dataAvg; exact div_nonneg (Finset.sum_nonneg (fun i _ => h i)) (by norm_num)

theorem dataAvg_mono {f g : Input → ℝ} (h : ∀ i, f i≤g i) : dataAvg f≤dataAvg g := by
  unfold dataAvg; exact div_le_div_of_nonneg_right (Finset.sum_le_sum (fun i _ => h i)) (by norm_num)

theorem rate_bounds (z c : ℝ) : 0≤rate z c ∧ rate z c≤1/2 := by
  have hp i := success_bounds (sigmoid_bounds (z+offset c i)) (sigmoid_bounds (z-offset c i))
  constructor
  · apply dataAvg_nonneg; intro i
    exact mul_nonneg (mul_nonneg (by norm_num) (le_of_lt (hp i).1)) (by exact sub_nonneg.mpr (le_of_lt (hp i).2))
  · calc
      rate z c ≤ dataAvg (fun _ => (1:ℝ)/2) := by
        apply dataAvg_mono; intro i; nlinarith [_root_.sq_nonneg (success (U z c i) (V z c i)-1/2)]
      _ = _ := dataAvg_const _

theorem sigmoid_mono {x y : ℝ} (h : x≤y) : sigmoid x≤sigmoid y := by
  have hx := Real.exp_pos x; have hy := Real.exp_pos y
  have hxy := Real.exp_le_exp.mpr h
  unfold sigmoid
  apply (div_le_div_iff₀ (by linarith) (by linarith)).2
  nlinarith

theorem drift_mono {x y : ℝ} (h : x≤y) : drift x≤drift y := by
  have := sigmoid_mono (show 2*x≤2*y by linarith)
  unfold drift; linarith

theorem sigmoid_thirds {c x : ℝ} (hc : Real.exp c≤2) (hx : -c≤x ∧ x≤c) :
    1/3≤sigmoid x ∧ sigmoid x≤2/3 := by
  have he := Real.exp_pos x
  have hi : Real.exp x≤2 := (Real.exp_le_exp.mpr hx.2).trans hc
  have hl : 1/2≤Real.exp x := by
    have hneg := Real.exp_le_exp.mpr hx.1
    rw [Real.exp_neg] at hneg
    have hcp := Real.exp_pos c
    have hr : (1:ℝ)/2 ≤ (Real.exp c)⁻¹ := by
      rw [← one_div]; apply (le_div_iff₀ hcp).2; linarith
    exact hr.trans hneg
  unfold sigmoid
  constructor
  · apply (le_div_iff₀ (by linarith : 0<1+Real.exp x)).2; linarith
  · apply (div_le_iff₀ (by linarith : 0<1+Real.exp x)).2; linarith

theorem rate_lower {z c : ℝ} (hz : 0≤z) (hzc : z≤c) (hc : Real.exp c≤2) :
    4/9≤rate z c := by
  calc
    (4:ℝ)/9 = dataAvg (fun _ => (4:ℝ)/9) := (dataAvg_const _).symm
    _ ≤ rate z c := by
      apply dataAvg_mono; intro i
      have ho : 0≤offset c i ∧ offset c i≤c := by
        unfold offset; split_ifs <;> constructor <;> linarith
      have hv := sigmoid_thirds hc (show -c≤z-offset c i ∧ z-offset c i≤c by constructor <;> linarith)
      have hu := sigmoid_bounds (z+offset c i)
      have hp : 1/3≤success (U z c i) (V z c i) ∧ success (U z c i) (V z c i)≤2/3 := by
        dsimp [U,V,success]
        constructor <;> nlinarith [mul_nonneg (le_of_lt hu.1) (sub_nonneg.mpr hv.1),
          mul_nonneg (le_of_lt hu.1) (sub_nonneg.mpr hv.2),
          mul_nonneg (sub_nonneg.mpr (le_of_lt hu.2)) (sub_nonneg.mpr hv.1),
          mul_nonneg (sub_nonneg.mpr (le_of_lt hu.2)) (sub_nonneg.mpr hv.2)]
      nlinarith [mul_nonneg (sub_nonneg.mpr hp.1) (sub_nonneg.mpr hp.2)]

theorem forward_upper {z c : ℝ} (hzc : z≤c) (hc : Real.exp c≤2) : forward z≤4/5 := by
  have hpos := Real.exp_pos z
  have hz := (Real.exp_le_exp.mpr hzc).trans hc
  have he : Real.exp (2*z)≤4 := by
    rw [show 2*z=z+z by ring, Real.exp_add]; nlinarith
  have hepos := Real.exp_pos (2*z)
  unfold forward sigmoid
  apply (div_le_iff₀ (by linarith : 0<1+Real.exp (2*z))).2; linarith


/-- The transition operator sums the actual input and K=2 world draws. -/
def sampledKernel (z c η : ℝ) (s : Input → World → ℝ) (f : ℝ → ℝ) : ℝ :=
  dataAvg (fun i => avg (law (U z c i) (V z c i)) (fun x => f (step z η (s i) x)))

theorem exact_pair_kernel {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1)
    (z η : ℝ) (f : ℝ → ℝ) :
    avg (law u v) (fun x => f (step z η (orbit u v) x)) =
      (1-2*success u v*(1-success u v))*f z +
      (2*success u v*(1-success u v))*f (z+η*delta u v) := by
  simp only [step, grad_orbit hu hv, avg, Fintype.sum_prod_type, Fintype.sum_bool]
  simp [mixed, reward, law, q, bern, success]; ring

theorem raw_pair_kernel (u v z η : ℝ) (f : ℝ → ℝ) :
    avg (law u v) (fun x => f (step z η (score u v) x)) =
      (1-2*success u v*(1-success u v))*f z +
      2*u*v*(1-success u v)*f (z+η) +
      2*(1-u)*(1-v)*(1-success u v)*f (z-η) := by
  simp only [step, grad_raw, avg, Fintype.sum_prod_type, Fintype.sum_bool]
  simp [good, mixed, reward, law, q, bern, success]; ring

theorem orientation_identity (z b : ℝ) :
    sigmoid (z+b)*sigmoid (z-b) = success (sigmoid (z+b)) (sigmoid (z-b))*forward z ∧
    (1-sigmoid (z+b))*(1-sigmoid (z-b)) =
      success (sigmoid (z+b)) (sigmoid (z-b))*(1-forward z) := by
  have hd := div_mul_cancel₀ (sigmoid (z+b)*sigmoid (z-b)-(1-sigmoid (z+b))*(1-sigmoid (z-b)))
    (ne_of_gt (success_bounds (sigmoid_bounds (z+b)) (sigmoid_bounds (z-b))).1)
  change delta (sigmoid (z+b)) (sigmoid (z-b))*success (sigmoid (z+b)) (sigmoid (z-b)) = _ at hd
  rw [delta_sigmoid] at hd
  have hp : success (sigmoid (z+b)) (sigmoid (z-b)) =
    sigmoid (z+b)*sigmoid (z-b)+(1-sigmoid (z+b))*(1-sigmoid (z-b)) := rfl
  change (2*forward z-1)*success (sigmoid (z+b)) (sigmoid (z-b)) = _ at hd
  constructor <;> nlinarith [hd,hp]

theorem exact_kernel (z c η : ℝ) (f : ℝ → ℝ) :
    sampledKernel z c η (exactScores z c) f =
      (1-rate z c)*f z + rate z c*f (advance η z) := by
  unfold sampledKernel exactScores U V
  simp_rw [exact_pair_kernel (sigmoid_bounds _) (sigmoid_bounds _), delta_sigmoid]
  have he (i : Input) :
      (1-2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f z +
      (2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f (advance η z) =
      f z + (f (advance η z)-f z)*(2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i))) := by ring
  change dataAvg (fun i => (1-2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f z +
      (2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f (advance η z)) = _
  simp_rw [he]; rw [dataAvg_add, dataAvg_const, dataAvg_mul]
  change f z+(f (advance η z)-f z)*rate z c = _; ring

theorem vanilla_kernel (z c η : ℝ) (f : ℝ → ℝ) :
    sampledKernel z c η (rawScores z c) f =
      (1-rate z c)*f z + rate z c*forward z*f (z+η) +
      rate z c*(1-forward z)*f (z-η) := by
  unfold sampledKernel rawScores
  simp_rw [raw_pair_kernel]
  have he (i : Input) :
      (1-2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f z +
      2*U z c i*V z c i*(1-success (U z c i) (V z c i))*f (z+η) +
      2*(1-U z c i)*(1-V z c i)*(1-success (U z c i) (V z c i))*f (z-η) =
      f z + (forward z*f (z+η)+(1-forward z)*f (z-η)-f z)*
        (2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i))) := by
    have h := orientation_identity z (offset c i)
    change U z c i*V z c i = success (U z c i) (V z c i)*forward z ∧
      (1-U z c i)*(1-V z c i) = success (U z c i) (V z c i)*(1-forward z) at h
    calc
      _ = (1-2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)))*f z +
        2*(U z c i*V z c i)*(1-success (U z c i) (V z c i))*f (z+η) +
        2*((1-U z c i)*(1-V z c i))*(1-success (U z c i) (V z c i))*f (z-η) := by ring
      _ = _ := by rw [h.1,h.2]; ring
  simp_rw [he]; rw [dataAvg_add, dataAvg_const, dataAvg_mul]
  change f z+_*rate z c = _; ring

/-- Terminal accuracy failure after t actual SGD updates; no absorption is imposed. -/
def exactFailure (c η : ℝ) : ℕ → ℝ → ℝ
  | 0,z => if accuracy z c≤7/10 then 1 else 0
  | t+1,z => (1-rate z c)*exactFailure c η t z + rate z c*exactFailure c η t (advance η z)
def vanillaFailure (c η : ℝ) : ℕ → ℝ → ℝ
  | 0,z => if accuracy z c≤7/10 then 1 else 0
  | t+1,z => (1-rate z c)*vanillaFailure c η t z +
      rate z c*forward z*vanillaFailure c η t (z+η) +
      rate z c*(1-forward z)*vanillaFailure c η t (z-η)

theorem vanillaFailure_nonneg (c η : ℝ) : ∀ t z, 0≤vanillaFailure c η t z := by
  intro t; induction t with
  | zero => intro z; simp only [vanillaFailure]; split_ifs <;> norm_num
  | succ t ih =>
    intro z; have ha := rate_bounds z c; have hh := sigmoid_bounds (2*z)
    have hf : 0≤forward z := le_of_lt hh.1
    have hf' : 0≤1-forward z := sub_nonneg.mpr (le_of_lt hh.2)
    have ha' : 0≤1-rate z c := by linarith
    simp only [vanillaFailure]
    exact add_nonneg (add_nonneg (mul_nonneg ha' (ih z))
      (mul_nonneg (mul_nonneg ha.1 hf) (ih (z+η))))
      (mul_nonneg (mul_nonneg ha.1 hf') (ih (z-η)))


/-- Recursive expectation over fresh input/world draws at each current parameter. -/
def sampledFailure (useOrbit : Bool) (c η : ℝ) : ℕ → ℝ → ℝ
  | 0,z => if accuracy z c≤7/10 then 1 else 0
  | t+1,z => sampledKernel z c η (if useOrbit then exactScores z c else rawScores z c)
      (sampledFailure useOrbit c η t)

theorem sampled_exact (c η : ℝ) : ∀ t, sampledFailure true c η t = exactFailure c η t := by
  intro t; induction t with
  | zero => rfl
  | succ t ih => funext z; simp only [sampledFailure,if_true,ih,exact_kernel,exactFailure]

theorem sampled_vanilla (c η : ℝ) : ∀ t, sampledFailure false c η t = vanillaFailure c η t := by
  intro t; induction t with
  | zero => rfl
  | succ t ih => funext z; simp only [sampledFailure,Bool.false_eq_true,if_false,ih,vanilla_kernel,vanillaFailure]

theorem sampledKernel_const (z c η : ℝ) (s : Input → World → ℝ) (a : ℝ) :
    sampledKernel z c η s (fun _ => a)=a := by
  unfold sampledKernel
  simp_rw [avg_const _ (law_sum _ _)]
  exact dataAvg_const a

theorem sampledKernel_mono (z c η : ℝ) (s : Input → World → ℝ) {f g : ℝ → ℝ}
    (h : ∀ x, f x≤g x) : sampledKernel z c η s f≤sampledKernel z c η s g := by
  apply dataAvg_mono; intro i
  apply avg_mono
  · intro x
    exact le_of_lt (mul_pos (q_pos (sigmoid_bounds _) (sigmoid_bounds _) x.1)
      (q_pos (sigmoid_bounds _) (sigmoid_bounds _) x.2))
  · intro x; exact h _

theorem sampledFailure_bounds (b : Bool) (c η : ℝ) : ∀ t z, 0≤sampledFailure b c η t z ∧ sampledFailure b c η t z≤1 := by
  intro t; induction t with
  | zero => intro z; simp only [sampledFailure]; split_ifs <;> norm_num
  | succ t ih =>
    intro z; constructor
    · calc
        0 = sampledKernel z c η (if b then exactScores z c else rawScores z c) (fun _ => 0) := (sampledKernel_const _ _ _ _ _).symm
        _ ≤ sampledFailure b c η (t+1) z := sampledKernel_mono _ _ _ _ (fun x => (ih x).1)
    · calc
        sampledFailure b c η (t+1) z ≤ sampledKernel z c η (if b then exactScores z c else rawScores z c) (fun _ => 1) := sampledKernel_mono _ _ _ _ (fun x => (ih x).2)
        _ = 1 := sampledKernel_const _ _ _ _ _

end
end OrbitEscape
