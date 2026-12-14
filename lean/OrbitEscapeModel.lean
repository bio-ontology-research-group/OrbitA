import OrbitEscape
namespace OrbitEscape
noncomputable section

def sigmoid (z : ℝ) : ℝ := Real.exp z / (1+Real.exp z)

theorem sigmoid_bounds (z : ℝ) : 0 < sigmoid z ∧ sigmoid z < 1 := by
  have he := Real.exp_pos z
  dsimp [sigmoid]
  constructor
  · exact div_pos he (by linarith)
  · apply (div_lt_one (by linarith : 0 < 1+Real.exp z)).2; linarith

theorem sigmoid_half (z : ℝ) : 1/2 < sigmoid z ↔ 0 < z := by
  have he := Real.exp_pos z
  dsimp [sigmoid]
  rw [lt_div_iff₀ (by linarith : 0 < 1+Real.exp z)]
  have hx : 1 < Real.exp z ↔ 0 < z := by simpa using (Real.exp_lt_exp (x := 0) (y := z))
  constructor
  · intro h; exact hx.mp (by linarith)
  · intro h; have := hx.mpr h; linarith

theorem sigmoid_lt_half (z : ℝ) : sigmoid z < 1/2 ↔ z < 0 := by
  have he := Real.exp_pos z
  dsimp [sigmoid]
  rw [div_lt_iff₀ (by linarith : 0 < 1+Real.exp z)]
  have hx : Real.exp z < 1 ↔ z < 0 := by simpa using (Real.exp_lt_exp (x := z) (y := 0))
  constructor
  · intro h; exact hx.mp (by linarith)
  · intro h; have := hx.mpr h; linarith

def drift (z : ℝ) : ℝ := 2*sigmoid (2*z)-1

theorem drift_bounds {z : ℝ} (hz : 0<z) : 0 < drift z ∧ drift z < 1 := by
  have := (sigmoid_half (2*z)).2 (by linarith)
  have := (sigmoid_bounds (2*z)).2
  dsimp [drift]; constructor <;> linarith

theorem delta_sigmoid (z c : ℝ) : delta (sigmoid (z+c)) (sigmoid (z-c)) = drift z := by
  have h1 := Real.exp_pos (z+c)
  have h2 := Real.exp_pos (z-c)
  have h3 := Real.exp_pos (2*z)
  have he : Real.exp (z+c)*Real.exp (z-c) = Real.exp (2*z) := by
    rw [← Real.exp_add]; congr 1; ring
  have hd := div_mul_cancel₀ (sigmoid (z+c)*sigmoid (z-c) -
    (1-sigmoid (z+c))*(1-sigmoid (z-c)))
    (ne_of_gt (success_bounds (sigmoid_bounds (z+c)) (sigmoid_bounds (z-c))).1)
  change delta (sigmoid (z+c)) (sigmoid (z-c)) * success (sigmoid (z+c)) (sigmoid (z-c)) = _ at hd
  apply (mul_right_cancel₀ (ne_of_gt (success_bounds (sigmoid_bounds (z+c)) (sigmoid_bounds (z-c))).1))
  rw [hd]
  dsimp [success, drift, sigmoid]
  field_simp
  simp only [mul_comm z 2] at *
  nlinarith [he]

/-- Input = (target equality label, offset flag). All four inputs are equally likely.
The unequal-label feature negates the second logit; this is fixed input structure. -/
abbrev Input := Bool × Bool
def offset (c : ℝ) (i : Input) : ℝ := if i.2 then c else 0
def equalityProb (z c : ℝ) (i : Input) : ℝ :=
  let u := sigmoid (z+offset c i)
  let v := sigmoid (z-offset c i)
  if i.1 then success u v else 1-success u v

def correct (z c : ℝ) (i : Input) : Bool :=
  decide ((decide (1/2 < equalityProb z c i)) = i.1)
def accuracy (z c : ℝ) : ℝ :=
  (∑ i : Input, if correct z c i then (1:ℝ) else 0) / 4

theorem success_above_half {z c : ℝ} (hz : 0<z) (hc : 0≤c) (hzc : c<z) :
    1/2 < success (sigmoid (z+c)) (sigmoid (z-c)) := by
  have hu := (sigmoid_half (z+c)).2 (by linarith)
  have hv := (sigmoid_half (z-c)).2 (by linarith)
  have := mul_pos (sub_pos.mpr hu) (sub_pos.mpr hv)
  dsimp [success]; nlinarith

theorem success_below_half {z c : ℝ} (hz : 0<z) (hc : z<c) :
    success (sigmoid (z+c)) (sigmoid (z-c)) < 1/2 := by
  have hu := (sigmoid_half (z+c)).2 (by linarith)
  have hv := (sigmoid_lt_half (z-c)).2 (by linarith)
  have := mul_neg_of_pos_of_neg (sub_pos.mpr hu) (sub_neg.mpr hv)
  dsimp [success]; nlinarith

theorem accuracy_low {z c : ℝ} (hz : 0<z) (hc : z<c) : accuracy z c = 1/2 := by
  have h0 := success_above_half hz (le_refl (0:ℝ)) hz
  have h1 := success_below_half hz hc
  have h0' : ¬1/2 < 1-success (sigmoid (z+0)) (sigmoid (z-0)) := by linarith
  have h1' : 1/2 < 1-success (sigmoid (z+c)) (sigmoid (z-c)) := by linarith
  unfold accuracy
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool]
  simp only [add_zero, sub_zero] at h0 h0'
  simp [correct, equalityProb, offset,
    h0, h1', not_lt.mpr (le_of_lt h1), h0']
  split_ifs <;> norm_num at * <;> linarith

theorem accuracy_high {z c : ℝ} (hz : 0<z) (hc : 0≤c) (hzc : c<z) : accuracy z c = 1 := by
  have h0 := success_above_half hz (le_refl (0:ℝ)) hz
  have h1 := success_above_half hz hc hzc
  have h0' : ¬1/2 < 1-success (sigmoid (z+0)) (sigmoid (z-0)) := by linarith
  have h1' : ¬1/2 < 1-success (sigmoid (z+c)) (sigmoid (z-c)) := by linarith
  unfold accuracy
  rw [Fintype.sum_prod_type]
  simp only [Fintype.sum_bool]
  simp only [add_zero, sub_zero] at h0 h0'
  simp [correct, equalityProb, offset,
    h0, h1, h0', h1']
  split_ifs <;> norm_num at * <;> linarith


theorem sigmoid_derivative (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1-sigmoid z)) z := by
  have hp := Real.exp_pos z
  have hh := (Real.hasDerivAt_exp z).div ((hasDerivAt_const z (1:ℝ)).add (Real.hasDerivAt_exp z))
    (show 1+Real.exp z ≠ 0 by linarith)
  convert hh using 1
  dsimp [sigmoid]
  field_simp
  ring

theorem bern_derivative (z c : ℝ) (b : Bool) :
    HasDerivAt (fun t => OrbitNLL.bern (sigmoid (t+c)) b)
      (OrbitNLL.bern (sigmoid (z+c)) b * (OrbitNLL.ind b - sigmoid (z+c))) z := by
  have hh := (sigmoid_derivative (z+c)).comp z ((hasDerivAt_id z).add_const c)
  simp only [mul_one] at hh
  cases b
  · convert (hasDerivAt_const z (1:ℝ)).sub hh using 1 <;>
      simp [OrbitNLL.bern, OrbitNLL.ind] <;> ring
  · simpa [OrbitNLL.bern, OrbitNLL.ind] using hh

/-- The displayed scalar score really is dq/dz divided by q. -/
theorem probability_derivative (z c : ℝ) (w : World) :
    HasDerivAt (fun t => q (sigmoid (t+c)) (sigmoid (t-c)) w)
      (q (sigmoid (z+c)) (sigmoid (z-c)) w * score (sigmoid (z+c)) (sigmoid (z-c)) w) z := by
  have hh := (bern_derivative z c w.1).mul (bern_derivative z (-c) w.2)
  simp only [← sub_eq_add_neg] at hh
  convert hh using 1
  dsimp [q, score]; ring

/-- Coordinate change for unequal-label inputs: complement the second latent bit. -/
def canonical (y : Bool) (w : World) : World := (w.1, if y then w.2 else !w.2)

theorem canonical_involution (y : Bool) (w : World) : canonical y (canonical y w) = w := by
  rcases w with ⟨a,b⟩; cases y <;> cases b <;> rfl

theorem canonical_reward (y : Bool) (w : World) :
    reward (canonical y w) = decide (reward w = y) := by
  rcases w with ⟨a,b⟩; cases y <;> cases a <;> cases b <;> rfl

theorem sigmoid_neg (z : ℝ) : sigmoid (-z) = 1-sigmoid z := by
  have hp := Real.exp_pos z
  dsimp [sigmoid]; rw [Real.exp_neg]
  field_simp; ring

theorem canonical_probability (z c : ℝ) (y : Bool) (w : World) :
    q (sigmoid (z+c)) (sigmoid (if y then z-c else -(z-c))) w =
      q (sigmoid (z+c)) (sigmoid (z-c)) (canonical y w) := by
  cases y <;> rcases w with ⟨a,b⟩ <;> cases b <;>
    simp only [Bool.false_eq_true, Bool.coe_true, if_false, if_true, sigmoid_neg] <;>
    simp [q, canonical, OrbitNLL.bern]

/-- The classifier uses the equality probability obtained by summing model worlds. -/
theorem equality_probability (z c : ℝ) (i : Input) :
    equalityProb z c i = ∑ w : World,
      q (sigmoid (z+offset c i))
        (sigmoid (if i.1 then z-offset c i else -(z-offset c i))) w *
          (if reward w then 1 else 0) := by
  unfold equalityProb
  rcases i with ⟨a,b⟩; cases a <;>
    simp only [Bool.false_eq_true, Bool.coe_true, if_false, if_true, sigmoid_neg] <;>
    simp [q, reward, OrbitNLL.bern, success,
      Fintype.sum_prod_type, Fintype.sum_bool] <;> ring

end
end OrbitEscape
