import OrbitEscapeModel
namespace OrbitEscape
open OrbitSGD OrbitNLL
open scoped BigOperators
noncomputable section

/-- Ordinary scalar SGD. -/
def step (z η : ℝ) (s : World → ℝ) (x : Pair) : ℝ := z - η * grad s x
/-- Escape is evaluated on the whole balanced four-input dataset. -/
def escapeProb (z c η u v : ℝ) (s : World → ℝ) : ℝ :=
  prob u v (fun x => (7:ℝ)/10 < accuracy (step z η s x) c)

def U (z c : ℝ) (i : Input) : ℝ := sigmoid (z+offset c i)
def V (z c : ℝ) (i : Input) : ℝ := sigmoid (z-offset c i)
def dataAvg (f : Input → ℝ) : ℝ := (∑ i, f i)/4

def vanillaEscape (z c η : ℝ) : ℝ :=
  dataAvg (fun i => escapeProb z c η (U z c i) (V z c i) (score (U z c i) (V z c i)))
def exactEscape (z c η : ℝ) : ℝ :=
  dataAvg (fun i => escapeProb z c η (U z c i) (V z c i) (orbit (U z c i) (V z c i)))
/-- Identity anchor plus one uniform group bit; the SAME bit serves both worlds. -/
def m2Escape (z c η : ℝ) : ℝ :=
  dataAvg (fun i => avg (fun _ : Bool => (1:ℝ)/2)
    (fun b => escapeProb z c η (U z c i) (V z c i) (anchored (U z c i) (V z c i) b)))

structure Setup (z c η : ℝ) : Prop where
  eta_pos : 0<η
  eta_lt : η<z
  threshold_lo : z<c
  threshold_hi : c<z+η*drift z

theorem setup_pos {z c η : ℝ} (h : Setup z c η) : 0<z ∧ 0<c := by
  constructor <;> linarith [h.eta_pos, h.eta_lt, h.threshold_lo]

theorem setup_nonempty {z η : ℝ} (hη : 0<η) (hz : η<z) :
    ∃ c, Setup z c η := by
  have hd := (drift_bounds (show 0<z by linarith)).1
  have hm := mul_pos hη hd
  refine ⟨z+η*drift z/2, ⟨hη,hz,?_,?_⟩⟩ <;> linarith

theorem raw_escape_event {z c η : ℝ} (h : Setup z c η) (u v : ℝ) (x : Pair) :
    ((7:ℝ)/10 < accuracy (step z η (score u v) x) c) ↔ good x := by
  have hz := (setup_pos h).1
  have hc := (setup_pos h).2
  have hd := (drift_bounds hz).2
  have hcstep : c<z+η := by nlinarith [h.threshold_hi, h.eta_pos]
  unfold step
  rw [grad_raw]
  by_cases hg : good x
  · simp only [if_pos hg]
    rw [accuracy_high (by linarith [h.eta_pos]) (le_of_lt hc) (by linarith)]
    norm_num [hg]
  · simp only [if_neg hg]
    by_cases hm : mixed x
    · simp only [if_pos hm]
      rw [accuracy_low (by linarith [h.eta_lt]) (by linarith [h.threshold_lo, h.eta_pos])]
      norm_num [hg]
    · simp only [if_neg hm, mul_zero, sub_zero]
      rw [accuracy_low hz h.threshold_lo]; norm_num [hg]

theorem exact_escape_event {z c η : ℝ} (h : Setup z c η) (i : Input) (x : Pair) :
    ((7:ℝ)/10 < accuracy (step z η (orbit (U z c i) (V z c i)) x) c) ↔ mixed x := by
  have hz := (setup_pos h).1
  have hc := (setup_pos h).2
  unfold step
  dsimp [U, V]
  rw [grad_orbit (sigmoid_bounds _) (sigmoid_bounds _)]
  change (7:ℝ)/10 < accuracy (z-η*(if mixed x then -delta (sigmoid (z+offset c i)) (sigmoid (z-offset c i)) else 0)) c ↔ _
  rw [delta_sigmoid]
  by_cases hm : mixed x
  · simp only [if_pos hm]
    rw [accuracy_high (by nlinarith [h.threshold_hi]) (le_of_lt hc) (by nlinarith [h.threshold_hi])]
    norm_num [hm]
  · simp only [if_neg hm, mul_zero, sub_zero]
    rw [accuracy_low hz h.threshold_lo]; norm_num [hm]

theorem per_input_escape {z c η : ℝ} (h : Setup z c η) (i : Input) :
    escapeProb z c η (U z c i) (V z c i) (score (U z c i) (V z c i)) =
      2*U z c i*V z c i*(1-success (U z c i) (V z c i)) ∧
    escapeProb z c η (U z c i) (V z c i) (orbit (U z c i) (V z c i)) =
      2*success (U z c i) (V z c i)*(1-success (U z c i) (V z c i)) := by
  constructor
  · unfold escapeProb prob
    simp_rw [raw_escape_event h]
    exact prob_good _ _
  · unfold escapeProb prob
    simp_rw [exact_escape_event h]
    exact prob_mixed _ _

theorem per_input_strict {z c η : ℝ} (h : Setup z c η) (i : Input) :
    escapeProb z c η (U z c i) (V z c i) (score (U z c i) (V z c i)) <
    escapeProb z c η (U z c i) (V z c i) (orbit (U z c i) (V z c i)) := by
  rw [(per_input_escape h i).1, (per_input_escape h i).2]
  have hu := (sigmoid_bounds (z+offset c i)).2
  have hv := (sigmoid_bounds (z-offset c i)).2
  have hp := (success_bounds (sigmoid_bounds (z+offset c i)) (sigmoid_bounds (z-offset c i))).2
  have hg : 0 < 2*((1-U z c i)*(1-V z c i))*(1-success (U z c i) (V z c i)) := by
    apply mul_pos
    · apply mul_pos (by norm_num)
      exact mul_pos (by exact sub_pos.mpr hu) (by exact sub_pos.mpr hv)
    · exact sub_pos.mpr hp
  dsimp [success] at *; nlinarith

theorem exact_escape_strict {z c η : ℝ} (h : Setup z c η) :
    vanillaEscape z c η < exactEscape z c η := by
  unfold vanillaEscape exactEscape dataAvg
  apply div_lt_div_of_pos_right _ (by norm_num)
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun i _ => per_input_strict h i)

theorem m2_mixture (z c η : ℝ) :
    m2Escape z c η = (vanillaEscape z c η + exactEscape z c η)/2 := by
  unfold m2Escape vanillaEscape exactEscape dataAvg
  dsimp only [U, V]
  simp only [avg, Fintype.sum_bool, anchored_true,
    anchored_false (sigmoid_bounds _) (sigmoid_bounds _)]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- Main endpoint: from 50% accuracy, exact and anchored M=2 both have strictly
higher actual one-step probability of exceeding 70% than vanilla, at K=2. -/
theorem escape_guarantee {z c η : ℝ} (h : Setup z c η) :
    accuracy z c = 1/2 ∧
    vanillaEscape z c η < m2Escape z c η ∧
    m2Escape z c η < exactEscape z c η := by
  have he := exact_escape_strict h
  rw [m2_mixture]
  exact ⟨accuracy_low (setup_pos h).1 h.threshold_lo, by linarith, by linarith⟩


def dataMean (z c : ℝ) (s : Input → World → ℝ) : ℝ :=
  dataAvg (fun i => expected (U z c i) (V z c i) (s i))
def dataSecond (z c : ℝ) (s : Input → World → ℝ) : ℝ :=
  dataAvg (fun i => second (U z c i) (V z c i) (s i))
def dataVar (z c : ℝ) (s : Input → World → ℝ) : ℝ :=
  dataSecond z c s - (dataMean z c s)^2
def rawScores (z c : ℝ) (i : Input) : World → ℝ := score (U z c i) (V z c i)
def exactScores (z c : ℝ) (i : Input) : World → ℝ := orbit (U z c i) (V z c i)
def m2Mean (z c : ℝ) : ℝ :=
  dataAvg (fun i => avg (fun _ : Bool => (1:ℝ)/2)
    (fun b => expected (U z c i) (V z c i) (anchored (U z c i) (V z c i) b)))
def m2Second (z c : ℝ) : ℝ :=
  dataAvg (fun i => avg (fun _ : Bool => (1:ℝ)/2)
    (fun b => second (U z c i) (V z c i) (anchored (U z c i) (V z c i) b)))
def m2Var (z c : ℝ) : ℝ := m2Second z c - (m2Mean z c)^2


theorem dataAvg_add (f g : Input → ℝ) : dataAvg (fun i => f i+g i) = dataAvg f+dataAvg g := by
  simp [dataAvg, Finset.sum_add_distrib]; ring

theorem dataAvg_sub (f g : Input → ℝ) : dataAvg (fun i => f i-g i) = dataAvg f-dataAvg g := by
  simp [dataAvg, Finset.sum_sub_distrib]; ring

theorem dataAvg_mul (a : ℝ) (f : Input → ℝ) : dataAvg (fun i => a*f i) = a*dataAvg f := by
  simp [dataAvg, ← Finset.mul_sum]; ring

theorem dataAvg_const (a : ℝ) : dataAvg (fun _ => a) = a := by
  norm_num [dataAvg, Fintype.sum_prod_type, Fintype.sum_bool]

/-- Variance over BOTH the randomly chosen input and the pair of model worlds. -/
theorem dataVar_centered (z c : ℝ) (s : Input → World → ℝ) :
    dataVar z c s = dataAvg (fun i => avg (law (U z c i) (V z c i))
      (fun x => (grad (s i) x-dataMean z c s)^2)) := by
  have he (i : Input) : avg (law (U z c i) (V z c i))
      (fun x => (grad (s i) x-dataMean z c s)^2) =
      second (U z c i) (V z c i) (s i) -
      2*dataMean z c s*expected (U z c i) (V z c i) (s i) + (dataMean z c s)^2 := by
    have hf : (fun x => (grad (s i) x-dataMean z c s)^2) =
        (fun x => (grad (s i) x)^2 - 2*dataMean z c s*grad (s i) x + (dataMean z c s)^2) := by
      funext x; ring
    rw [hf, avg_add, avg_sub, avg_mul, avg_const _ (law_sum _ _)]
    rfl
  simp_rw [he]
  rw [dataAvg_add, dataAvg_sub, dataAvg_mul, dataAvg_const]
  change dataSecond z c s - (dataMean z c s)^2 =
    dataSecond z c s - 2*dataMean z c s*dataMean z c s + (dataMean z c s)^2
  ring


/-- Centered variance includes the shared anchored-pool draw as well. -/
theorem m2Var_centered (z c : ℝ) :
    m2Var z c = dataAvg (fun i => avg (fun _ : Bool => (1:ℝ)/2)
      (fun b => avg (law (U z c i) (V z c i))
        (fun x => (grad (anchored (U z c i) (V z c i) b) x-m2Mean z c)^2))) := by
  have he (i : Input) (b : Bool) : avg (law (U z c i) (V z c i))
      (fun x => (grad (anchored (U z c i) (V z c i) b) x-m2Mean z c)^2) =
      second (U z c i) (V z c i) (anchored (U z c i) (V z c i) b) -
      2*m2Mean z c*expected (U z c i) (V z c i) (anchored (U z c i) (V z c i) b) + (m2Mean z c)^2 := by
    have hf : (fun x => (grad (anchored (U z c i) (V z c i) b) x-m2Mean z c)^2) =
        (fun x => (grad (anchored (U z c i) (V z c i) b) x)^2 -
          2*m2Mean z c*grad (anchored (U z c i) (V z c i) b) x + (m2Mean z c)^2) := by
      funext x; ring
    rw [hf, avg_add, avg_sub, avg_mul, avg_const _ (law_sum _ _)]
    rfl
  have hb : ∑ _ : Bool, (1:ℝ)/2 = 1 := by norm_num [Fintype.sum_bool]
  simp_rw [he, avg_add, avg_sub, avg_mul, avg_const _ hb]
  rw [dataAvg_add, dataAvg_sub, dataAvg_mul, dataAvg_const]
  change m2Second z c - (m2Mean z c)^2 = m2Second z c - 2*m2Mean z c*m2Mean z c + (m2Mean z c)^2
  ring

theorem data_equal_mean (z c : ℝ) :
    dataMean z c (exactScores z c) = dataMean z c (rawScores z c) := by
  unfold dataMean exactScores rawScores U V
  simp_rw [equal_mean (sigmoid_bounds _) (sigmoid_bounds _)]

theorem m2_equal_mean (z c : ℝ) : m2Mean z c = dataMean z c (rawScores z c) := by
  unfold m2Mean dataMean rawScores U V
  simp only [avg, Fintype.sum_bool, anchored_true, anchored_false (sigmoid_bounds _) (sigmoid_bounds _)]
  simp_rw [equal_mean (sigmoid_bounds _) (sigmoid_bounds _)]
  congr 1; funext i; ring

theorem m2_second_mixture (z c : ℝ) :
    m2Second z c = (dataSecond z c (rawScores z c)+dataSecond z c (exactScores z c))/2 := by
  unfold m2Second dataSecond rawScores exactScores U V dataAvg
  simp only [avg, Fintype.sum_bool, anchored_true, anchored_false (sigmoid_bounds _) (sigmoid_bounds _)]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

theorem per_input_second_strict {z : ℝ} (hz : 0<z) (c : ℝ) (i : Input) :
    second (U z c i) (V z c i) (orbit (U z c i) (V z c i)) <
    second (U z c i) (V z c i) (score (U z c i) (V z c i)) := by
  unfold U V
  rw [(exact_moments (sigmoid_bounds _) (sigmoid_bounds _)).2, (raw_moments _ _).2, delta_sigmoid]
  have hp := success_bounds (sigmoid_bounds (z+offset c i)) (sigmoid_bounds (z-offset c i))
  have hd := drift_bounds hz
  have hd2 : (drift z)^2 < 1 := by nlinarith
  have hm : 0 < 2*success (sigmoid (z+offset c i)) (sigmoid (z-offset c i))*
      (1-success (sigmoid (z+offset c i)) (sigmoid (z-offset c i))) := by
    exact mul_pos (mul_pos (by norm_num) hp.1) (by linarith [hp.2])
  nlinarith [mul_pos hm (sub_pos.mpr hd2)]

theorem data_variance_strict {z : ℝ} (hz : 0<z) (c : ℝ) :
    dataVar z c (exactScores z c) < dataVar z c (rawScores z c) := by
  unfold dataVar
  rw [data_equal_mean]
  suffices hs : dataSecond z c (exactScores z c) < dataSecond z c (rawScores z c) by linarith
  unfold dataSecond dataAvg exactScores rawScores
  apply div_lt_div_of_pos_right _ (by norm_num)
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun i _ => per_input_second_strict hz c i)

theorem m2_variance_mixture (z c : ℝ) :
    m2Var z c = (dataVar z c (rawScores z c)+dataVar z c (exactScores z c))/2 := by
  unfold m2Var dataVar
  rw [m2_second_mixture, m2_equal_mean, data_equal_mean]
  ring

/-- Equal expected gradients, strictly decreasing actual gradient variances,
and strictly increasing actual escape probabilities, under the explicit margin. -/
theorem full_guarantee {z c η : ℝ} (h : Setup z c η) :
    accuracy z c = 1/2 ∧
    dataMean z c (rawScores z c) = m2Mean z c ∧
    m2Mean z c = dataMean z c (exactScores z c) ∧
    dataVar z c (exactScores z c) < m2Var z c ∧
    m2Var z c < dataVar z c (rawScores z c) ∧
    vanillaEscape z c η < m2Escape z c η ∧
    m2Escape z c η < exactEscape z c η := by
  have he := escape_guarantee h
  have hv := data_variance_strict (setup_pos h).1 c
  have hm := m2_variance_mixture z c
  exact ⟨he.1, (m2_equal_mean z c).symm,
    (m2_equal_mean z c).trans (data_equal_mean z c).symm,
    by linarith, by linarith, he.2.1, he.2.2⟩

#print axioms m2Var_centered
#print axioms flip_involution
#print axioms flip_distinct
#print axioms reward_flip
#print axioms dataVar_centered
#print axioms canonical_probability
#print axioms canonical_reward
#print axioms canonical_involution
#print axioms full_guarantee
#print axioms probability_derivative
#print axioms equality_probability
#print axioms escape_guarantee
#print axioms setup_nonempty
end
end OrbitEscape
