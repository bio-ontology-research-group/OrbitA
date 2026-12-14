import OrbitNLL
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! A one-step, K=2, scalar SGD separation. All probabilities below are finite
sums over the actual pair of sampled worlds (and one shared anchored pool bit).
This is a toy existence theorem, not a theorem about benchmark training. -/
namespace OrbitEscape
open OrbitSGD OrbitNLL
open scoped BigOperators
noncomputable section
abbrev World := Bool × Bool
abbrev Pair := World × World

def q (u v : ℝ) (w : World) : ℝ := bern u w.1 * bern v w.2
def reward (w : World) : Bool := decide (w.1 = w.2)
def score (u v : ℝ) (w : World) : ℝ := ind w.1 + ind w.2 - u - v
def flip (w : World) : World := (!w.1, !w.2)
def orbit (u v : ℝ) (w : World) : ℝ :=
  (q u v w * score u v w + q u v (flip w) * score u v (flip w)) /
    (q u v w + q u v (flip w))
def anchored (u v : ℝ) (b : Bool) (w : World) : ℝ :=
  let w' := if b then flip w else w
  (q u v w * score u v w + q u v w' * score u v w') / (q u v w + q u v w')
def grad (s : World → ℝ) (x : Pair) : ℝ := G reward s 2 (x.1, (x.2, ()))
def law (u v : ℝ) (x : Pair) : ℝ := q u v x.1 * q u v x.2
def prob (u v : ℝ) (event : Pair → Prop) [DecidablePred event] : ℝ :=
  avg (law u v) (fun x => if event x then 1 else 0)
def success (u v : ℝ) : ℝ := u*v+(1-u)*(1-v)
def delta (u v : ℝ) : ℝ := (u*v-(1-u)*(1-v)) / success u v
def mixed (x : Pair) : Prop := reward x.1 ≠ reward x.2
instance : DecidablePred mixed := fun _ => inferInstanceAs (Decidable (_ ≠ _))
def good (x : Pair) : Prop :=
  (x.1 = (true,true) ∧ reward x.2 = false) ∨
  (x.2 = (true,true) ∧ reward x.1 = false)
instance : DecidablePred good := fun _ => inferInstanceAs (Decidable (_ ∨ _))


theorem flip_involution (w : World) : flip (flip w) = w := by
  rcases w with ⟨a,b⟩; cases a <;> cases b <;> rfl

theorem flip_distinct (w : World) : flip w ≠ w := by
  rcases w with ⟨a,b⟩; cases a <;> cases b <;> decide

theorem reward_flip (w : World) : reward (flip w) = reward w := by
  rcases w with ⟨a,b⟩; cases a <;> cases b <;> rfl

theorem q_pos {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) (w : World) :
    0 < q u v w := by
  obtain ⟨hu0,hu1⟩ := hu; obtain ⟨hv0,hv1⟩ := hv
  have hu2 : 0 < 1-u := by linarith
  have hv2 : 0 < 1-v := by linarith
  rcases w with ⟨a,b⟩; cases a <;> cases b <;> simp [q, bern] <;> positivity

theorem q_sum (u v : ℝ) : ∑ w, q u v w = 1 := by
  simp [q, bern, Fintype.sum_prod_type, Fintype.sum_bool]; ring

theorem law_sum (u v : ℝ) : ∑ x, law u v x = 1 := by
  suffices h : avg (law u v) (fun _ => 1) = 1 by simpa [avg] using h
  rw [show law u v = fun x : World × World => q u v x.1*q u v x.2 from rfl, avg_prod_iter]
  simp [avg, q_sum, ← Finset.mul_sum]

theorem success_bounds {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) :
    0 < success u v ∧ success u v < 1 := by
  have h1 : 0 < u*v := mul_pos hu.1 hv.1
  have h2 : 0 < (1-u)*(1-v) := mul_pos (by linarith) (by linarith)
  have h3 : 0 < u*(1-v) := mul_pos hu.1 (by linarith)
  have h4 : 0 < (1-u)*v := mul_pos (by linarith) hv.1
  dsimp [success]; constructor <;> nlinarith

theorem anchored_false {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) :
    anchored u v false = score u v := by
  funext w; have h := ne_of_gt (q_pos hu hv w)
  dsimp [anchored]; field_simp

theorem anchored_true (u v : ℝ) : anchored u v true = orbit u v := rfl

theorem orbit_formula {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) (w : World) :
    orbit u v w = (if reward w then 1 + delta u v else 1) - u - v := by
  have hd : delta u v * success u v = u*v-(1-u)*(1-v) :=
    div_mul_cancel₀ _ (ne_of_gt (success_bounds hu hv).1)
  unfold orbit
  rw [div_eq_iff (ne_of_gt (add_pos (q_pos hu hv w) (q_pos hu hv (flip w))))]
  rcases w with ⟨a,b⟩; cases a <;> cases b <;>
    simp [q, score, flip, reward, bern, ind] <;>
    dsimp [success] at hd <;> nlinarith [hd]

theorem grad_orbit {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) (x : Pair) :
    grad (orbit u v) x = if mixed x then -delta u v else 0 := by
  rcases x with ⟨⟨a,b⟩,⟨c,d⟩⟩
  simp only [grad, G, lin, OrbitIID.total, coef, cnt, pat]
  simp_rw [orbit_formula hu hv]
  cases a <;> cases b <;> cases c <;> cases d <;>
    norm_num [mixed, reward, ind] <;> ring

theorem prob_mixed (u v : ℝ) : prob u v mixed = 2 * success u v * (1-success u v) := by
  simp [prob, avg, law, q, mixed, reward, bern, Fintype.sum_prod_type, Fintype.sum_bool, success]; ring

theorem prob_good (u v : ℝ) : prob u v good = 2*u*v*(1-success u v) := by
  simp [prob, avg, law, q, good, reward, bern, Fintype.sum_prod_type, Fintype.sum_bool, success]; ring


theorem grad_raw (u v : ℝ) (x : Pair) :
    grad (score u v) x = if good x then -1 else if mixed x then 1 else 0 := by
  rcases x with ⟨⟨a,b⟩,⟨c,d⟩⟩
  cases a <;> cases b <;> cases c <;> cases d <;>
    norm_num [grad, G, lin, OrbitIID.total, coef, cnt, pat, good, mixed, reward, score, ind] <;> ring

def second (u v : ℝ) (s : World → ℝ) : ℝ := avg (law u v) (fun x => (grad s x)^2)
def expected (u v : ℝ) (s : World → ℝ) : ℝ := avg (law u v) (grad s)
def var (u v : ℝ) (s : World → ℝ) : ℝ := second u v s - (expected u v s)^2

theorem raw_moments (u v : ℝ) :
    expected u v (score u v) = -2*(u*v-(1-u)*(1-v))*(1-success u v) ∧
    second u v (score u v) = 2*success u v*(1-success u v) := by
  simp only [expected, second, grad_raw, avg, Fintype.sum_prod_type, Fintype.sum_bool]
  simp [law, q, good, mixed, reward, bern, success]; constructor <;> ring

theorem exact_moments {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) :
    expected u v (orbit u v) = -2*success u v*(1-success u v)*delta u v ∧
    second u v (orbit u v) = 2*success u v*(1-success u v)*(delta u v)^2 := by
  simp only [expected, second, grad_orbit hu hv, avg, Fintype.sum_prod_type, Fintype.sum_bool]
  simp [law, q, mixed, reward, bern, success]; constructor <;> ring

theorem equal_mean {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) :
    expected u v (orbit u v) = expected u v (score u v) := by
  rw [(exact_moments hu hv).1, (raw_moments u v).1]
  have hd : delta u v * success u v = u*v-(1-u)*(1-v) :=
    div_mul_cancel₀ _ (ne_of_gt (success_bounds hu hv).1)
  calc
    _ = -2*(delta u v * success u v)*(1-success u v) := by ring
    _ = _ := by rw [hd]

theorem variance_gap {u v : ℝ} (hu : 0<u ∧ u<1) (hv : 0<v ∧ v<1) :
    var u v (score u v) - var u v (orbit u v) =
      2*success u v*(1-success u v)*(1-(delta u v)^2) := by
  unfold var
  rw [equal_mean hu hv, (raw_moments u v).2, (exact_moments hu hv).2]
  ring

/-- This is the usual centered second moment, not an arbitrary proxy. -/
theorem var_centered (u v : ℝ) (s : World → ℝ) :
    var u v s = avg (law u v) (fun x => (grad s x - expected u v s)^2) := by
  have hsum := law_sum u v
  have he : avg (law u v) (grad s) = expected u v s := rfl
  unfold var second
  have hpoint : (fun x => (grad s x - expected u v s)^2) =
      (fun x => (grad s x)^2 - 2*expected u v s*grad s x + (expected u v s)^2) := by
    funext x; ring
  rw [hpoint, avg_add, avg_sub, avg_mul, avg_const _ hsum, he]
  ring

end
end OrbitEscape
