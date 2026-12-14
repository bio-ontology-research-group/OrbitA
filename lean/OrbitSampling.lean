import OrbitAnchor

open scoped BigOperators
namespace OrbitSampling
open OrbitSGD OrbitIID OrbitAnchor
variable {X Y A : Type} [Fintype X] [Fintype Y] [Fintype A]

def mapSamples (f : X → Y) : (n : ℕ) → Samples X n → Samples Y n
  | 0, _ => ()
  | n + 1, x => (f x.1, mapSamples f n x.2)

theorem avg_prod (p : X → ℝ) (q : Y → ℝ) (F : X × Y → ℝ) :
    avg (fun x : X × Y => p x.1 * q x.2) F =
      avg p (fun x => avg q (fun y => F (x,y))) := by
  simp only [avg, Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]

theorem map_iid (p : X → ℝ) (q : Y → ℝ) (f : X → Y)
    (hf : ∀ F : Y → ℝ, avg p (fun x => F (f x)) = avg q F) (n : ℕ) :
    ∀ F : Samples Y n → ℝ,
      avg (mass p n) (fun x => F (mapSamples f n x)) = avg (mass q n) F := by
  induction n with
  | zero => intro F; simp [avg, Samples, mass, mapSamples]
  | succ n ih =>
    intro F
    change avg (fun x : X × Samples X n => p x.1 * mass p n x.2)
      (fun x => F (f x.1, mapSamples f n x.2)) =
      avg (fun y : Y × Samples Y n => q y.1 * mass q n y.2) F
    rw [avg_prod, avg_prod]
    have hi : ∀ x, avg (mass p n) (fun xs => F (f x, mapSamples f n xs)) =
        avg (mass q n) (fun ys => F (f x,ys)) := fun x => ih (fun ys => F (f x,ys))
    simp_rw [hi]
    exact hf (fun y => avg (mass q n) (fun ys => F (y,ys)))

/-- Transfers a whole tuple statistic from independent random transformations
of a fixed world to independent proposal worlds, and then averages the model
anchor. This preserves shared-pool marginals without imposing independence
between different anchored worlds. -/
theorem anchored_transfer (p z : X → ℝ) (u : A → ℝ) (act : X → A → X)
    (hact : ∀ w, ∀ F : X → ℝ, avg u (fun a => F (act w a)) = avg p F)
    (n : ℕ) (F : (Fin (n+1) → X) → ℝ) :
    avg (fun x : X × Samples A n => (p x.1 * z x.1) * mass u n x.2)
      (fun x => F (sampleEquiv X (n+1) (x.1, mapSamples (act x.1) n x.2))) =
    avg (fun x : Fin (n+1) → X => pmass p x * z (x 0)) F := by
  rw [avg_prod (fun w => p w * z w) (mass u n)]
  have hi : ∀ w, avg (mass u n)
      (fun xs => F (sampleEquiv X (n+1) (w, mapSamples (act w) n xs))) =
      avg (mass p n) (fun xs => F (sampleEquiv X (n+1) (w,xs))) := by
    intro w
    exact map_iid u p (act w) (hact w) n (fun xs => F (sampleEquiv X (n+1) (w,xs)))
  simp_rw [hi]
  rw [← avg_prod (fun w => p w * z w) (mass p n) (fun x => F (sampleEquiv X (n+1) x))]
  apply Fintype.sum_equiv (sampleEquiv X (n+1))
  intro x
  dsimp only
  rw [mass_equiv]
  have he0 : sampleEquiv X (n+1) x 0 = x.1 := rfl
  rw [he0]
  dsimp only [mass]
  ring

theorem anchored_transfer_supported (p z : X → ℝ) (u : A → ℝ) (act : X → A → X)
    (hact : ∀ w, p w * z w ≠ 0 → ∀ F : X → ℝ, avg u (fun a => F (act w a)) = avg p F)
    (n : ℕ) (F : (Fin (n+1) → X) → ℝ) :
    avg (fun x : X × Samples A n => (p x.1 * z x.1) * mass u n x.2)
      (fun x => F (sampleEquiv X (n+1) (x.1, mapSamples (act x.1) n x.2))) =
    avg (fun x : Fin (n+1) → X => pmass p x * z (x 0)) F := by
  rw [avg_prod (fun w => p w * z w) (mass u n)]
  have hweighted : avg (fun w => p w * z w)
      (fun w => avg (mass u n) (fun xs => F (sampleEquiv X (n+1) (w, mapSamples (act w) n xs)))) =
      avg (fun w => p w * z w)
      (fun w => avg (mass p n) (fun xs => F (sampleEquiv X (n+1) (w,xs)))) := by
    apply Finset.sum_congr rfl
    intro w _
    by_cases hw : p w * z w = 0
    · simp [hw]
    · congr 1
      exact map_iid u p (act w) (hact w hw) n
        (fun xs => F (sampleEquiv X (n+1) (w,xs)))
  rw [hweighted]
  rw [← avg_prod (fun w => p w * z w) (mass p n) (fun x => F (sampleEquiv X (n+1) x))]
  apply Fintype.sum_equiv (sampleEquiv X (n+1))
  intro x
  dsimp only
  rw [mass_equiv]
  have he0 : sampleEquiv X (n+1) x 0 = x.1 := rfl
  rw [he0]
  dsimp only [mass]
  ring

/-- Sampling-law version of the fixed-anchor score theorem. The premise hact
is the single-transformation distribution, discharged for uniform group actions
on an orbit by OrbitUniform. -/
theorem sampled_score
    (p z s : X → ℝ) (hp : ∑ x, p x = 1) (hp0 : ∀ x, 0 ≤ p x)
    (hzmean : avg p z = 1) (mu : ℝ) (hmu : avg p (fun x => z x * s x) = mu)
    (u : A → ℝ) (act : X → A → X)
    (hact : ∀ w, ∀ F : X → ℝ, avg u (fun a => F (act w a)) = avg p F)
    (n : ℕ) (zmin zmax : ℝ) (hzmin : 0 < zmin)
    (hzlo : ∀ x, zmin ≤ z x) (hzhi : ∀ x, z x ≤ zmax) :
    let H := fun w pool =>
      let xs := sampleEquiv X (n+1) (w, mapSamples (act w) n pool)
      psum (fun x => z x * s x) xs / psum z xs
    let P := fun x : X × Samples A n => (p x.1 * z x.1) * mass u n x.2
    avg P (fun x => H x.1 x.2 - mu) = 0 ∧
    avg P (fun x => (H x.1 x.2 - mu)^2) ≤
      (zmax / zmin) / ((n+1 : ℕ) : ℝ) * avg p (fun x => z x * (s x - mu)^2) := by
  dsimp only
  have h := fixed_anchor_score p z s hp hp0 hzmean mu hmu (n+1) 0 zmin zmax hzmin hzlo hzhi
  constructor
  · rw [anchored_transfer p z u act hact n
      (fun xs => psum (fun x => z x * s x) xs / psum z xs - mu)]
    exact h.2.1
  · rw [anchored_transfer p z u act hact n
      (fun xs => (psum (fun x => z x * s x) xs / psum z xs - mu)^2)]
    exact h.2.2

#print axioms anchored_transfer
#print axioms sampled_score
end OrbitSampling
