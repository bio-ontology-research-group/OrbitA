# Learning through orbit-averaging — plan

**Branch:** `learning-orbit-averaging`. Handoff doc; continue in this repo in a new session.

## Why this thrust

The NeSy 2026 paper recasts inference as a belief-weighted homotopy cardinality and
gives orbit-averaging as a closed-form, *inference-time* awareness method. But in WMC
the SDD / arithmetic circuit is not just an inference object — it propagates gradients
and is trained through end-to-end. The HoTT framework has no learnable analogue yet.
**This thrust brings the categorified functional from inference to learning.** Three
steps of increasing ambition: (1) orbit-averaging inside the training loss; (2) the
gradient-semiring reading on paper; (3) a differentiable, symmetry-exploiting circuit.

The path is 1 → 2 → 3: the experiment motivates the theory, which motivates the
compiled object.

---

## ⚠️ Read first: the naive version is inert

In `method/rs_mixed.py`, training minimizes the label NLL:

```
loss = nll_loss(label_logp(p), yi)      where  p = softmax(model(x))
```

`label_logp` marginalizes the digit posterior over each label fiber, and `symmetrize`
is *uniform within each fiber*. Hence

    label_logp(symmetrize(p)) = label_logp(p)   exactly.

This is Proposition (method-i), accuracy preservation. So **symmetrizing p and feeding
the same label loss changes nothing** — identical value, identical gradient. Orbit-
averaging is invisible to the label objective by construction.

Therefore "orbit-averaging in the training loss" must use a *different* mechanism: a
**consistency / equivariance regularizer** that pulls the perception p_θ toward its own
symmetrization p̄ on the confusable orbits, so the perception becomes natively
G-equivariant rather than being projected onto the invariant subspace only at inference.

**The research question this answers:** does training a G-equivariant perception prevent
the model from *committing* to a reasoning shortcut at the representation level — or does
inference-time averaging merely mask a perception that is still internally committed?

---

## Task 1 (now): orbit-averaging in the training loss

Edit `method/rs_mixed.py`.

**1a. Differentiable symmetrizer.** The existing `symmetrize` is fine for autograd
(`p[:, inv]` gather is differentiable) but is used under `posterior(...)`'s `no_grad`.
Add a batched, on-device version usable on a live tensor:

```
def symmetrize_diff(p):              # p: [B, NC], requires_grad ok
    out = torch.zeros_like(p)
    for perm in G:
        inv = [0]*NC
        for i, j in enumerate(perm): inv[j] = i
        out = out + p[:, inv]
    return out / len(G)
```

(Precompute the `inv` index lists once into a tensor for speed.)

**1b. Consistency loss in `train_model`.** Add `orbit_lambda` (and a `consistency`
choice). After computing `p`:

```
pbar = symmetrize_diff(p)
cons = kl(p ‖ pbar)            # or symmetric-KL, or MSE — sweep this choice
loss = nll_loss(label_logp(p), yi) + orbit_lambda * cons
```

KL(p ‖ p̄) drives p toward its own orbit-average, i.e. toward G-invariance. The label
term is untouched (and provably unaffected by the symmetrization itself), so accuracy is
protected; the regularizer acts only where p is non-invariant, i.e. on confusable orbits.

**1c. New method row.** Add `--orbit_lambda` to the CLI and a row
`ours-trained (1 model, orbit-in-loss)`. Crucially, evaluate it with the **raw**
posterior `p` (no post-hoc `symmetrize`), because the whole point is whether the
*underlying* perception is now calibrated.

**What to measure (vs. base, inference-only orbit-avg, and BEARS):**
- conf-ECE of the **raw** orbit-trained posterior — the real test (representation-level
  fix, no post-hoc averaging).
- label accuracy preserved (should stay ≈ base).
- id-ECE untouched (regularizer must not damage the identifiable digit 0, orbit size 1).
- conf-entropy up toward ln(orbit size).
- sweep `orbit_lambda` and the consistency form; report the tradeoff curve.
- secondary: does combining orbit-in-loss training *and* inference-time averaging help
  beyond either alone?

**Hypothesis.** Orbit-in-loss makes the raw perception G-equivariant, matching the
calibration that inference-only averaging gets — but now baked into the representation,
so it composes with downstream use and competes with BEARS on its own home turf
(training-time intervention), not just at test time.

---

## TODO 2: gradient-semiring discussion (theory leg)

- Proposition 4 of the paper already notes the symmetry lift is *visible* in the
  gradient semiring (non-idempotent). Develop it: read N(P,b) = (1/|G|) Σ_x b(x) in the
  (value, ∇value) semiring, where (p₁,v₁) ⊗ (p₂,v₂) = (p₁p₂, p₁v₂ + p₂v₁), to get the
  symmetry-corrected value **and its gradient in one pass** — the WMC-circuit property,
  now for the groupoid functional.
- Subtlety to pin down: the global 1/|G| only rescales, so it does nothing to gradient
  *direction*; the real content is that requiring b_θ to be G-invariant constrains which
  directions ∇ can point. Characterize how G-invariance deforms the learning gradient.
- Connect back: the Task-1 consistency regularizer is the empirical shadow of this
  correction — make the link precise.
- Optional: extend `lean/HottNeSy/GroupoidCard.lean` with the gradient-semiring reading.

## TODO 3: circuit / knowledge-compilation discussion (program-defining leg)

- What is the SDD / d-DNNF analogue of the action groupoid Σ_ω P(ω)? "Circuit" should
  stop being a metaphor: an actual compiled, differentiable data structure.
- Marry lifted inference (van den Broeck; Niepert — orbits computed to speed up the
  *flat* count) with autodiff: a compiled circuit that exploits Aut(T) structurally so
  both N(P,b) and ∇N cost far less than |G| forward passes.
- This dissolves the |G|-forward-pass cost wall that caps Tasks 1–2 at small groups
  (here |G| = 12; real KGs have huge Aut(T)).
- **Feasibility probe (do early):** does the homotopy-cardinality object compile as
  cleanly as a Boolean function, or is there an obstruction? Answer before betting the
  program on it.

---

## Notes / context

- Group machinery already in `rs_mixed.py`: `group()`, `fibers()`, `symmetrize`,
  tie-aware `ece` / `concept_metrics`. Reuse them.
- Memory in the LaTeX-repo session records this learning direction
  (`hott-nesy-learning-direction`) and the math-rendering / branch-first preferences.
- The "necessity" question still looms over the whole program (a skeptic says symmetry =
  group actions, you never needed types). Tasks 2–3 are where the type-theoretic content
  must earn its keep; keep it in view.
```
