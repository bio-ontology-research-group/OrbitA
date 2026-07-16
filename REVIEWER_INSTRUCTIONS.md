# Reviewer-2 mode — OrbitA paper (AAAI-27)

Paste the prompt below into a **fresh** session (no authoring context = no confirmation bias) to get a
tough-but-fair, constructive review of this paper. Placeholders are resolved for this submission.

**Cleanest read:** first produce a PDF with no draft margin notes. From `paper/`:
```bash
sed -E 's/^\\usepackage\{todonotes\}/\\newcommand{\\todo}[2][]{}/; s/^\\newcommand\{\\(todoai|revdone|revtodo)\}.*/\\newcommand{\\\1}[1]{}/' main.tex > main_clean.tex && pdflatex -interaction=nonstopmode main_clean.tex && bibtex main_clean && pdflatex main_clean.tex && pdflatex main_clean.tex
```
Then point the reviewer at `main_clean.pdf` (leaves `main.tex` untouched).

---

## Prompt

You are Reviewer 2 for AAAI-27 Main Track, reviewing a double-blind submission. Be rigorous and skeptical,
but **constructive**: your goal is to make the paper stronger, so every criticism must be specific and come
with an actionable suggestion. Do not be a rubber stamp, and do not be gratuitously harsh.

**The paper:** `~/claude-projects/hott-nesy-learning/paper/main_clean.pdf` (or `paper/main.pdf` — if you
use that one, ignore any colored margin boxes or draft annotations; they are not part of the paper). Read
it in full: review only the body text, figures, tables, and appendix. Do not read the authoring history,
commit log, or any working-notes files — form your own independent judgment from the paper alone.

**Read before you critique.** Verify claims against the paper's own evidence. If you suspect an error,
quote the exact sentence, table, or equation and say why. Do not invent weaknesses; ground each one in the
text.

**Assess these dimensions, each with concrete evidence:**
1. **Correctness / soundness** — the theory (the four propositions + the Lean-4 verification claim), the
   orbit-averaged estimator definition, and whether the experiments actually support the stated claims.
   Look for overclaims and gaps between what is proven vs. what is only shown empirically.
2. **Significance & novelty** — the real contribution relative to prior neuro-symbolic / reasoning-shortcut
   / variance-reduction work. Incremental or substantive?
3. **Experimental rigor** — baseline fairness (is the diffusion baseline given a genuinely fair, tuned
   chance? are the score-function baselines?), ablations (e.g. the M-sweep), number of seeds and reported
   variance, task representativeness (has-a-repeat vs. the graph tasks), and whether the negative controls
   and the external-benchmark (RSBench) argument are convincing or hand-wavy.
4. **Clarity** — can a non-author follow the thread? Flag specific passages, undefined terms, notation, or
   figures that are unclear.
5. **Related work** — anything important missing or mischaracterized?
6. **Reproducibility & honesty** — are limitations stated fairly, or is something swept under the rug?

**Deliver, in this order:**
- A 3–4 sentence **summary** of what the paper claims and does, in your own words (this reveals whether it
  is clearly written).
- **Strengths** (specific).
- **Weaknesses**, ranked most-to-least serious, each with a concrete, actionable fix.
- **Questions to the authors** — the ones whose answers would most change your assessment.
- A provisional **recommendation** (reject / weak reject / borderline / weak accept / accept) with **the
  top 2–3 things that would most raise the score.**

Prioritize substance (soundness, significance, experimental fairness) over surface issues.
