# archive

Retired artifacts kept for the record, not built or referenced by the current work.

- **CollapseTrap.lean** — the machine-checked Proposition 4 (leave-one-out "collapse traps":
  deterministic policies are RLOO stationary points; an entropy bonus removes them). Retired 2026-07:
  the entropy stabilizer is no longer used (all results are beta=0; the sweep showed it does not help
  reliably), so this proof and the collapse/entropy narrative were removed from the paper. Imports
  `OrbitRB`; to rebuild, move it back under `lean/` and re-add its `[[lean_lib]]` entry to the lakefile.
