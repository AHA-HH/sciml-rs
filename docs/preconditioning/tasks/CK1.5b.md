# CK1.5b The runs

Started 2026-12-23 on `preconditioning/ck1-5b`. Roadmap: "CK1.5b The runs. A1, C0p, C0d, C1f and
C4 at D20's setting, seed 42, each to test L² 1e-3 or 100 steps (A1 500 epochs), D4a's rule;
seeds 43–44 where D20 asks. On Metal at N = 1,000 (CK1.5a's probe), every arm on Metal (Flex
starts from other weights). From CK1.5a's code review: if C1f pays, C1 and C1f become one
basis-diagonal preconditioner (one build loop, a per-basis transform; C1's 2D path bit for bit),
and the Rademacher probe draw (four copies) one helper." Proposal
(`docs/design/ntk-preconditioning.md`, draft 0.4): §5.7, §10; D19–D23.

## Goal

The output-space preconditioners in Gauss–Newton training end to end on 1D Burgers, against the
unpreconditioned arms and AdamW, with each preconditioner's measured cost, and CK1.3's ℓ, refresh
rule and CG cap chosen from them.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "`docs/preconditioning/results/CK1.5.md`: per arm and step the CG iterations, λ, the
preconditioner's age, builds and their products, seconds; per arm the seconds, steps and passes
(builds included) to 1e-3 and the final test L² (an arm that misses 1e-3, A1 among them, reports
its best and the time to it); the algorithms' measured build and apply cost against §5.7's
formulas; CK1.3's ℓ, refresh rule and CG cap, chosen from them." *Sign-off:* whether CK1.3's
settings change, and D23.

Proposal §5.7, "What it is for": "CG iterations per step, each preconditioner's build and refresh
products, seconds per step, and seconds and passes to a target test error, against C0p, C0d and
Adam, with the refresh rule (D4a) acting on a real trajectory."

## Read first

- Proposal §5.7 (the setting, the arms, the algorithms and their cost formulas), D19–D23.
- `docs/preconditioning/tasks/CK1.5a.md` (the probe: t ≈ 0.135 s a batch product on Metal; Flex
  and Metal start from different weights).
- `examples/train/burgers.rs`, `examples/train/common/` (the variables); `gn_steps.csv`'s dual
  columns (`precond_age`, `precond_rebuilt`, `construction_products`, `wall_time_s`).

## Changes

None to the code unless C1f pays (below). The runs, the results file
`docs/preconditioning/results/CK1.5.md`, `docs/experiments.md`, the roadmap and progress.

If C1f pays (fewer seconds to 1e-3 than C0d at seed 42, builds included): the code review's
merge of C1 and C1f into one basis-diagonal preconditioner and one probe-draw helper, tests first,
C1's 2D path bit for bit (its tests unedited, the `fno_bit_identity` dumps). If it does not, that
merge has no use yet and stays a roadmap note.

## The runs

Release build with `--features metal` in `/Users/aneeshussain/Code/sciml-rs-target/ck1-5b`, built
once; nothing else computing on the Mac; one run at a time. Runs in
`runs/1d_burgers_ntk_preconditioners/` of the main checkout. Every Gauss–Newton arm:
`RECIPE=petscml OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0 EPOCHS=100 SEED=42` (G0 at D12: full
batch, CG cap 100, λ₀ = 1; one step an epoch), and:

| Arm | Extra variables |
| --- | --- |
| C0p | none (D12's Hutchinson diagonal) |
| C0d | `GN_SOLVE=dual` |
| C1f | `GN_SOLVE=dual GN_OUTPUT_PRECONDITIONER=c1` (20 probes) |
| C4 | `GN_SOLVE=dual GN_OUTPUT_PRECONDITIONER=c4` (ℓ = 200; full batch, unshuffled) |
| A1 | `RECIPE=petscml OPTIMIZER=adamw EPOCHS=500 SEED=42` (lr halved every 100 epochs) |

Each run goes the full 100 steps (500 epochs for A1): the time to 1e-3 is read off its
`metrics.csv`, and the steps after it show the late, small-λ regime where CG iterations grow and
D23's condition is judged. The refresh is D4a's rule (the default) throughout.

Expected: a Gauss–Newton step is 1–20 s on Metal (1–100 CG iterations at 0.135 s a product), so
an arm is about 5–30 min, plus 50 s a C4 build; A1 unmeasured on the Mac, estimated by its first
epochs. Seed 42 about 1.5–2.5 h.

**Seeds 43–44 (D20):** for the arms where the best preconditioned arm's seconds to 1e-3 fall
outside 0.8–1.25× C0d's; named, with the reason, to the orchestrator before they run.

## What the report computes

From each run's `gn_steps.csv` and `metrics.csv` (a scratch script, not committed; the files stay
in the run folders):

- per step: CG iterations, λ, the preconditioner's age, rebuilds and their products, seconds;
- per arm: seconds (the sum of `epoch_time_s`), steps and passes (forward + backward, builds
  included) to the first test L² ≤ 1e-3; the final and best test L²;
- the measured cost: seconds per batch product (a step's seconds over its passes / 4), a build's
  seconds over its products, and the apply's cost as the seconds per CG iteration above C0d's,
  against §5.7's formulas (C1f: q products and O(B s²) a transform; C4: ℓ products and O(m ℓ²);
  applies O(B s²) and O(m k));
- D23's condition: C4's CG iterations at λ ≤ 1e-5 against half of C0d's at the same steps;
- CK1.3's ℓ, refresh rule and CG cap, with the reasons.

## Tests that prove it

No new code unless C1f pays; then the tests of that merge (above).

## Checks

`/verify` for what the branch changes (docs only unless C1f pays).

## VM runs

None (Mac only, D19).

## Constraints and risks

- Constraint 1: no code changes (or the merge's bit identity above); the runs write only to
  `runs/` (git-ignored).
- Metal results can differ between checkouts (autotune cache); the arms are compared with each
  other on one build, not with Flex or the VM's CP2.4.
- Disk: about 34 GB free; a run is a few MB plus a checkpoint; stop below 10 GB.

## Record

- Seed 42 ran 2026-12-23 – 2026-12-24 as planned (all five arms, one at a time on Metal, from one
  copied release binary). Checked against the plan 2026-12-27: 100 steps per Gauss–Newton arm,
  500 epochs for A1, the variables as in the table, no run panicked.
- The plan review of 2026-12-27 found C4's run slowed from step 57 on (0.53 s a product against
  0.136 s) and its 100 steps spanning about 14 h of wall clock; A1's 500 epochs spanned 8 h with
  epochs up to 20 s against a 0.6 s median: most likely the Mac sleeping. Both were rerun
  2026-12-27 from the same binary under `caffeinate -i` (A1's test L² identical epoch for epoch;
  C4 diverging from its first run at step 7: Metal is not bit-repeatable here, final 2.21e-3 against
  1.79e-3), the first runs kept in `excluded/`; C0p, C0d and C1f
  are clean. Every timed run from here on runs under `caffeinate -i`.
- Seeds 43–44 not run: an open question (below).
- C1f did not pay, so the C1/C1f merge and the probe helper are not done: no code changes.
- The tables were computed by a scratch script (not committed) from each run's files; the per-step
  tables in the results file are its output.

## Pending runs

None.

## Open questions

1. The dual's stopping rule (results, finding 2): CK1.5d as proposed (the progress rule off for
   the dual), or candidates judged by the primal model; and whether CK1.3 waits on it.
2. Seeds 43–44: D20 runs them "only where arms separate (best preconditioned arm outside
   0.8–1.25× C0d's time to target)". The arms separated in final error, but the measure is
   undefined with no dual arm at 1e-3, and the stall is mechanical. Run them now, or after CK1.5d?
3. CK1.3's settings: ℓ 200, D4a's rule with T = 10 logged, cap 50, all unchanged (results,
   "CK1.3's settings").
4. D23: not met here; CK1.5c not started. D23 as signed off leaves C4b to 2D if λ never reaches
   1e-5 on Burgers; proposed (a change to D23): judge it again after CK1.5d, since the dual's
   stall is what kept λ above 1e-5.
