# CP2.4a Our oracle calls by PETScML's whole rule

Started 2026-12-08 on `replication/cp2-4a`. Roadmap: P2, CP2.4 (split 2026-12-08 into
CP2.4a, this task, and CP2.4b, the comparison). Proposal: §2.1 (the oracle rule: objective
1, gradient 2, Gauss–Newton product 2, × B/N), §4 (four axes), §5 (H4).

## Goal
Our runs' oracle calls in `RunDir::curve` by PETScML's whole rule: the objective
evaluations of each Gauss–Newton step (its ρ check and backtracking trials, 1 × B/N each)
added to CO1.3's count, as signed off 2026-12-03 on CP0.3's PR.

## Acceptance (roadmap *Done when*, verbatim)
"the fixture tests updated and passing, the derivation checked against CG's iterate
selection on every recorded `gn_steps.csv` on the Mac, CO1.3's G0 runs' new oracle counts
recorded; no other output changed (`fno_bit_identity`, CP0.3's table other than the oracle
column of our Gauss–Newton rows)."

## Read first
`src/neural_operators/runs/curve.rs` (`our_curve`); `optim/gauss_newton/step.rs`
(`GaussNewton::step`, `select`, `preconditioner`: where passes are added);
`optim/gauss_newton/cg.rs` (`cg`: the warm start's product, the negative-curvature
iteration); `tests/fixtures/replication/ours_gn*/`.

## Changes
`gn_steps.csv` has no objective-evaluation column, and adding one would change a training
output (constraint 1). The count is recovered from what each row records. A step's passes
are (forward, backward):

| part | passes |
| --- | --- |
| residual and gradient at θ | (1, 1) |
| Hutchinson probes, on refresh steps (h of them) | (h, h) |
| each CG product G v (finite-difference J v, then a VJP) | (3, 1) |
| each objective evaluation Φ(θ + p) (ρ check, backtracking trial) | (1, 0) |
| the adjoint check, on the steps it runs | (3, 1) |

So forward − backward = 2 (k + a) + s, with k the CG products, a = 1 if `adjoint_error` is
set, s the objective evaluations. k = `cg_iterations` + 1 for the warm start's r₀ = b − A x₀
(every step after the first since step 0 whose CG did not stop on `ZeroRhs`, unless this
step's CG stops on `ZeroRhs` before any product: the optimiser sets x₀ after each step not
stopped on `ZeroRhs` and never clears it; checkpointed, so a resume keeps it) + 1 if CG stopped on
`NegativeCurvature` (that iteration's product is not counted in `cg_iterations`). Hence

  s = forward − backward − 2 (cg_iterations + warm + negative_curvature + adjoint).

The step's oracle calls become (2 × (backward − adjoint) + s) × B/N; CO1.3's term
unchanged. An s < 0 is an error naming the file and step (a row the rule cannot explain).

- `runs/curve.rs`: `our_curve` reads `step`, `cg_iterations`, `cg_stop`, `forward_passes`
  besides today's columns, and the docs of `RunCurve` and `CurvePoint::oracle_calls` state
  the whole rule.
- Fixtures `ours_gn` and `ours_gn_initial`: `forward_passes` made consistent with the rule
  (one step backtracks, s = 2), `costs.json`'s `forward_passes` total to match.
- `docs/replication/roadmap.md`: the layout paragraph's "until CP2.4 adds them" made
  past.
- No public API change; no convention.

## Tests that prove it
- `reads_our_gauss_newton_run`, `reads_our_initial_point` with the updated fixture: the
  oracle calls computed by hand in the test's comment.
- New `objective_evaluations_are_recovered_from_the_passes`: a scratch run whose rows cover
  the cases (step 0 without warm start, a warm start, a negative-curvature stop, a rejected
  step that evaluates every kept iterate, an adjoint check), each row's oracle calls
  checked; and a row with too few forward passes is an error.
- Off-repo check (the acceptance's second item): a script in the scratchpad computing s both
  ways, from the passes and from CG's iterate selection (iterates kept at ⌈1.3ʲ⌉ and the
  last, evaluated from the last back to the accepted one), over every `gn_steps.csv` under
  the main checkout's `runs/`. Done before planning: 57 files, 13,270 rows, all equal
  (after adding the negative-curvature product and keying the warm start on step > 0; one
  voided run has a repeated step 0).
- CO1.3's G0 runs through `replication_plots` before and after (separate target
  directories): only the oracle-calls column of our Gauss–Newton rows changes; Adam rows
  and PETScML rows byte for byte.

## Checks
`/verify` (fmt, the clippy runs, `cargo doc`, `cargo test`, `cargo test --features
datagen`); `replication_plots` before and after as above. `CARGO_TARGET_DIR=~/sciml-rs-target/cp2-4`
(and `~/sciml-rs-target/cp2-4-main` for `main`'s side).

## VM runs
None. CP2.4b (signed off 2026-12-08: no VM runs): CO1.3's 6T G0 runs at seeds 42–44 already reach 939, 967 and
926 steps, past Fig. 1's ~500, so CP2.4b needs no VM runs unless the author wants fresh
ones (proposal §5: "H4 needs no new runs"). If they do, the command per seed s ∈ {42, 43,
44}, GPU N = s − 42 (one A100 each, about 1 h at CO1.3's 7.7 s a step):

```sh
cd ~/sciml-rs && git fetch origin
git worktree add --detach ~/sciml-rs-wt/cp2-4b origin/replication/cp2-4b
cd ~/sciml-rs-wt/cp2-4b
find ~/sciml-rs/datasets -mindepth 1 -maxdepth 1 ! -name README.md -exec ln -s {} datasets/ \;
tmux new -d -s cp2-4b-s$SEED "env -i HOME=$HOME USER=$USER \
  PATH=$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=$N bash -lc '\
  source ~/sciml-gpu.sh && export CARGO_TARGET_DIR=~/sciml-rs-target/replication && \
  OPTIMIZER=gauss-newton GN_WEIGHT_DECAY=0 SEED=$SEED EPOCHS=500 \
  cargo run --release --no-default-features --features cuda --example train_burgers' \
  2>&1 | tee ~/sciml-rs/logs/cp2-4b-s$SEED.log"
```

(`bash -lc` gives the login PATH so `ld.lld` is found, as `spikes/half/vm.sh` does.)

## Constraints and risks
- Constraint 1: no training code touched; `gn_steps.csv`, `metrics.csv`, `costs.json`
  unchanged. The one intended change is the oracle-calls axis of our Gauss–Newton runs in
  `RunDir::curve` and so in `replication_plots` (signed off 2026-12-03).
- Risk: the rule depends on `GaussNewton::step`'s pass bookkeeping. A later change there
  (a new pass kind) would make s wrong silently unless negative; noted in `our_curve`'s
  docs, and the off-repo check is the way to re-validate.
- Hybrid runs: the first Gauss–Newton step is step 0 of a fresh optimiser, so no warm start;
  the check covered Phase 10's hybrid runs.

## Pending runs
None.

## Open questions
1. CP2.4b without VM runs (CO1.3's 6T G0 runs as the seeds-42–44 evidence)? Signed off
   2026-12-08 (the author, through the orchestrator): yes, CP2.4b uses CO1.3's existing G0
   runs; no new VM runs. The fresh-run commands above stay as optional.
