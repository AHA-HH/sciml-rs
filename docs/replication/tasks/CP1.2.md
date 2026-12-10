# CP1.2 The hybrid

Started 2026-12-09 on `replication/cp1-2`. Roadmap: "CP1.2 The hybrid. REF for k epochs,
then TR-GN, LS-GN and L-BFGS from REF's weights, at the k values of Fig. 2" (P1).
Proposal: §10; §2.2 (the hybrid's claim), §5 (H7's evidence), §6 (P1), D3, D4, D5.

## Goal
Rerun Fig. 2 of Zampini et al. (2024): each second-order solver started from REF's weights
after k epochs, and compare the best test metric per (solver, k) with the figure.

## Acceptance (roadmap *Done when*, verbatim)
"`docs/replication/results/CP1.2.md`: best test metric and plateau per (solver, k) against
Fig. 2."

Proposal §6 (P1): "then the hybrid of Fig. 2 at the REF epoch counts the figure shows";
§2.2: "a few REF epochs before the second-order solver can improve generalisation, too many
make it worse." Their text (p. 12): "Performing a small number of epochs can allow further
improvement in the generalization error in some cases, especially for LS and LS-GN; however,
worse generalization performances can be observed if too many epochs are performed with the
reference solver."

The Mac part (this PR now): this plan, the driver options, their tests, a short Mac smoke and
the VM queue. The VM part (the runs, `results/CP1.2.md`) waits for the author's go
("Pending runs"); the PR stays a draft until then.

## CP1.2's role now (since CP2.1, CP2.2, CP2.5)
The roadmap line was written (2026-12-04) as "the first test of H7: a plateau that disappears
after a few REF epochs points to the zero-output saddle", and its *Needs* adds "the hybrid
needs a plateau to avoid". Since then no start of ours has shown a plateau: CP1.1 and CP2.1
(`haiku`, seeds 42–44: 2–5 steps), CP1.3 and CP2.1 (`he`: 0–4), CP2.2 (11 ablations: 2–6),
CP2.5 (#239, `fc2` scaled by c down to 1e-4: 1–4). So at k = 0 there is no plateau for the
hybrid to remove, and CP1.2 cannot test H7 the way the line says. What it still does:
- **Fig. 2's replication**, part of P1's gate ("the hybrid of Fig. 2 rerun"): does a short
  REF warm start improve the second-order solvers' best test metric (k = 1 for LS and LS-GN in
  their figure), and does a long one (k = 80) make it worse?
- **CP2.3's input** (its *Needs*): the evidence CP2.3 cites beside CP2.1's and CP2.5's; at
  k ≥ 1 the start is REF's, below the zero level (REF's test metric 0.060 after one epoch,
  CP1.1), so it shows how each solver behaves from a start that is past the saddle by
  construction.

Signed off by the author 2026-12-09 (Q1 below): the *Needs* clause "the hybrid needs a
plateau to avoid" is dropped, and CP1.2 runs as Fig. 2's replication and CP2.3's input, not
as H7's test. The roadmap line says so.

## Fig. 2, read (2026-12-09, from the paper's PDF at 400 dpi)
Five panels: L-BFGS, LS (exact Hessian, our LS-H), LS-GN, TR (exact Hessian, not added:
D3's amendment of 2026-12-04), TR-GN. Each has curves for k = 0, 1, 10, 20, 80 ("the values in
the legends denote the checkpointed epoch") and REF. The x axis is epochs counted from REF's
start: a hybrid curve starts at epoch k. Best (lowest) test metric per curve, read to about
±15 % (a decade is about 114 pixels at this resolution; k = 0 checked against Fig. 1's
legend):

| Solver | k = 0 | 1 | 10 | 20 | 80 | Curves end at (epochs) |
| --- | --- | --- | --- | --- | --- | --- |
| TR-GN | 3.2e-5 (legend) | 3.8e-5 | 4.0e-5 | 6.3e-5 | 6.7e-5 | 300–400 |
| LS-GN | 4.8e-5 (legend) | 4.3e-5 | 1.0e-4 | 7.4e-5 | 1.8e-4 | 300–400 |
| L-BFGS | 9.0e-5 (legend) | 8e-5 | 8e-5 | 8e-5 | 1.1e-4 | 10⁴ |
| LS (LS-H) | 1.2e-4 (legend) | 7.4e-5 | 3.5e-4 | 1.0e-4 | 2.1e-4 | 250–600 |

Their plateau: only the k = 0 curves have one; every k ≥ 1 curve starts below 0.02 and falls.
REF's own curve (best 1.4e-3) is the same in every panel.

## Acceptance as measured
Per (solver, k), k ∈ {1, 10, 20, 80} (k = 0 is CP1.1's run, the L-BFGS rerun and CP1.4's,
reused):
- best test metric against the table above, D3's rule: within a factor 2;
- the plateau statistic (D5); at k ≥ 1 the start is below 0.5, so it is 0 by definition and
  the table says so rather than reporting it as a finding;
- the figure's shape: whether k = 1 improves on k = 0 for LS-GN and LS-H and k = 80 is
  the worst for TR-GN and LS-GN, read against the rerun noise of CP2.2 (best metrics ±10 %);
- the axes: `replication_plots`' four-axis plots; on the epoch axis a hybrid run is shifted by
  k (stated in the results, the files keep solver steps from 0). `ref-epoch<K>.npz` counts
  epochs from 1 (after K epochs); `metrics.csv`'s `epoch` counts from 0, so `ref-epoch1.npz`
  is the REF row with `epoch` 0.

## Read first
`tools/petscml/burgers_fno.py` (`main`'s hook, `init_params`, `run_name`, `parse_args`),
`test_burgers_fno.py`, `vm_burgers_probe.sh`, `vm_cp2_2.sh`; `results/CP1.1.md` (REF's
curve, the caps), `results/CP2.2.md` (rerun noise), #239's `results/CP2.5.md`.

## Changes
- `tools/petscml/burgers_fno.py`:
  - `--save-epochs K [K ...]` (REF only): after epoch K, REF's parameters are written to
    `ref-epoch<K>.npz` in its run directory (`save_params`: every leaf under its flat name,
    f64); the files are listed in `train_cfg.json`'s settings.
  - `--start PATH` (full-batch solvers only): the solver starts from the parameters of such a
    file instead of the seed's draw (`load_params`: the names and shapes must be the draw's,
    else an error; a missing file, or `--init` other than `haiku`, refused before the run
    starts); `train_cfg.json` records `model.start` (the file), `model.init` as "from
    <file>", and `init_sha256` is the start's hash; the run directory is tagged
    `from-<file stem>` (`burgers_petscml_tr-gn_from-ref-epoch10_seed42_…`).
  - Without either option nothing changes: same draw, name, config and options.
- `tools/petscml/vm_burgers_probe.sh`: `START` (passed as `--start`), `SAVE_EPOCHS` (as
  `--save-epochs`).
- `tools/petscml/vm_cp1_2.sh` (new): the queues below.
- `tools/petscml/README.md`: the two options.
- No Rust; conventions: none.

## Tests that prove it
- `test_saved_params_load_bit_for_bit`: a draw saved and loaded gives the same
  `params_sha256` and the same arrays; the loaded tree has the draw's structure.
- `test_load_params_refuses_another_model`: a file with a missing, extra or reshaped leaf is
  refused.
- `test_start_and_save_epochs_names_and_refusals`: `--start` tags the run name, `--save-epochs`
  does not; `--start` with `ref`, a missing file or `--init he`, and `--save-epochs` with a
  full-batch solver or past `--epochs`, are refused;
  non-positive epochs refused; without them `run_name` is today's
  (`test_set_overrides_pascs_options`, unchanged).
- `test_ref_saves_the_epochs_asked` (the hook's save rule, `save_files`): the monitor
  iterations at which a file is written for 50 steps per epoch.
- The existing tests unchanged (the default draw's hash, the writer fixture byte for byte).

## Checks
pytest in a throwaway `uv` environment at the lock's pins (CPU), with
`CARGO_TARGET_DIR=~/sciml-rs-target/cp1-2` for the `replication_plots` test; `ruff format
--check`, `ruff check` (new code clean, the existing findings as `main`'s); `bash -n` and a
dry run of `vm_cp1_2.sh` on a fake interpreter. The Mac smoke: the PETSc path does not run
on the Mac (CP0.1's pin is the VM's), so the smoke is the save–load round trip through the
model's forward pass: REF's code path is PETSc's too, so the VM smoke runs it.

## VM runs
All at seed 42, `haiku` (CP1.1's start), f64, from one REF run; the solvers at D5's caps
counted in their own steps (TR-GN, LS-GN 500; L-BFGS 10⁴; LS-H 650), which covers Fig. 2's
curves (they end by epoch 400 on the GN panels, i.e. at most 400 − k solver steps); the
results report the best metric over the run and over Fig. 2's span.

| Queue | GPU | Runs | About |
| --- | --- | --- | --- |
| smoke | 0 | REF 2 epochs saving 1 and 2; TR-GN, LS-GN, L-BFGS, LS-H 3 steps from `ref-epoch1.npz` | 3 min |
| ref | 0 | REF 80 epochs, saving 1, 10, 20, 80 | 3 min |
| a | 0 | TR-GN from k = 1, 10, 20, 80; L-BFGS from k = 1, 10, 20, 80 | 2.4 h |
| b | 1 | LS-GN from k = 1, 10, 20, 80 | 1.7 h |
| c | 1, after b | LS-H from k = 1, 10, 20, 80 | 2 h |

REF is rerun rather than CP1.1's reused: CP1.1 saved no weights. Its curve repeats CP1.1's to
three digits through epoch 100 on the same GPU (CP1.1), so the k = 0 runs stay comparable.
Decides Fig. 2's replication (best metric per (solver, k)) and gives CP2.3 its input.

## Constraints and risks
- Constraint 1: no crate code; the driver's existing runs unchanged (the default draw's hash,
  the name and config without the new options, the writer fixture).
- CP2.5 (#239, ready, not merged) edits the same functions (`parse_args`, `run_name`, the
  probe): merge `origin/main` after it lands, both kept.
- The start file is read with `allow_pickle=False`; a file from another model is refused by
  name and shape, so a wrong path cannot train a different network silently.
- A100 reruns are not deterministic (CP2.1): differences under CP2.2's ±10 % are not effects.

## Pending runs
None. The author's go 2026-12-09; the orchestrator ran the smoke, then `ref`, on GPU 1
(tmux `cp1-2-pre`), then `b` and `c` on GPU 1 and `a` on GPU 0, all "ALL DONE (status 0)"
by 14:58; the run directories and logs are in the main checkout's `runs/1d_burgers_petscml_hybrid/`. Results:
`docs/replication/results/CP1.2.md`.

## Open questions
1. **Answered by the author 2026-12-09: drop the clause (as recommended).** *Needs* said
   "the hybrid needs a plateau to avoid". No start has shown one (CP1.1, CP1.3,
   CP2.1, CP2.2, CP2.5). Recommendation: drop that clause and run CP1.2 as Fig. 2's
   replication and CP2.3's input (above); the "first test of H7" sentence becomes "H7 cannot
   be tested by the hybrid from our starts (no plateau at k = 0)". Alternative: hold CP1.2
   until CP2.3 or a D6 reply yields a plateau, which may never come; P1's gate names the
   hybrid, so it would block P1.
2. **Answered by the author 2026-12-09: add LS-H as queue c (as recommended).** LS-H
   (Fig. 2's LS panel, the one their text singles out with LS-GN) is not in the
   roadmap's list. Recommendation: add it (queue c, about 2 h on GPU 1 after b), since D3 was
   amended to cover LS-H and the panel carries the largest k = 1 gain in the figure.
3. **Answered by the author 2026-12-09: as recommended.** D3's verdict for the hybrid. 15 of 20 (solver, k) within a factor 2 of
   Fig. 2, the other 5 better by more than 2, none worse. Recommendation: "accuracy
   reproduced at every (solver, k); plateau not applicable at k ≥ 1; the short warm start's
   gain reproduced (LS-GN, LS-H), the long one's loss not (k = 80 hurts only LS-GN, by 20 %)".
   Alternative: count the 5 as misses under a two-sided reading of "within a factor 2".
