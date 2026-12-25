# CP5.4 GN-200: the batch

Started 2026-12-23 on `replication/cp5-4` (the author's go for GN-200 and Adam on the VM,
2026-12-23, through the orchestrator). Roadmap: CP5.4. Proposal: §7.1; §5.1 (H11, H12); D19, D21.

**CP5.5's Adam arm runs here too.** D21 puts GN-200 and Adam first, one per GPU, and one script
serves every P5 arm that needs no code. The task numbers stay the roadmap's: GN-200 is reported in
`results/CP5.4.md`, Adam in `results/CP5.5.md`. CP5.5's own plan, later, covers GN-μ0 and H8's
verdict, which needs both arms; Adam's run is cited there, not repeated.

## Goal
Whether our Gauss–Newton still stalls on Navier–Stokes at a batch of 200; and Adam's half of H8.

## Acceptance (roadmap *Done when*, verbatim)
> `docs/replication/results/CP5.4.md` with H11's verdict and H12's arm; the stall per epoch on the
> test metric (5 steps an epoch) and per step on `gn_steps.csv`'s batch Φ.

And the roadmap line's own: the stall in steps and in epochs against the baseline's, and the
measured cost a step. For CP5.5, only: Adam's run beside its baseline arm, in `results/CP5.5.md`.

## Read first
`results/CP4.4.md` (the memory probe, CP4.4b, "What it means for P5", CP4.4c's unit costs),
`cp4_4b_runs.sh` and `tasks/CP4.4b.md`, `examples/train/navier_stokes.rs`,
`src/neural_operators/training/gn.rs`.

## Changes
- `docs/replication/p5_runs.sh`: the VM script (below). No crate or example code.

## The arms
Each is CP4.4b's run with one setting changed; seed 42 (D21); every other setting the example's.

| Arm | Its pair in CP4.4b | Changed | Kept |
|---|---|---|---|
| `gn200` | Gauss–Newton, 42 | `GN_BATCH_SIZE=200` (from 1,000) | chunks of 50, CG cap 100, λ₀ 1, μ 1e-4, Hutchinson with 10 probes every 10 steps, `TIME_BUDGET_S=86400`, a checkpoint every epoch |
| `adam` | AdamW, 42 | `WEIGHT_DECAY=0` (from 1e-4) | batch 10, the 500-epoch schedule (the rate halved every 100), `TIME_BUDGET_S=86400`, a checkpoint every 5 epochs |
| `gnmu0` (**not run now**) | Gauss–Newton, 42 | `GN_WEIGHT_DECAY=0` (from 1e-4) | as `gn200`, at the full batch |

A Gauss–Newton epoch is now 5 steps, so the time budget, the checkpoints and the test metric come
every 5 steps, and the run overshoots 24 h by up to an epoch, not a step. Within-24-h figures count
the epochs (and steps) that end within it, as in CP4.4b.

**The build.** The proposal (§7.1) has GN-200 run CP4.4b's exact build. It runs this branch
instead, because CP4.4b's commit `3828594` records a budget-stopped AdamW's planned steps in
`costs.json` (fixed in #319). Gauss–Newton's code changed in between (#326, #328, #330, #333),
each keeping its existing outputs bit for bit; checked here for these two arms' paths (Checks).

## Memory and chunk
Chunks of 50, the baseline's (D19), so no chunk check and no fallback to 25. A batch of 200 lies
between two that CP4.4b ran on the same training path at that chunk with the whole split uploaded:
100 (its chunk check, 50,472 MiB) and 1,000 (60,474 MiB). The chunk sets the graph's memory; the
batch adds only its held inputs and whole-batch vectors. So 50–60 GiB of 81,920 MiB is expected.
Adam: AdamW's 30,466 MiB. If GN-200 runs out of memory anyway, its queue stops with the error.
The script records each process's peak.

## Time
Estimates, from CP4.4c's fit of plain full-batch steps, 1,281 s + 755 s a CG iteration for 20
chunks; a batch of 200 is 4 chunks, a fifth:

| CG iterations | s a plain step | Steps in 24 h, probes included |
|---|---|---|
| 3 | about 710 | about 110 |
| 13 (the baseline's most) | about 2,220 | about 38 |
| 100 (the cap) | about 15,400 | 5 |

The first step, with the probes, takes about 1,300 s, every tenth after it about 750 s more
than a plain one. CG's iterations grew as λ fell in CP4.4b, so expect fewer than 110 steps;
how many is the run's to measure. This replaces the proposal's 18 min a step, which used the memory
probe's slower pass. A step at the cap would make an epoch about 21 h: the guard then stops the run
at 30 h with its last epoch's checkpoint.

Adam: as AdamW, about 316 s an epoch, some 270 epochs.

## Reading the stall
- D5's plateau: from the first test metric ≤ 1.1 to the first < 0.5.
- The baseline was still at 0.5615–0.5625 after its 13 steps within 24 h, and at 0.551–0.556 after
  the 14th. So **in wall clock**, GN-200 differs if it falls below 0.5 within 24 h; **in steps or
  epochs** only if it does so by step or epoch 14, and later is undecided. Per step, the test
  metric's resolution is 5 steps.
- λ falls to no less than 2/3 of itself a step in both, so GN-200 goes through the same ramp in a fifth of the
  time. If it leaves the top at the λ and step norm where the baseline began to move (λ about 0.005–0.008,
  steps 13–14), that says the stall is counted in steps, not that the batch removed it; the report
  gives λ and the step norm beside the metric.
- Batch Φ in `gn_steps.csv` is of a different batch each step, so it carries sampling noise the
  baseline's has not.
- GN-200 changes the batch and adds sampling noise at once: it cannot tell H11 from H12 (§5.1).
- Adam: no plateau, and its curve within AdamW's 42–44 spread, is H8's expected first half.
- Seeds 43–44 only where D21 asks, and at the author's go.

## Tests that prove it
No code, so no new test. The script on a stand-in VM and the arms' settings from real runs (Checks).

## Checks
- `bash -n`, and the script on a stand-in VM (fake home, `origin`, cargo, `nvidia-smi`, `flock` and
  trainer): both queues at once with `gn200` and `gnmu0` side by side, each arm's environment with
  stray training variables cleared; a rerun skipping finished runs; bad arms refused before the
  build; the locks; a killed queue resumed from the other GPU; the guard with and without a
  checkpoint; a crash; a run that finished after its script was stopped.
- The real trainer on the Mac (Flex, tiny splits), this branch against `3828594`: the saved training
  configs, `metrics.csv` and `gn_steps.csv` of a `WEIGHT_DECAY=0` AdamW run and a mini-batch chunked
  Gauss–Newton run, equal but for the times.
- No Rust changed, so CI's Rust jobs are skipped by its `changes` filter.

## VM runs
`docs/replication/p5_runs.sh`, one queue per GPU, about 24–25 h each (`gn200` up to the 30 h
guard) plus the first build; the orchestrator runs it:

```sh
cd ~/sciml-rs && git fetch origin && git show origin/replication/cp5-4:docs/replication/p5_runs.sh > ~/p5_runs.sh
tmux new -d -s p5-g0 "GPU=0 RUNS='adam:42' bash ~/p5_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g0.log"
tmux new -d -s p5-g1 "GPU=1 RUNS='gn200:42' bash ~/p5_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g1.log"
```

Copy back `~/sciml-rs/runs/2d_ns_stall_causes/` to the Mac's folder of that name, without
`checkpoint.bin` (kept for a run whose status is `guard`: its only weights), `bin-*/` and
`*.lock`, and the two tee logs.

GN-μ0, when the author asks: `RUNS='gnmu0:42'`, on either GPU.

## Constraints and risks
- Constraint 1: no code changes.
- Each GPU has its own worktree (`~/sciml-rs-wt/cp5-4-g<GPU>`) and target directory: the binary
  writes into the checkout it was built in, and two Gauss–Newton arms have the same run name. The
  finished run is moved to the output folder under its arm's name.
- The GPUs share the host, so a run's seconds depend on the other's load (as CP4.4b's).

## Pending runs
`gn200:43` (GPU 0, tmux `p5-g0`) and `gn200:44` (GPU 1, `p5-g1`), about 21 h each, about 43 GPU-hours: whether
seed 42's stall and its end between steps 16 and 20 hold at the baseline's other seeds. At seed 42's
commit, `8c1cc28`, by `BRANCH`: this branch has since merged `main`'s changes to the crate.

```sh
cd ~/sciml-rs && git fetch origin && git show origin/replication/cp5-4:docs/replication/p5_runs.sh > ~/p5_runs_seeds.sh
tmux new -d -s p5-g0 "BRANCH=8c1cc28 GPU=0 RUNS='gn200:43' bash ~/p5_runs_seeds.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g0.log"
tmux new -d -s p5-g1 "BRANCH=8c1cc28 GPU=1 RUNS='gn200:44' bash ~/p5_runs_seeds.sh 2>&1 | tee -a ~/sciml-rs/logs/p5-g1.log"
```

Copy back as before (VM runs, above).

Seed 42's two runs done 2026-12-24 at `8c1cc28`: `adam:42` `ok`; `gn200:42` `guard`, stopped at 30 h in step 22, its
four epochs within 24 h complete (`results/CP5.4.md`, `results/CP5.5.md`).

## Decided
The first two depart from the plan signed off 2026-12-21; decided 2026-12-23 (the author, through the
orchestrator), each as recommended.
1. **The build.** The proposal's §7.1 has GN-200 run CP4.4b's exact build. Decided: GN-200
   and Adam run this branch's, for the reason above.
2. **CP5.10's order.** The roadmap and §7.1 put the runtime figure before P5's VM runs. It only draws
   finished runs. Decided: CP5.10 after the runs, before P5's reports.

3. **GN-200's seeds 43–44** (the author, 2026-12-25, through the orchestrator): run them at `EPOCHS=4`,
   the 24 h budget and the 30 h guard unchanged. D21 asks for them: the stall differs from the
   baseline's in epochs, oracle calls and wall clock, though not in steps. Seed 42's 20 steps in 24 h were
   its first 4 epochs, so the seeds compare over the same steps, and end normally with weights and `costs.json`.
4. **The PR waits for CP5.10** (the author, 2026-12-25): #337 stays a draft until CP5.10 is merged; its
   runtime figure is then added to `results/CP5.4.md` and `results/CP5.5.md`.

## Open questions
None.
