# CM1.8d The peak memory per process

Started 2026-12-22 on `operators/cm1-8d`. Roadmap: "CM1.8d The peak memory per process", CM1.8b's
follow-up, on the author's go of 2026-12-22. Proposal: §5 (training parity compares "peak
memory"); §1.4, §2. Results so far: `docs/operators/results/cm1-8.md`, "Memory".

## Goal

Measure the peak GPU memory of the training process in this crate and in `neuraloperator` 2.0.0,
by the same method, on CM1.8b's two arms.

## Acceptance (roadmap *Done when*, verbatim)

- "`results/cm1-8.md`'s Memory section gives, per arm and library, the process's peak from
  `nvidia-smi --query-compute-apps` on an otherwise idle A100, with each library's own figure
  beside it, and M1's gate report points to it."

## Read first

- `docs/operators/results/cm1-8.md` ("Memory"), `docs/operators/tasks/CM1.8.md` ("VM runs").
- `tools/parity/train/train_poisson.py`, `docs/operators/cm2_2e_runs.sh`.

## Changes

- `docs/operators/cm1_8d_runs.sh`: the VM script.
- `tools/parity/train/train_poisson.py`: `costs.json` also records
  `torch.cuda.max_memory_reserved` (one line). No crate code (the author, 2026-12-22: if it must
  change, stop and ask).
- After the runs: `results/cm1-8.md` (Memory), `gates/M1.md` (one dated sentence at §3's training
  parity), the roadmap (tick, status, CM5.6b's "missing per-process memory figure"),
  `progress.md`, `docs/experiments.md` (the row; out of the Queue).

## The runs

- **Four measured runs:** arms A and B of CM1.8 in each library, seed 42, CM1.8b's commands with
  fewer epochs. The code is this branch's (`main` at `834c80a`), not CM1.8b's `606ed7d`; 2.0.0's
  environment is CM1.8b's lock.
- **30 epochs for the crate, 100 for 2.0.0.** The peak comes early and stays. In CM1.8b's log of GPU 1, crate arm A's seed 42,
  alone on the GPU, reached 983 MiB within 17 s, during epoch 0 (15.8 s), and did not move in the
  next 30 minutes, about 300 epochs and 12 checkpoints. 30 epochs cover epoch 0, the test passes,
  the checkpoint at epoch 25 and the one at the end; the final prediction runs in both. 2.0.0's
  epochs take 0.7 to 1 s, so it runs 100, for the training to outlast Python's start. Arm B has no
  such record, so the samples must show it: a run counts only if its peak is reached in the first
  half and held (`peak_at_s`, `samples_at_peak`); otherwise it is repeated with more epochs
  (`EPOCHS`, `REF_EPOCHS`: the script skips a case only at the epochs it was run at).
- **Two warm-up runs** of the crate, 2 epochs an arm, first. A new worktree has no autotune
  cache, and Burn tunes its kernels during epoch 0 (60–80 s cold against 16–18 s warm in
  CM1.8b); CM1.8b's runs were warm. They are sampled too, so tuning's own peak is known.
- **The sampler:** about twice a second, `nvidia-smi --query-compute-apps=pid,used_memory` on the
  run's GPU, the row of the run's own PID. Each run is one process, launched directly (the
  environment's Python, not `uv run`), so its PID is its whole tree. The same samples hold the
  number of other compute processes and the GPU's total. A run starts only on a GPU without
  compute processes (checked before the build too); one that arrives later is counted (`samples_with_others`) and leaves the
  per-process figure valid, not the device's.

| Figure | Crate | 2.0.0 | Includes |
| --- | --- | --- | --- |
| Process (the comparison) | yes | yes | CUDA context, the allocator's pool, everything mapped |
| Device, less its idle level | yes | yes | the same, from the GPU's side: a check on the process figure |
| `max_memory_reserved` | – | yes | the caching allocator's pool, without the context |
| `max_memory_allocated` | – | yes | live tensors only |

The crate has no allocator figure of its own (`costs.json` says `"peak_gpu_memory":
"unavailable"`); its own figure is the device's.

## Tests that prove it

No crate code, so none new. The script's stand-in on the Mac ("Stand-in" below), and three
checks on the results: the process and device figures agree; torch's reserve plus a context
gives 2.0.0's process figure; crate arm A is near CM1.8b's 983 MiB (device level).

## Checks

`/verify` (a script, one Python line and docs: no Rust check applies), `bash -n`.

## VM runs

`docs/operators/cm1_8d_runs.sh`, GPU 0 (`GPU` overrides). About 25 min: 5 min of build (CM1.8b's
took 5 min 1 s), the Python environment, then about 15 min of runs, from CM1.8b's s/epoch:
warm-ups about 3 min, crate A 3.5 min, crate B 4 min, 2.0.0 1.5–2 min each.

```sh
git -C ~/sciml-rs fetch origin && git -C ~/sciml-rs show origin/operators/cm1-8d:docs/operators/cm1_8d_runs.sh > /tmp/cm1_8d_runs.sh
tmux new -d -s cm1-8d "GPU=0 bash /tmp/cm1_8d_runs.sh 2>&1 | tee -a ~/sciml-rs/logs/cm1-8d.log"
```

Copy back, to the Mac's `runs/2d_poisson_neuralop_memory/`: the worktree's
`runs/2d_poisson_neuralop_memory/` without `checkpoint.bin`, `*.bpk` and `*.npz`, and
`~/sciml-rs/logs/cm1-8d.log`.

It decides nothing: memory is reported, not gated (CM1.8, decision 2).

## Stand-in (Mac, 2026-12-22)

The script under a fake `$HOME`, `nvidia-smi`, `cargo` and `uv`, with stubs for the crate's
binaries and the real `train_poisson.py` in 2.0.0's locked environment on the CPU (2 epochs, 40
samples). Five cases: a full run writes the six rows, and a second one at another `EPOCHS`
skips all but the two crate runs it changes; a kill
during the second case leaves no process, and a rerun redoes only from there; a GPU with a
foreign compute process is refused; a run whose PID is never seen fails; a failing run stops the
script with its log. The torch figures were filled in by the stand-in: on the CPU they are null.

## Constraints and risks

- Constraint 1: no crate code changes, so every FNO output is unchanged.
- Graphics processes on GPU 0 (Xorg and gnome-shell, about 145 MiB) are not compute processes:
  only the device figure holds them, and its idle level is taken off.
- A spike shorter than the sampling interval can be missed: torch's own counters check this for
  2.0.0; the crate has no such check (its autotuning showed spikes of one to three samples).
- One seed: memory does not depend on the seed's values.

## Pending runs

None. The six runs ran on GPU 0 on 2026-12-22, 20:25–20:38, no other compute process in any
sample; files on the Mac in `runs/2d_poisson_neuralop_memory/`. Results `results/cm1-8.md`,
"Memory".

## The checks on the results

- **Process and device agree:** yes, the device's peak 9–11 MiB above in all six runs.
- **torch's reserve plus a context gives 2.0.0's figure:** yes, plus 524 MiB in both arms.
- **Peak in the first half and held:** crate A, crate B (at 93 of 202 s) and 2.0.0 A, yes. 2.0.0 B,
  **no as written**: 1004 MiB held through training, then 1006 in the last second, as training
  ended and the final prediction ran. Not repeated, a departure from this plan's rule: more epochs would move that step
  later, not remove it, and it is 0.2 %.
- **Crate arm A near CM1.8b's 983 MiB:** **no**, 857 MiB at device level against 982, idle taken
  off. The cause was not looked for; the report draws no conclusion on arm A's order. Arm B agrees
  (931 against 928).

## Open questions

Proposal §5 and §10.1 still say CM1.8b has no comparable memory figure: the PR's question 1.
