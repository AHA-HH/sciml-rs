# CP4.4c The profiling probe

Started 2026-12-18 on `replication/cp4-4c`, from CP4.4a's branch (#312), so the chunked path
is what is profiled. Roadmap: CP4.4's sub-task CP4.4c, run before CP4.4b (the author's go,
2026-12-18). Proposal: §7 (cost), R6.

## Goal
Where one Navier–Stokes training step's time goes, and what faster arithmetic would buy,
before CP4.4b's runs of about three days per arm and seed.

## Acceptance (the author's go, 2026-12-18)
On one A100, `train_navier_stokes` at D7's setting:
1. One Gauss–Newton step (the full batch in chunks of 50; CP4.4a's code): its time split into
   forward passes, backward passes, the finite-difference J v forwards, CG's own vector work,
   and host overhead (GPU idle time), with how each was measured.
2. One AdamW epoch, or a fixed number of batches: its time per batch.
3. Both with TF32 on (`cubek.toml`'s `allow_tf32 = true` in the VM worktree only, never
   committed), and AdamW with `MIXED_PRECISION=1` (Gauss–Newton rejects mixed precision,
   unchanged): the speed-up, and the accuracy cost as the change in loss or test metric over
   the probe's steps.
4. The per-pass cost against PETScML's on the same GPU: CP4.2's 320–346 s per CG iteration,
   and Burgers' oracle calls per second (P2's gate, §2.2).

About 1–2 h of GPU time, one script run by the orchestrator. No change to defaults or to
constraint 1. The results go to the author with a recommendation: run CP4.4b as planned, or
change something first (each change a decision for the author).

## Read first
`docs/replication/results/CP4.4.md` (the memory probe: 0.26–0.33 s per sample-pass),
`results/CP4.2.md` (PETScML's costs), `gates/P2.md` §2.2, `tasks/CP4.4a.md`,
`optim/gauss_newton/{products,step,cg}.rs` (what a step runs), `cubek.toml`.

## Changes
- `spikes/ns_profile/` (new spike, a non-default workspace member, outside CI): `ns_profile`
  times the parts of one chunk of 50 on `train_navier_stokes`'s model and data, each part
  synchronised to the host, once untimed (autotune), then 3 times (median reported):
  `residual` (one forward with the autodiff graph, then an untimed backward that frees it),
  `vjp` (Jᵀu: one forward, one backward),
  `jvp` (J v: two forwards without autodiff), `cg_vectors` (one CG iteration's vector work on
  the 6.56 M parameters, taken as three dot products, three axpys and two scalings).
- `docs/replication/cp4_4c_profile.sh`: the VM script (below).
- Nothing in the crate: no profiling hook, no default changed.

## Method
The step's time is the step's wall time from `gn_steps.csv`; its parts are the pass counts
there (forward and backward) times the spike's unit costs per chunk, scaled by the chunks:
- backward passes × (vjp − residual): the backward share;
- the J v forwards: CG's products (its iterations, plus the warm start's product and the one of a
  negative-curvature stop) and the adjoint check's × jvp;
- the tracked forwards (the gradient's, whose residual also gives Φ, and each Jᵀu's: CG's,
  the Hutchinson probes', the adjoint check's) × residual;
- the candidates' Φ forwards (ρ's and any backtracking's), which carry no autodiff, × jvp / 2
  (corrected 2026-12-22);
- CG's vector work: CG iterations × `cg_vectors` (an underestimate: a preconditioned iteration
  takes five dot products, four axpys and a division, the part three dots, and each dot is a
  host synchronisation; to be said in the results);
- the remainder: host overhead (the sync points; the loader and the metrics' forward run
  before the step's clock starts, so they are in the epoch's time only), set beside
  the GPU's idle share from `nvidia-smi --query-gpu=utilization.gpu` every 0.5 s (a sample is
  idle at 0 %; the sampling is coarse, so the share is indicative).
The runs are reduced to fit the budget: 100 samples in chunks of 50 (two chunks; the per-chunk
cost is the full batch's, which has 20 chunks, so the full-batch step is 10× each pass's cost,
an extrapolation stated as such); two Gauss–Newton steps (step 0 carries the Hutchinson probes
and the adjoint check, step 1 is a plain step); five AdamW epochs of 10 batches of 10 (two
until 2026-12-22, which the trainer refuses: AdamW's rate halves every `EPOCHS / 5` epochs, so
5 is the fewest). The three AdamW arms share seed and schedule, so their losses and test
metrics compare epoch by epoch; the rate halves after every epoch, so the metrics are the
probe's, not a training result. The time per batch is the median of rows 1–4's `epoch_time_s`
over 10 batches, row 0 left out (autotune). That time includes the test evaluation, one plain
forward over 50 samples: the spike's jvp / 2 at the same arithmetic (f32 for the mixed arm,
whose evaluation is f32) is subtracted first, an approximation, as the evaluation's batches are
smaller than 50.

Changed in the results (2026-12-22): that subtraction is not used. The same evaluation, timed
before training (`initial.json`), took 6.76 s in f32, tuning included, less than the 11.5 s of
jvp / 2. The time per batch is given as a range instead: the median epoch less that 6.76 s, and
the median epoch whole, each over 10 batches.

## VM runs
`docs/replication/cp4_4c_profile.sh`, GPU 1, about 2 h (spike 2 × ~10 min, Gauss–Newton
2 × ~30 min, AdamW 3 × ~10 min, the 8.65 GB file read by each run). Copy back
`runs/2d_ns_profile/` (the logs, the utilisation samples, the run directories without
`checkpoint.bin` or `bin-*/`) and the tee log. It decides the recommendation for CP4.4b.

## Checks
`cargo fmt --all -- --check`;
`cargo clippy --release -p ns-profile-spike --all-targets -- -D warnings`;
`cargo test --release -p ns-profile-spike`; the spike on the Mac (Flex, chunk 2, 1 repetition);
`bash -n` and a stand-in run of the script; the crate's checks are CP4.4a's (no crate file
changes here).

Ran 2026-12-18: fmt and clippy of the spike pass; the spike on the Mac (Flex, chunk 2, one
repetition): residual 14.9 s, vjp 37.8 s, jvp 31.0 s, cg_vectors 0.024 s (4 min with the
file's read); `bash -n`; the script's loop on stand-ins (fake `nvidia-smi`, trainer and spike;
GNU `sed -i`): each case with the right `cubek.toml`, a failing case stops the run with
`cubek.toml` restored, a rerun skips the done cases and prints the results.

## Constraints and risks
- Constraint 1: no crate code changes; TF32 only in the VM worktree's `cubek.toml`, restored
  by the script's exit trap and at its next start.
- Burn's cuda f32 FFT and matmul autotune on first use: each part's first run is untimed.
- The utilisation sampling cannot attribute idle time to a phase; the remainder of the
  step's time after the measured parts is the attribution.

## The spike's memory (2026-12-22)
- The failure (2026-12-19, the A100): `spike_f32` stopped out of memory at a chunk of 50, in
  its first timed part after `residual`, Jᵀu (6.7 GB requested at `param_vec.rs:70`, the sync
  that runs the backward).
- The cause is the spike's, not the training path's. Burn frees a recorded graph only during a
  backward (burn-autodiff's `free_unavailable_nodes`); dropping the tensor frees nothing. The
  `residual` part ran four tracked forwards (one untimed, three timed) without a backward, so
  Jᵀu ran with four more graphs of 50 samples allocated. The setup's tracked forward added one
  to its own Jᵀu in the same way.
- The fix: each timed `residual` forward is followed by an untimed backward, synchronised, that
  frees its graph; the setup's residual is taken without autodiff, and its Jᵀu synchronised
  before the first timed part. The four parts, what each one times and the 3 repetitions are
  unchanged.
- The test (`profile_peaks_at_one_graph`, Flex, a small `FNO<5>`, live heap bytes counted by
  the test binary's allocator): the whole profile's peak is 1.04 times one Jᵀu's, the bound
  1.25. With the `residual` part's backward removed it is 5.0 times, with the setup's forward
  tracked 2.0 times; both fail.
- Not shown on the Mac: the A100's peak (its allocator pools and its fused kernels differ).
- Ran 2026-12-22 on the Mac: fmt, clippy (`--all-targets`) and the test of the spike pass; the
  spike on the Navier–Stokes file (Flex, chunk 2, one repetition): residual 5.4 s, vjp 10.0 s,
  jvp 7.7 s, cg_vectors 0.015 s, 97 s in all.

The script, 2026-12-22 on the Mac, on stand-ins (`git`, `cargo`, `nvidia-smi`, the spike) with
the real trainer (Flex, 2 + 2 samples): the three AdamW cases train their five epochs, each with
its `cubek.toml`, which is restored; with `EPOCHS=2` put back the script stops in 3 s, before
any case, with the trainer's message and no directory left.

## Pending runs
None. All seven cases done on the VM 2026-12-22, exit code 0, 57 min in all without the builds
(`gn_f32` 1,071 s, `gn_tf32` 1,025 s, `adamw_f32` 258 s, `adamw_tf32` 189 s, `adamw_mixed` 392 s,
`spike_f32` and `spike_tf32` 251 s each). `spike_f32` passed Jᵀu at a chunk of 50, where it had
run out of memory. Results: `results/CP4.4.md`, "CP4.4c: the profile".

## Open questions
None.
