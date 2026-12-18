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
  `residual` (one forward with the autodiff graph), `vjp` (Jᵀu: one forward, one backward),
  `jvp` (J v: two forwards without autodiff), `cg_vectors` (one CG iteration's vector work on
  the 6.56 M parameters, taken as two dot products, three axpys and one scaling).
- `docs/replication/cp4_4c_profile.sh`: the VM script (below).
- Nothing in the crate: no profiling hook, no default changed.

## Method
The step's time is the step's wall time from `gn_steps.csv`; its parts are the pass counts
there (forward and backward) times the spike's unit costs per chunk, scaled by the chunks:
- backward passes × (vjp − residual): the backward share;
- the J v forwards: CG iterations (plus the warm start's product and the adjoint check's)
  × jvp;
- the other forwards (Φ, the gradient's and each Hutchinson probe's forward, the
  backtracking's Φ) × residual;
- CG's vector work: CG iterations × `cg_vectors`;
- the remainder: host overhead (the loader, the metrics' forward, the sync points), set beside
  the GPU's idle share from `nvidia-smi --query-gpu=utilization.gpu` every 0.5 s (a sample is
  idle at 0 %; the sampling is coarse, so the share is indicative).
The runs are reduced to fit the budget: 100 samples in chunks of 50 (two chunks; the per-chunk
cost is the full batch's, which has 20 chunks, so the full-batch step is 10× each pass's cost,
an extrapolation stated as such); two Gauss–Newton steps (step 0 carries the Hutchinson probes
and the adjoint check, step 1 is a plain step); two AdamW epochs of 10 batches of 10.

## VM runs
`docs/replication/cp4_4c_profile.sh`, GPU 1, about 1.5 h (spike 2 × ~10 min, Gauss–Newton
2 × ~30 min, AdamW 3 × ~5 min, the 8.65 GB file read by each run). Copy back
`runs/2d_ns_profile/` (the logs, the utilisation samples, the run directories without
`checkpoint.bin` or `bin-*/`) and the tee log. It decides the recommendation for CP4.4b.

## Checks
`cargo fmt --all -- --check`; `cargo clippy --release -p ns-profile-spike -- -D warnings`;
the spike on the Mac (Flex, chunk 2, 1 repetition); `bash -n` and a stand-in run of the
script; the crate's checks are CP4.4a's (no crate file changes here).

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

## Pending runs
The script, at the orchestrator's run.

## Open questions
None.
