# CO6.1 The sharded Gauss–Newton step

2026-12-21. Plan: `docs/optimisers/tasks/CO6.1.md`. `GaussNewton::step_sharded`
(`src/neural_operators/optim/gauss_newton/step/sharded.rs`): a Gauss–Newton step whose
products run on replicas of the model, one scoped host thread per replica (D16), with CG, λ,
backtracking and the state on the first (D17). Burn `=0.23.0-pre.2`, flex, f32. No run
directories: the evidence is the tests below and one timing test.

## Equivalence with `step_chunked` (flex, one device)

Two replicas on the one flex device, one chunk each, against `step_chunked` on the same two
chunks (`step/tests.rs`, the 1 → 8 → 1 tanh network on 16 points, chunks of 9 and 7):

| Quantity | Sharded against chunked | Test |
| --- | --- | --- |
| g, J v, the Hutchinson diagonal | bit for bit | `sharded_products_equal_the_chunked_ones_bit_for_bit` |
| Every CG iterate (`keep_ratio` 1.01, every iterate kept), its quadratic; CG's iterations, residual, Ritz values, stop | bit for bit | the same |
| θ after each of three steps; ‖g‖, ‖p‖, the predicted reduction; the accepted iteration, λ and λ's next value; the passes; the state's bytes (warm start, diagonal) | bit for bit | `a_sharded_step_equals_the_chunked_step` |
| Φ before and after | 6.3e-8 relative at most (bound 1e-6) | the same |
| ρ | 1.5e-7 at most (bound 1e-4) | the same |
| The adjoint error | 5.4e-8 at most (bound 1e-6) | the same |

Φ and the adjoint check's inner products are summed per replica and then on the host, where
`step_chunked` takes one device sum (proposal §9), so only they and ρ differ. Three chunks
on two replicas (7 | 5, 4: the J_dᵀ sum grouped otherwise than `vjp_chunks`') match within
replication CP4.4a's tolerances (values 1e-4 relative, ρ 1e-3, θ and the Hutchinson diagonal
1e-4 of their largest entry; `three_chunks_on_two_replicas_match_the_chunked_step`), each step
from the chunked run's state. Chained runs drift apart: CG carries the regrouping's f32
rounding into θ (2.3e-6 relative after step 0 on the Mac), and with ‖g‖ falling tenfold the
gradients' relative gap grows to 1.5e-5, 4.1e-5 and 1.05e-4 over steps 1–3 on the Mac, and
reached 1.3e-4 at step 1 on CI (x86), which failed the first version of this test (#326). On the FNO (`tiny_fno`, one sample
per replica), θ, ‖g‖, ‖p‖ and the passes after two steps are bit for bit
(`tests/gauss_newton_fno.rs`, `a_sharded_fno_step_equals_the_chunked_step`). With no other
device the step is `step_chunked`, report, θ and state bit for bit
(`one_replica_is_step_chunked`). A mutation that squares each replica's J_dᵀz before
summing fails the first test.

## The threads and Burn's autodiff locks (R11)

`sharded_step_host_time` (`tests/gauss_newton_fno.rs`, `#[ignore]`, release): an FNO of width
32, 4 layers, modes 12 at s = 32, a batch of 16 in two chunks of 8; CG fixed at 10 iterations
(relative and progress tolerances 0), no preconditioner, no adjoint check: 43 passes a step.
Serial is `step_chunked` on the two chunks (one thread); threaded is `step_sharded` with a
replica on the same flex device (two threads, the replica's fork included). Each is the
median of three steps after a warm-up, each step from the same weights with a fresh
optimiser; θ after the step was bit for bit equal between the two in every run. Apple M2 Pro
(6 performance and 4 efficiency cores), shared with three other lanes' builds.

| Run | Commit | Load average (1 min) | Serial step (s a pass) | Threaded step (s a pass) | Serial / threaded |
| --- | --- | --- | --- | --- | --- |
| 1 | `37bb609` | not recorded | 8.666 s (0.2015) | 5.582 s (0.1298) | 1.55 |
| 2 | `37bb609` | 55.0 | 4.870 s (0.1133) | 2.301 s (0.0535) | 2.12 |
| 3 | `10a7fc6` | 35.3 | 4.949 s (0.1151) | 4.228 s (0.0983) | 1.17 |
| 4 | `10a7fc6` | 31.7 | 5.586 s (0.1299) | 3.144 s (0.0731) | 1.78 |

`37bb609` took the replicas from the caller; `10a7fc6` forks the replica inside the step (the
code under review), so runs 3 and 4 include that fork.

- **The threads do not serialise.** In every run two threads finished the same 43 passes
  sooner than one, 1.17–2.12×. Burn's process-wide autodiff lock (`burn-autodiff`'s
  `runtime/graph.rs`, `STATE`) is held only to find a node's graph; each graph has its own
  lock, held through its backward. Forked replicas have leaves of their own, so their
  graphs, and their locks, are apart. Replicas sharing leaves would share one graph and
  serialise; `step_sharded` forks its replicas itself, so that cannot happen.
- **Not a speed-up estimate.** Both "devices" are the one CPU; flex parallelises inside
  large operations; the machine was oversubscribed (load 32–55 on 10 cores), where two
  threads also draw a larger share of the CPU than one. The spread between runs (1.17–2.12×)
  is that load's. The two-A100 speed-up is CO6.3's (D19), and cuda's concurrent issue from
  two threads is first exercised by CO6.2b's two-device step.

## Metal

Run 2026-12-21 at `5f468d1`, on the author's go, after the merge of preconditioning CK1.1:
`cargo test --features metal` with the lib's `optim::gauss_newton` tests (46 passed), with
`tests/gauss_newton_fno.rs` (7 passed, the timing ignored) and with `gpu_parity` (9
passed). Metal has one device, so the two replicas share it, as on flex. Every bit-for-bit
assertion holds on Metal, unchanged, the concurrent issue from two threads included; in
`a_sharded_step_equals_the_chunked_step` Φ 4.8e-8 relative, ρ 1.4e-7 and the adjoint error
1.2e-7 apart, within the same bounds. No test or tolerance was changed.

## What was not run

- cuda: none on the Mac; CO6.2b (the VM).
