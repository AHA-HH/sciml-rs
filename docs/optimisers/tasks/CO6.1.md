# CO6.1 The sharded Gauss–Newton step

Started 2026-12-21 on `optimisers/co6-1`. Roadmap: "CO6.1 The sharded Gauss–Newton step. In
`optim/gauss_newton/` only (generic over any Burn `Module`, nothing from `models/` or
`training/`): a step over D model replicas, each with a shard of the step's chunks
(proposal §14.2): per device r_d, J_d v and J_dᵀ u_d on a host thread of its own (D16); only
parameter-sized vectors between devices, CG, λ, backtracking and `GaussNewtonState` on the
first (D17); one ε for every device's JVP; the Hutchinson probes drawn at the full residual
length and split by device. One replica calls `step_chunked` unchanged. It takes one chunk
list per replica, already split (the trainer applies `shard` in CO6.2a); Σ_d J_dᵀ z_d summed
before squaring for the Hutchinson diagonal; bounds `M: Send`, `P: Sync`, `P::Batch: Send`
on the new function only." Proposal: §14.2, §14.5, §8 (R9–R11), §9 (O6). Decisions D15, D16,
D17 (signed off 2026-12-21).

## Goal
`GaussNewton::step_sharded`: one Gauss–Newton step whose batch products run on D model
replicas at once, one host thread each, with the optimiser itself on the first.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
"On flex, two replicas naming one device, one chunk each, against `step_chunked` on the two
chunks: g, J v, every CG iterate and the Hutchinson diagonal bit for bit; Φ, ρ, λ's next
value and the adjoint error within a stated f32 tolerance (Φ summed per device, proposal
§9); three chunks on two replicas within f32; the threaded host time of a product against
the serial one on flex (Burn's autodiff lock, R11); constraint 1 shown
(`tests/fno_bit_identity.rs`'s dumps `cmp`-equal to `main`'s)."

Proposal §9 (O6): "the J_dᵀ sum taken in `vjp_chunks`' order"; §14.5: "the one-device step
is `step_chunked`, not a one-replica instance of the new code".

## Read first
`src/neural_operators/optim/gauss_newton/step.rs` (`step_chunked`, `preconditioner`,
`hutchinson_chunks`, `select`, `next_lambda`, `Passes`, the pass constants),
`products.rs` (`residual_and_gradient_chunks`, `jvp_chunks`, `vjp_chunks`,
`adjoint_error_chunks`), `param_vec.rs` (`replace` moves each part to its parameter's
device); `training/data_parallel.rs` (`shard`, `Replica`, `fork`); Burn's
`burn-autodiff/src/runtime/graph.rs` (R11) and `burn-core`'s `Param::fork`.

Facts checked in Burn 0.23.0-pre.2 before planning:
- Autodiff's process-wide `STATE` lock is held only to look up a node's graph; each graph
  has its own mutex, held through its `backward`. Graphs that share a node are merged. So
  replicas must not share parameter nodes: `Module::fork` (`to_device(..).detach()` then
  `require_grad`) gives each replica fresh leaves with the same `ParamId`s, and
  `with_params` after an accepted step makes fresh leaves per replica. Two replicas that are
  plain clones would share leaves, so one graph and one lock (the tests fork).
- cubecl maps a thread's stream id onto a fixed pool (`id % max_streams`), so a new scoped
  thread per product does not grow the number of cuda streams (CO6.2b sees cuda first).

## Changes
- New `src/neural_operators/optim/gauss_newton/step/sharded.rs` (about 300 lines), a child of
  `step` so it reuses `select`, `next_lambda`, `Passes`, the pass constants and
  `squared_norm` without changing them; `step.rs` gains only `mod sharded;`.
  - `pub fn GaussNewton::step_sharded(&mut self, replicas: Vec<M>, problems: &[P], shards:
    &[Vec<P::Batch>]) -> (Vec<M>, GnStep)`: replica d's model, its problem (its decoder on
    its device: CO6.2a's `GridResidual` per replica) and its chunks, in device order. One
    replica: `step_chunked(model, &problems[0], &shards[0])`, unchanged. Otherwise the
    step of `step_chunked`, line for line, with the products below; the report, the pass
    counts and the state as on one device (a pass over every chunk of every replica is one
    pass). Accepted: θ + p written to every replica (`with_params`, which moves it).
  - Products, each replica's part on a scoped host thread of its own (D16), results joined in
    device order, a thread's panic resumed on the caller: the residual and Jᵀr (r_d stays on
    its device; Φ = ½ Σ_d ‖r_d‖², each device's sum on the host in f64); J_d v with one ε
    from ‖θ‖ and ‖v‖ on the first device, then J_dᵀ(J_d v) on the same device (J_d v never
    leaves it); J_dᵀ z_d for the Hutchinson probes, z drawn on the host at the full residual
    length as `hutchinson_chunks` draws it, replica d taking its range; Φ at θ + p; the
    adjoint check (⟨u_d, J_d v⟩, ‖u_d‖², ‖J_d v‖² to the host as scalars).
  - What crosses (D17): v, θ + p and the accepted θ to every replica; each J_dᵀ(·) summed
    onto the first replica by a transfer and an add in device order, `acc.axpy(1.0, part)`
    as `vjp_chunks` sums its chunks; CG, λ, backtracking, the warm start, the diagonal and
    `GaussNewtonState` on the first.
  - Bounds on the new function only: `M: Module + Sync`, `P: LeastSquares<M> + Sync`,
    `P::Batch: Sync` (scoped threads borrow each replica's model, problem and chunks; the
    roadmap's `Send` bounds were written for owned workers). `step_chunked`'s signature
    and body unchanged.
  - Panics: no replicas; problems or shards not one per replica; a replica without chunks.
- The preconditioner's staleness rule and the report assembly are repeated in `sharded.rs`
  rather than shared with `step_chunked`, which §14.5 and the roadmap keep unchanged.
- Docs: the module doc of `gauss_newton/mod.rs` names the sharded step; root `CLAUDE.md`'s
  Layout entry for `optim/gauss_newton/` gains one clause.
- Public API: `GaussNewton::step_sharded`. No new type. Conventions: none.

## Tests that prove it
In `step/tests.rs` (the step's fixtures: `Mlp`, `MlpFit`, `curve`, `rows`), two replicas on
the one flex device, the second `fork`ed:
1. `sharded_products_equal_the_chunked_ones_bit_for_bit`: one chunk per replica against
   `step_chunked`'s helpers on the two chunks: g (`residual_and_gradient_chunks`), J v
   (`jvp_chunks`, the replicas' parts concatenated), the Hutchinson diagonal
   (`hutchinson_chunks`), and `cg` with each curvature product at `keep_ratio` 1.01 (every
   iterate kept below 100 iterations): every iterate's bits, its quadratic, the iteration
   count, the residual, the Ritz values and the stop equal.
2. `a_sharded_step_equals_the_chunked_step`: three steps (Hutchinson every 2, adjoint check
   every step) of `step_sharded` against `step_chunked`: every replica's θ after each step
   bit for bit equal to the chunked model's; `grad_norm`, `step_norm`, CG's iterations,
   residual, Ritz values and stop, the accepted iteration and the passes equal; the state's
   bytes equal (λ, warm start, diagonal); Φ before and after to 1e-6 relative, ρ to 1e-4
   absolute, the adjoint errors to 1e-6 absolute (Φ summed per device; f32 sums of a
   sixteen-sample residual; tolerances fixed before the run and reported with the margin
   measured); λ's next value equal.
3. `three_chunks_on_two_replicas_match_the_chunked_step`: chunks of 7, 5 and 4 samples, the
   first replica one, the second two (so the sum is grouped differently from
   `vjp_chunks`'), two steps against `step_chunked` on the three: CP4.4a's tolerances (values
   1e-4 relative, ρ 1e-3 absolute, θ 1e-4 of its largest entry), counts and λ's next equal.
4. `one_replica_is_step_chunked`: one replica gives `step_chunked`'s report and θ bit for bit.
5. `step_sharded_needs_a_chunk_list_per_replica` (`should_panic`).

In `tests/gauss_newton_fno.rs` (the FNO lives outside `src/`'s `optim/`):
6. `a_sharded_fno_step_equals_the_chunked_step`: `tiny_fno` and a fork, one sample each,
   two steps against `step_chunked` on the two samples: θ bit for bit, the counts equal.
   It also shows `FNO<4>` meets the bounds (CO6.2a's model).
7. `sharded_step_host_time` (`#[ignore]`, release, by hand): an FNO of width 32, 4 layers,
   modes 12 at s = 32, a batch of 16 in two shards of 8, CG fixed at 10 iterations, no
   preconditioner: the median over three steps of `step_chunked` on the two shards (the
   serial issue, one thread) and of `step_sharded` on two replicas (two threads), seconds per
   pass and the ratio, printed; θ bit for bit between the two. No timing asserted.

Constraint 1: `tests/fno_bit_identity.rs` in release on this branch and on `main` (`877ba10`)
in a second worktree, every dump `cmp`-equal; the existing suite unedited.

## Checks
`/verify`: fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc`; `datagen` not
needed (no `datagen` code); metal: the new tests in `step/tests.rs` and
`tests/gauss_newton_fno.rs` with `--features metal` (the threads issue metal work
concurrently on one device), said whether run. Test 7 in release; its numbers to
`docs/optimisers/results/CO6.1.md` (flex, M2 Pro, 10 cores) and a row in
`docs/experiments.md`.

## VM runs
None (the two-A100 measurement is CO6.3; cuda's first two-device step is CO6.2b).

## Constraints and risks
- Constraint 1: `step_chunked`, `step`, the products and `step.rs`'s helpers are not
  edited; the one-replica case calls `step_chunked`. The dumps show it.
- R11: on flex the threads run flex's kernels on the CPU's cores (flex uses rayon inside
  large ops), so test 7 measures autodiff's locks and the host's issue, not a GPU's overlap;
  its ratio says whether the threads serialise, not CO6.3's speed-up.
- The other lane in `optim/gauss_newton/` (preconditioning CK1.1, `dual.rs`) shares
  `mod.rs`'s module doc at most; conflicts resolved by merging `origin/main`.

## Pending runs
None.

## Open questions
None.

## Outcome (2026-12-21)
Done as planned, with these departures, all from the code-quality review (APPROVE with
findings, no blockers; report
`docs/code-quality/thermo-nuclear-review-2026-12-21-optimisers-co6-1.md` in the main
checkout):
- **One model in and out** (finding 5): `step_sharded(model, problems, shards, devices) ->
  (M, GnStep)`, `devices` the devices after the model's. The step forks a replica onto each
  at its start (θ sent there, fresh autodiff leaves) and drops them at its end, so replicas
  can neither drift apart nor share leaves; no `devices` is `step_chunked`. CO6.2a's trainer
  keeps one model, as one-device Gauss–Newton does.
- **The products' pieces shared, not copied** (finding 2, part of 3): `products.rs` gains
  `fd_step` (ε), `jvp_chunks_at` (J v with ε given) and `adjoint_ratio`; `jvp`, `jvp_chunks`
  and `adjoint_error_chunks` call them, the same operations in the same order (the dumps
  below). `step.rs`'s helpers (the preconditioner's rule, the probe draw) stay repeated in
  `sharded.rs`, as `step.rs` is where preconditioning CK1.1 works; the step's body is
  repeated too (§14.5). Both fold onto CK1.1's shared parts in the new roadmap task CO6.5.
- `RelResidual` (`tests/gauss_newton_common/`) reads its sizes from the batch, replacing a
  copy for chunks (finding 7); test 2's Φ bound is the plan's 1e-6 (finding 6; measured
  6.3e-8).
- Metal: first deferred (the Mac's disk); then run on the author's go at `5f468d1`: the
  `optim::gauss_newton` tests (46), `tests/gauss_newton_fno.rs` (7) and `gpu_parity` (9)
  passed, the bit-for-bit assertions included, both replicas on Metal's one device.

- After CI (2026-12-21): test 3 starts each step from the chunked run's state (chained runs
  drifted past 1e-4 on x86, the results doc); then `origin/main` merged (preconditioning
  CK1.1, #328): the tail takes `Selection::outcome` and `Outcome`, and `step_sharded`
  refuses `Solve::Dual` (`step_sharded_refuses_the_output_space_solve`) until CO6.5.

Results: `docs/optimisers/results/CO6.1.md`. Constraint 1: `fno_bit_identity` in release on
`10a7fc6` and on `main` (`877ba10`, a second worktree): all 8 dumps `cmp`-equal.
