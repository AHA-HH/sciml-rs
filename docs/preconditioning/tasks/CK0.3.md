# CK0.3 The NTK study

Started 2026-12-15 on `preconditioning/ck0-3`. Roadmap: "CK0.3 The NTK study. The example
`ntk_study` (Mac, `datagen`)". Proposal (`docs/design/ntk-preconditioning.md`, draft 0.2):
§10; §1.1 (HC1), §2.1, §2.2, §3, §5, §8, §9.

## Goal

Measure, on three trained Poisson FNOs, whether the per-sample tangent kernel is HODLR
compressible, how much it differs between samples, and how far each candidate preconditioner
lowers the condition number, so that K0's gate, D3 and D4 can be decided.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "the tables in `docs/preconditioning/results/CK0.3.md`, with HC1 and the gate's κ bar
judged; D3 (whether K0 asks for C3) and D4 proposed." The tables: "Kᵢ dense for 4 samples at
s = 32 and 64 from the three runs of proposal §3; HODLR ranks at 1e-1 and 1e-2; the spread
between samples' kernels and the size of a few cross-sample blocks; κ of K + λI under C1, C2
and C3, and beside them under a Nyström preconditioner (column sampling; reference D-NGD,
arXiv:2505.21404, CK0.1's note A3); the products C2's peeling needs, 2(k + p)·levels + leaf
size".

Gate (proposal §10): "go on if HC1 holds and C2 lowers κ at least 10× below C1 with at most
500 products." HC1: "HODLR-compressible to a preconditioner's accuracy (relative 1e-1 to
1e-2) at ranks k ≤ 32, and the kernels of different samples differ little, so one mean kernel
can serve the batch."

Added by the author's task brief (2026-12-15): the two limits CK0.2 found, measured on the
real kernel: the budget of 500 single-sample products at b = 1 and at b > 1 samples per probe;
`peel` against `from_dense` at the same rank.

## Read first

`hmatrix/` (`peel`, `Hodlr`, `ClusterTree`); `examples/predict/poisson_conditioning.rs` (the
sample set, `samples_at`, the sine modes); `training/gn.rs` (`GridResidual`);
`optim/gauss_newton/products.rs` (`vjp`); `layers/spectral_convolution/mod.rs` (the weights'
layout); `docs/poisson2d/phase10/conditioning.md`; CK0.2's plan, "Two limits for CK0.3".

## Changes

`examples/predict/ntk_study/` (`main.rs`, `kernels.rs`, `linalg.rs`, `measure.rs`, `tables.rs`), registered
in `Cargo.toml` (`datagen`, `test = true`), and the report. Nothing in `src/`; `hmatrix/`'s API is used as it is. Two commands, so that the
tables can be redone without the products; both resumable (the author, 2026-12-15): a rerun
skips the blocks on disk and the measurements already in each directory's `measurements.tsv`:

- `ntk_study kernels <out_dir> <s> <run_dir>...`: the dense blocks Kᵢⱼ = JᵢJⱼᵀ, i ≤ j (at
  s = 64 only i = j and i = 0), of the first 4 samples of Phase 7's subset 0 (the normalisers
  refit at s), as `.npy`. Jᵢ by one VJP
  per grid point of `GridResidual` on a batch of sample i alone, so Kᵢⱼ carries no 1/B. The
  products K v of training use finite-difference JVPs; their relative error (about 1e-5)
  times the largest eigenvalue (about 4e3) would hide the small eigenvalues, so K is the f64
  Gram of the f32 gradients. Jᵢ is 38.8 GB at s = 64, so each spectral weight's gradient is
  stored by its exact rank-one factors per mode (one sample's gradient is
  conj(x̂(in)) ⊗ ĝ(out)), what they miss checked to be below 1e-5 on every gradient.
- `ntk_study tables <out.md> <in_dir> ...`: the tables.

Definitions:

- **The shift.** In a batch of B the block is Kᵢ/B, so K + λI is (Kᵢ + BλI)/B. B = 100 (D5's
  full batch), λ ∈ {1e-2, 1e-5, 1e-8}: about the last λ of T4's run (1.7e-2), an intermediate
  one, and the floor GN200-D ends at.
- **κ** = the ratio of the extreme eigenvalues of P^(−1/2)(Kᵢ + BλI)P^(−1/2), dense, f64.
- **P** = V(max(Λ, 0) + Bλ)Vᵀ from the eigendecomposition of the arm's approximation, as
  proposal §5.2 applies it; a negative eigenvalue left by truncation is clamped to 0.
- **Held-out sample.** K̄ and d̂ for sample i are means over the *other* samples: the mean of
  a batch of 100 hardly contains i, and the mean of 4 would.
- C1: d̂ the exact mean diagonal in the sine basis (the limit of its Hutchinson probes, which
  favours C1), the tensor product of a 1D basis: the s − 2 sine modes and the two end
  points' unit vectors, where every sine vanishes.
- C2: `peel` and `from_dense` on K̄ (b = 1 and 3), and K̄ itself, uncompressed, C2 without
  compression, also rescaled to ‖Kᵢ‖. C3: `peel` and `from_dense` on Kᵢ. `peel` takes p = k:
  on the first kernels built, p = 8 was 4 to 7 times less accurate at the same products.
- **The floored shift**, added after the first kernels: each arm also with P's shift
  max(Bλ, δ), δ = ‖Kᵢ − K̂‖₂ the approximation's error, since an approximation in error by
  δ ≫ Bλ can make κ worse than no preconditioner.
- **CG iterations**, beside κ: to a relative residual of 1e-2 on a right-hand side with equal
  parts in every eigenvector, since κ alone does not see clustered eigenvalues and HC2 is
  stated in iterations. The gate is judged on κ.
- Nyström: ℓ columns of K̄ drawn uniformly, C W⁺ Cᵀ; ℓ = 500 products at b = 1.
- **The batch system** (risk 4 of §8): κ of the whole 4-sample matrix [Kᵢⱼ] at s = 32 under
  the block-diagonal arms and a global Nyström (500 columns, and the 200 that cost 500
  products), since the κ above ignores the cross-sample
  blocks, which CG sees.

## Tests that prove it

In the example: the factored Jacobian's Gram against ⟨vjp, vjp⟩ dot products of a small FNO,
same-sample and cross-sample (f32 rounding); κ against closed forms (P = K gives 1; a diagonal
matrix under the identity); a full-rank Nyström equals K; C1 on a matrix diagonal in the sine
basis gives κ = 1. Measured: the top eigenvalue against Phase 10 T6's sine diagonal.

## Checks

`/verify` with the `datagen` line; `git diff origin/main -- src` empty.

## VM runs

None.

## Constraints and risks

Constraint 1: no file of `src/` changes. `runs/` and `datasets/` are read from the main
checkout and never written; the kernels go to this worktree's git-ignored `runs/ntk_study/`.
Four samples and three runs: a feasibility study, not statistics.

## Pending runs

None.

## Record

Done 2026-12-15: `docs/preconditioning/results/CK0.3.md`. HC1 holds for the ranks and fails for
the spread between samples; the gate's κ bar is not met. The top eigenvalue and the sine
diagonal agree with Phase 10 T6's.

## Open questions

1. **D3** (the arms): the report recommends C0p, C0d, C1 and a new arm C4, Nyström on the whole
   batch matrix, after a short Mac check of its columns against B on the runs' own
   residuals; C2 and C3 dropped. **Signed off 2026-12-16 (the author), as recommended**: C4
   only if CK0.4 passes.
2. **D4** (the refresh): the report recommends T ∈ {10, 50}, T = 10 the default.
   **Signed off 2026-12-16 (the author), as recommended**; revisited in CK1.2.
