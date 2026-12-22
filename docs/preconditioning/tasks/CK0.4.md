# CK0.4 Nyström columns against the batch

Started 2026-12-16 on `preconditioning/ck0-4`. Roadmap: "CK0.4 Nyström columns against the
batch" (added 2026-12-16 with D3). Proposal (`docs/design/ntk-preconditioning.md`, draft 0.2):
§10; §1.1 (HC2), §4, §5, §8 (risks 1 and 4). Input: `docs/preconditioning/results/CK0.3.md`,
finding 5, "How far the two rules carry", "Proposals for the author".

## Goal

Decide, by a rule fixed here before any measurement, whether C4 (a Nyström preconditioner of
the whole batch matrix from ℓ columns) still serves with ℓ ≤ 200 as the batch B grows.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

Roadmap: "the tables in `docs/preconditioning/results/CK0.4.md`, with a verdict on whether
ℓ ≤ 200 still serves as B grows: if so C4 joins D3's arms and K1 can start, if not K1 does not
start." The tables: "at s = 32 on CK0.3's three runs: κ and CG counts of C4, Nyström of the
whole B-sample matrix, against its columns ℓ at B = 4 and 8, and 16 if memory allows, beside no
preconditioner and C1; the right-hand sides are the runs' own residuals. The scans of P's shift
and of the right-hand side, one-off scripts in CK0.3, in code."

HC2 (proposal §1.1), with C4 in C2's place: the preconditioner "cuts CG iterations per step by
more than its construction costs within T steps, and beats the sine-diagonal preconditioner".

The measured verdict goes to the author as the PR's open question; K0's gate stays open.

## What "serves" means (fixed before measuring)

Known when this was written: CK0.3's tables, so C4 at B = 4 with the shift 100λ and a right-hand
side with equal parts in every eigenvector. Not known: any count on a residual, any B > 4.

**Cost of a step, in batch products.** t = N + A/T: N the CG iterations to a relative residual
of 1e-2 on the run's own residual; T = 10 (D4's default); A the construction: (1 + 1/B)ℓ/2
for C4, 10 for C1 (the fewest probes of proposal §5.1, which favours C1), 0 for none. The
*rival* is the cheaper of none and C1. P's shift is the system's own, c = Bλ: a rule K1 can
apply, not the best of a scan. C4's numbers are the worst of 3 column draws.

A **case** is a (run, λ), λ ∈ {1e-2, 1e-5, 1e-8}. It **needs no preconditioner**, and is left out
of the verdict, if plain CG takes at most 20 iterations at the largest B: C4's construction
alone is 10 per step at ℓ = 200.

C4 **serves a case** if one ℓ ≤ 200, the same at every B, meets all three:

1. **κ:** κ(C1)/κ(C4) ≥ 10 at every B (K0's bar, with C4 for C2).
2. **CG:** t(C4) ≤ ½ t(rival) at every B. The factor 2 is the room left for staleness, which
   final weights cannot show.
3. **Growth:** with N of each arm extrapolated to B = 100 by the power law fitted to the
   measured B (least squares in logs), N(C4) ≤ 150, D5's CG cap, and 2. still holds.

**Verdict:** C4 *serves* if it serves every case that needs a preconditioner, and there is
one; *serves in part* if it serves all such cases of at least one λ, named; otherwise it *does not
serve*. The first means K1 starts by the roadmap's rule, the last that it does not; "in part"
is put to the author as such. A count at the cap of 1,000 enters as 1,000; at the
cap C4 fails.

### Added after the rule was fixed (2026-12-16)

The rule above is unchanged since the plan's first commit (2768263). The first code review,
with the Adam run's counts measured at B = 4 and 8 and, for λ = 1e-2 and 1e-5, at B = 16 (the
GN runs' not), found that plain CG's counts are largely rounding: by its own NumPy CG, at
λ = 1e-5 and B = 4 the Adam run takes 390 iterations without a preconditioner and 115 with
every residual reorthogonalised, while C4's 57 become 55. Plain CG is what a training
step runs and what the rule counts, but a reorthogonalising CG would be a cheaper rival than the
rule sees. So every count on the residual is also measured **without rounding**, and the rule
applied to those counts is printed beside the verdict, as a diagnostic that does not decide it.

The same review found C1's P⁻¹ applied in a form that loses digits where c is small; it was corrected
and C1 measured again on the Adam run (the GN runs had none yet). C1 can be the rival, so this
changes counts the rule uses; the results give the old and new ones.

## Read first

`examples/predict/ntk_study/` (all of it); `training/gn.rs` (`GridResidual`); CK0.3's plan.

## Changes

`src/` is unchanged and `hmatrix/` not used. In `examples/predict/ntk_study/`:

- `kernels.rs`: the sample count a parameter, the Jacobians held 4 at a time (one is 0.33 GB
  at s = 32, 16 are 5.3 GB), so a Jacobian is rebuilt once per group: 40 builds per run
  for 16 samples. `batch-kernels` also writes the run's residual per sample, `residual.npy`.
- `linalg.rs`: `nystrom` split into its factor (with a seed) and the product, same values.
- `measure.rs`: `Store` takes its settings line.
- `system.rs` (new): the B-sample system K + cI, K and the Cholesky factor in the two
  triangles of one buffer (2.1 GB at B = 16); a preconditioner P = V diag(w) Vᵀ + c'I with V thin
  (C4), per sample (C1) or empty (none); preconditioned CG; κ by Lanczos on P^(−1/2)(K +
  cI)P^(−1/2) and on its inverse.
- `rule.rs` (new): the rule above, a pure function of the counts. `columns.rs` (new): the
  measurements and tables.
- `main.rs`: `batch-kernels <out_dir> <run_dir> ...` (s = 32, 16 samples) and
  `nystrom <out.md> <kernel_dir> ...`. Both resume. CK0.3's two commands stay as they are.

Definitions beyond CK0.3's:

- **The batch** is the first B of 16 samples of Phase 7's subset 0, nested, CK0.3's 4 first. The
  system is [Kᵢⱼ] + cI, i, j < B, with c = Bλ: B times the one a step on those B samples solves.
  (CK0.3 took 100λ at 4 samples; the check below repeats that.) In both, B = 100 is D5's system.
- **The residual** is `GridResidual`'s at the run's final weights.
- **CG's stop** is ‖b − (K + cI)y‖₂ ≤ 1e-2 ‖b‖₂, the same norm for every arm: for b = r it is what is
  left of the linearised residual, up to c y. Cap 1,000.
- **C1**: d̂ the exact mean sine diagonal over the batch's samples.
- **ℓ** ∈ {50, 100, 200, 400, 800}, columns uniform over the batch's points; 3 draws for ℓ ≤ 200, one
  above, to show what ℓ would be needed.
- **Right-hand sides**: the residual; white noise; K times it.
- **The scan of P's shift**: c' = c·10^(j/2) up to λ₁, for C1 and for C4 at ℓ = 200, on the residual;
  the best count in hindsight, not used by the verdict.

## Tests that prove it

Unit tests in the example: K·x and the solve from the shared buffer against dense products and
K⁻¹K; κ and the CG count of `system.rs` against `linalg.rs`'s dense eigenvalue path, on a small
kernel, for none, C1 and C4 (the counts by a dense projection on the Krylov space); the rule on made-up counts (serves, in part, does not, needs
none). Measured:

- the rebuilt blocks of samples 0–3 equal CK0.3's **bit for bit** on one run. A relative
  difference of 1e-7 would move eigenvalues by more than c at λ ≤ 1e-5, so CK0.3's blocks
  may only be reused if this holds;
- κ of none, C1 and C4 (ℓ = 200, CK0.3's columns) at B = 4 and c = 100λ equals CK0.3's printed
  values on the three runs, by the new code path.

## Checks

`/verify` with the `datagen` line; `git diff origin/main -- src` empty.

## Runs (the Mac) and the time they take

`nice -n 10`, `RAYON_NUM_THREADS=4`, into `runs/2d_poisson_ntk_nystrom/` of the main checkout; CK0.3's
s = 32 blocks are cloned there, the runs and `runs/2d_poisson_ntk_study/` only read. Estimated
2026-12-16 from the first run's blocks and its B = 4 solves, with other lanes running (the first
guess, from CK0.3's log, was 1.2 h and 3 h):

- `batch-kernels`: 28 min per run, **1.4 h** in all.
- `nystrom`: 5 min per run at B = 4, 20 at B = 8, and about 2 h at B = 16, most of it at λ = 1e-8
  and in the scans: **8–9 h** in all (revised from 5 h once the first B = 16 counts were in).

B = 16 needs 2.1 GB for the matrix and about 0.5 GB beside it (2.9 GB in all by the program's
later estimate): it runs if that much is free when it
starts, one run at a time, after B = 4 and 8 of all runs.

## VM runs

None.

## Constraints and risks

Constraint 1: no file of `src/` changes. Sixteen samples, not 100: the growth is extrapolated over
a factor of 6. Final weights only, trained with μ = 1e-4; s = 32 only.

## Pending runs

None. `batch-kernels` and `nystrom` ran 2026-12-16 to 2026-12-18 (paused 2026-12-16 to
2026-12-18 at the author's request, then resumed; the run lost nothing); output in
`runs/2d_poisson_ntk_nystrom/`.

## Record

- The rebuilt blocks of samples 0–3 equal CK0.3's bit for bit (Adam run, 10 of 10 files, by `cmp`); κ at
  B = 4, c = 100λ equals CK0.3's on all 27 values to at most 2.3e-5 relative.
- The verdict by the rule: **serves in part**, at λ = 1e-2. The diagnostic without rounding:
  does not serve. Results: `docs/preconditioning/results/CK0.4.md`.

## Open questions

1. The verdict (K1 with C4, or stop at K0). **Answered 2026-12-18 (the author; reversed 2026-12-21, D8): option (c), stop
   at K0.** Options and the measurements that
   bear on them in the results' "For the author: the verdict on K1".
