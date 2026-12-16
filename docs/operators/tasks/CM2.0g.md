# CM2.0g The re-pin's close

Started 2026-12-16 on `operators/cm2-0g`. Roadmap: "CM2.0g The re-pin's close". Proposal: §10;
§1.4, §2; D1 (amended 2026-12-11 and 2026-12-14). Spec: `tasks/CM2.0a.md`, `results/cm2-0b.md`.

## Goal

The feature matrix, the parity README and root `CLAUDE.md` describe `neuraloperator` main at
`a6648ee`, the reference since D1's amendment, and say where the evidence is still 2.0.0's.

## Acceptance (roadmap *Done when*, verbatim)

"the matrix names main throughout and no row cites a 2.0.0 behaviour main lacks without saying
so."

With the entry's terms: the matrix's title, every row's status, the options appendix regenerated
with `ast` from `a6648ee`, the main appendix folded in; `tools/parity/README.md`; root
`CLAUDE.md`'s 2.0.0 lines; the proposal's 2.0.0 references as a correction for sign-off; the
metal question put to the author.

The author, 2026-12-16: CM2.0g does not wait for CM2.0b2 (the cuda fixtures at main). Where the
four cuda precision fixtures are still 2.0.0's the matrix says so and points to CM2.0b2.

## Read first

`docs/operators/feature-matrix.md`, `tools/parity/README.md`, `fixtures.FROZEN`
(`tools/parity/fixtures.py`), the sidecars' `versions.neuraloperator`, main's source at `a6648ee`.

## Changes

- `feature-matrix.md`: main's title and header; a section naming the evidence still from 2.0.0;
  each row read against main; "Appendix: neuraloperator main" folded into the rows (its new
  items into their tables); the options appendix from `a6648ee`.
- `tools/parity/README.md`: main's, with 2.0.0 where a fixture or a run is 2.0.0's.
- Root `CLAUDE.md`: the 2.0.0 lines.
- `roadmap.md`: the decision of 2026-12-16, the tick, the status line. `progress.md`: the entry.
- After the author's answers of 2026-12-16 (below): `tests/parity_adamw_galore.rs`'s Metal bound;
  the proposal, draft 0.3, with `docs/README.md`'s row.
- Not changed: `src/`, `examples/`, fixtures, every other test and tolerance.
- Conventions: none.

## Tests that prove it

For the docs, mechanical checks, run from a clone of `neuraloperator`:

1. The `ast` script run on tag 2.0.0 reproduces the committed 2.0.0 appendix; on `a6648ee` it
   writes the new one.
2. Every public item at `a6648ee` is named in a row, and every row's source file exists there.
3. Every item whose code differs between the two versions (docstrings stripped) is either
   described in its row or changes no output and no option.
4. Every line of the matrix that still says 2.0.0 is read: it contrasts 2.0.0 with main, or names
   evidence from 2.0.0.
5. The 2.0.0 evidence list equals the sidecars whose version is plain 2.0.0. The `factorized*` and
   `tfno*` sidecars record no version: `results/cm2-0b.md` (rerun at main, bit for bit) and CM2.0c
   (`factorized_tucker2d_odd_extent`, written at main) are their evidence.

For the one test edited after the author's answers: `matrix_galore_f32_matches_2_0_0_f64` passes on
Flex at its old bound, and on metal with the autotune cache kept and with it deleted.

## Checks

`/verify` for Markdown: every relative link in the changed files resolves. For the metal
question, the test unedited on metal: `cargo test --features metal --test parity_adamw_galore`.
After the answers, `/verify` for the edited test: fmt, clippy (lib, `--examples`,
`--all-targets`), `cargo test`, `cargo doc --no-deps`, and the same metal command.

## VM runs

None (the author, 2026-12-16).

## Constraints and risks

Constraint 1: no file in `src/` or `examples/` changes; in `tests/` one GPU bound. Risk: a claim measured against
2.0.0 restated as main's where main was not checked; check 5 and the plan review guard it.

## Pending runs

None.

## Open questions

None: both answered by the author 2026-12-16, "yes go with (a) for both", and applied. Kept as
asked.

1. **`matrix_galore_f32_matches_2_0_0_f64` on Metal** (`tests/parity_adamw_galore.rs`; CI runs
   Flex only, where it passes at 8.3e-6). Measured 2026-12-16 on the Mac (M2 Pro), the code of
   `main` at 6e56133, the test unedited: the error on Metal is one of two values, **1.316e-5**
   (passes) or **1.604e-5** (fails), against the bound 1.395e-5. Which one is decided by
   CubeCL's autotuner, which times the candidate kernels on first use and keeps its choice in
   the checkout's `target/environment/`: with that cache kept, 1.316e-5 in 16 of 16 runs (the
   test alone, all five, one thread or the default); with it deleted before each run of the
   binary, 1.604e-5 in 8 of 9 and 1.316e-5 in 1. So CM2.0e's failure and CM1.7b's 1.3e-5 are
   both right, and neither is a change in the code. The case is ill-conditioned by construction
   (the test's comment): step 1's projected gradient is diagonal up to round-off, which Adam
   amplifies near ε. Its bound is the reference's own f32 error, one draw of the same round-off,
   so a correct kernel can land on either side. The strict check of the case is f64 (≤ 2.5e-14,
   Flex), and the two other cases hold D3 on Metal in every run.
   (a, recommended) on a GPU backend bound the case by twice the reference's own f32 error
   (2.79e-5), Flex's bound unchanged: the case stays checked on Metal and no longer depends on
   the autotuner; (b) run this case on Flex whatever the backend: Metal then has only the two
   higher-order cases; (c) leave it, a known failure on Metal recorded here and in the matrix.
   (a) and (b) edit one test, which this task does not do without the answer.

2. **The proposal's 2.0.0 references** (`docs/design/neural-operator-library.md`, 27 lines; D1
   was amended 2026-12-11, the proposal was not). The correction, as draft 0.3:

   | Where | Correction |
   | --- | --- |
   | Header | "Draft 0.3, <date>: the reference is main (D1 amended 2026-12-11)"; the sentence on the discussion of 2026-11-11 stays, as history |
   | Recommendation; §1.1 | `neuraloperator` main at `a6648ee` (2026-10-17), no release since 2.0.0 (`b307030`, 2025-10-22), the earlier pin |
   | §1.2 | "The models at main": the nine of 2.0.0, and ConditionalFNO, RNO, OTNO (CM2.9, CM2.10, CM3.7); training features gain TensorGRaD (CM3.8); M4 is operators "not in `neuraloperator`" |
   | §2 | "`neuraloperator`'s `complex_data`" |
   | §3 | Title "The reference (main at `a6648ee`)". Table: models + `ConditionalFNO` (in `fno`), `rno`, `otno`; spectral layers + `enforce_hermitian_symmetry`, the conditional layer; other layers + `rno_block`; training `tensorgrad` for `tensor_galore_projector`; data + the OT datasets |
   | §4.1–4.3 | Diagram labels: "`neuraloperator` main, pinned environment", "M4 beyond `neuraloperator`", "in `neuraloperator`" |
   | §5, §6.2–6.4 | "written by main on the CPU", "`get_model`", "main's parameter names", "fixtures from main"; §5 adds that CM1.8's training parity is a result against 2.0.0 |
   | §7 | The 2.0.0 file counts stay (the estimate was made on them); main adds two model files and one layer file |
   | §8 R2, §9, §11 | "`neuraloperator`" for "2.0.0" |
   | §8 R3 | "Main moves; the pin is the commit `a6648ee`, and a later commit or release is a new decision" |
   | §12 D1 | "`neuraloperator` main at `a6648ee` (the author, 2026-12-11); 2.0.0 the earlier pin (2026-11-11)" |
   | §13 | "`neuraloperator` main at `a6648ee`; 2.0.0 (tag `2.0.0`)" |
   | Appendix A | A draft 0.3 entry; the entries of drafts 0.1 and 0.2 unchanged |

   With it, `docs/README.md`'s row for this objective ("2.0.0 and beyond", "draft 0.1", "M0
   runnable"), the roadmap's heading "M4: Beyond 2.0.0" and root `CLAUDE.md`'s draft number.
   (a, recommended) apply it on this branch before the merge; (b) only R3, D1 and an Appendix A entry that says to read "2.0.0" as main elsewhere;
   (c) leave the proposal, the roadmap's D1 being the record.
