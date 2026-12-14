# CM2.0b Fixtures at main

Started 2026-12-14 on `operators/cm2-0b`. Roadmap: "CM2.0b Fixtures at main". Proposal: §10;
§1.4, §2; D1 (amended 2026-12-11 and 2026-12-14), D3, D8. Spec: `tasks/CM2.0a.md` (questions
1–6 and decisions A2 and B, answered by the author 2026-12-14).

## Goal

Move `tools/parity` to `neuraloperator` main at `a6648ee`, regenerate every CPU fixture there,
and report per fixture file how it compares with 2.0.0's, running every parity test against
the new files.

## Acceptance (roadmap *Done when*, verbatim)

"`docs/operators/results/cm2-0b.md`, the fixtures committed as CM2.0a question 4 says, the
parity tests passing unedited or each failure traced."

With the roadmap entry's terms: a git dependency on `a6648ee` (main adds only `setuptools<80`);
every CPU generator rerun at main; each fixture file classed as bit for bit, within D3,
changed (each traced to a change in CM2.0a's review), not producible (the linear-lifting
pair), or frozen at 2.0.0 (`generate_galore.py`'s, decision B); the metadata names the commit;
`structured` moved to `fixtures.py` so `generate_adamw.py` reruns at main. Expected to change:
`spectral_conv2d_odd_extent`, `fno3d_scaling`; anything else that changes is a finding.

## Read first

`tools/parity/{fixtures.py,generate*.py,pyproject.toml,README.md}`; `tasks/CM2.0a.md`;
`tests/parity_*.rs`.

## Changes

- `tools/parity/pyproject.toml`: `neuraloperator @ git+https://github.com/neuraloperator/neuraloperator@a6648ee…`
  (full hash), `setuptools<80`; `uv.lock` relocked (`uv lock`). Every other pin unchanged.
- `fixtures.py`: `versions()["neuraloperator"]` names the installed commit as well as
  `__version__` (read from the distribution's `direct_url.json`, so it names what is installed,
  not a constant); `FROZEN`, the 2.0.0-only list (`fno_lift_project2d_linear_{f32,f64}`,
  `fno1d_group_skips_f32` (f32 only), `galore_{f32,f64}`, `galore_complex_{f32,f64}`), which
  `main()` never writes nor compares and names at the end; `structured` (and `NOISE`) moved
  here from `generate_galore.py`.
- `generate.py`: skips the frozen configurations (main cannot build them: fact 2 of CM2.0a).
- `generate_galore.py`: imports `structured` from `fixtures`; its docstring says it runs only
  at 2.0.0 (it imports the module main deleted). `generate_adamw.py`: imports `structured`
  from `fixtures`.
- `README.md`: the pin, the frozen list.
- `tests/fixtures/parity/*`: regenerated in place by `generate.py`, `generate_factorized.py`,
  `generate_incremental.py`, `generate_losses.py`, `generate_patching.py`, `generate_adamw.py`.
  Frozen files untouched. `generate_precision.py`'s (cuda) untouched: VM, pending the author's go.
- `docs/operators/results/cm2-0b.md`: the per-file table (class, max relative error against
  the 2.0.0 file per array, the CM2.0a change behind any change) and the parity test results.
- `docs/operators/feature-matrix.md`: the main appendix's Hermitian and `AdamW` rows (the
  results).
- No Rust code, no conventions, no test edited.

## Tests that prove it

- Each regenerated generator's own round trip (`generate.py`'s reload, bit for bit) and its
  `--check` immediately after writing (main reproduces its own files).
- A comparison script (scratch, its output in the report) of each new `.npz` against 2.0.0's
  at `origin/main`: same keys and dtypes; per array max |a − e| / max |e|; class bit for bit,
  within D3 (≤ 1e-5 f32, ≤ 1e-12 f64), or changed.
- `cargo test --test 'parity_*'` (every parity binary), unedited; each failure traced.
- `generate_galore.py`'s fixtures checked unchanged (git: not in the diff).

## Checks

`/verify` (Python and fixtures only: `tests/` changes, so CI's jobs run); `cargo test` (the
parity binaries in it).

## VM runs

`generate_precision.py` on cuda (`tools/parity/vm_cm1_7h.sh` style): pending the author's go;
not run here.

## Constraints and risks

Constraint 1: no Rust code changes, so every FNO output is unchanged trivially. The risk is a
fixture that changes silently; the comparison script classes every file.

## Pending runs

- `generate_precision.py` (cuda, the VM; the four `*_{half,mixed}_f32` files), on the author's
  go: four tiny models, minutes (most of it `uv sync`), in a worktree of its own
  (`~/sciml-rs-wt/cm2-0b`, `tools/parity` synced with `uv sync --locked`), then
  `generate_precision.py --check` and the comparison against 2.0.0's files as here. Decides
  whether the cuda fixtures change through #702's inverse.

## Open questions

1. **Merging with CI red.** Answered by the author 2026-12-14: (c). The three files of the two
   tests (`spectral_conv2d_odd_extent_{f32,f64}`, `fno3d_scaling_f32`) stay at 2.0.0 here, on
   `fixtures.FROZEN` as "kept at 2.0.0, regenerated at main in CM2.0c", so CI is green; the
   report still records them as changed at main, with their traces;
   `spectral_conv2d_backward_f64` stays regenerated (its tests pass unedited: f32 within D3, f64
   `#[ignore]`d as before). CM2.0c regenerates the three and edits the two tests. As asked: Against main's fixtures two parity tests fail, as traced
   (`odd_extent_is_not_representable`, `fno3d_scaling_matches_2_0_0`; `results/cm2-0b.md`), so
   CI's `run-tests` and `run-tests-datagen` fail on this PR, and `main` requires them green. The
   tests are not edited here (the fixes are CM2.0c's). (a, recommended) CM2.0c branches from
   this branch and this PR stays a draft until CM2.0c is green; the author then merges this PR
   and CM2.0c's together (or CM2.0c's alone, which contains this one); (b) the author merges
   this one past the red jobs with `--admin`, main red until CM2.0c lands; (c) the two changed
   files of those tests stay at 2.0.0 in this PR and are regenerated in CM2.0c (a departure
   from "regenerated in place").
