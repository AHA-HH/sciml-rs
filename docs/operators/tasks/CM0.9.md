# CM0.9 (optional) Parity test tooling

Started 2026-12-10 on `operators/cm0-9`. Roadmap: CM0.9 (the M0 gate's F7 and F8, CM0.2's
F1). Proposal: §10 (M0); `gates/M0.md` §5 (F7, F8) and §7.

## Goal
The parity tests' shared helpers without `#[allow(dead_code)]`, and one fixture writer for
every Python generator, writing and `--check` separated.

## Acceptance (roadmap *Done when*, verbatim)
"the parity tests pass unedited in substance and `--check` regenerates every fixture bit for
bit."

## Read first
`tests/parity_common/` and the other `tests/*_common/` modules; `tools/parity/generate.py`
(`write`, `same_as_committed`, `json_text`, `versions`), `generate_losses.py` (`emit`,
`finish`, `provenance`) and the five generators that import them; `generate_factorized.py`
and `generate_precision.py` (their own `np.savez`, no `--check`).

## Changes
- **F7, tests only (departs from the roadmap's wording; the author's answer to Q1, 2026-12-10).** Not a test-support crate:
  every test binary declares its shared helper modules `pub mod` instead of
  `#[allow(dead_code)] mod`, and the item-level `#[allow(dead_code, reason = …)]` in
  `parity_common/` go. A test binary's root module is exported like a library's, so rustc
  (1.99) treats a `pub` item of a `pub mod` there as used (checked: a private `mod` warns,
  a `pub mod` does not; clippy `-D warnings` clean on flex, `datagen` and Metal with every
  allow removed). The crate would add a workspace member, a dev-dependency cycle on
  `sciml-rs` and a `flex` feature forwarded from the root `Cargo.toml`, outside this task's
  files. Question 1.
- **F8, `tools/parity/fixtures.py`.** The format's constants (`OUT`, `MAX_BYTES`,
  `MAX_PARAMS`, `DTYPES`, `PREFIX`), the sidecar text (`json_text`), provenance (`versions`,
  `platform_name`, the losses' short `provenance`), `finish`, and the writer: a generator's
  `fixtures(...)` yields `(name, data, meta)`; `fixtures.main(fixtures)` parses `--check`
  and either writes every fixture (D8's size bound; an optional per-fixture `after_write`,
  generate.py's reload round trip) or compares every one with the committed files. Every
  generator imports from `fixtures.py` only (`structured`, a GaLore draw, stays in
  `generate_galore.py`). `generate_factorized.py` and `generate_precision.py` gain `--check`.
  Sidecar text unchanged byte for byte (each keeps its own `versions` shape).
- Conventions: none. No `src/`, no `Cargo.toml`, no dependency.

## Tests that prove it
- Every parity test binary passes, its test bodies unchanged (`cargo test`, `--features
  datagen`); clippy `-D warnings` on `--all-targets` (flex, `datagen`, Metal) with no
  `dead_code` allow left in `tests/`.
- `uv run python <generator> --check` for every CPU generator exits 0 (arrays, dtypes, key
  set and sidecar text equal the committed ones), and a write run leaves `git status` clean
  in `tests/fixtures/parity/`.

## Checks
`/verify`; `cd tools/parity && uv sync --locked`, then each generator with `--check` and
once without.

## VM runs
None. `generate_precision.py --check` needs cuda (its fixtures are cuda's half outputs):
not run here (Mac only, no ssh). Question 2.

## Constraints and risks
Constraint 1 (every FNO output bit for bit): no crate code changes. Python stays outside
CI. Risk: the `pub mod` rule is rustc's behaviour, not a documented guarantee; a later
toolchain that warned would fail clippy loudly, not silently.

## Pending runs
`generate_precision.py --check` on cuda, for a later VM session (the orchestrator runs it on
the author's go): `uv run --no-sync --project tools/parity/train python
tools/parity/generate_precision.py --check` from the repository; it decides that the shared
writer regenerates the two half-precision fixtures bit for bit.

## Open questions
1. F7 by `pub mod` in `tests/` instead of the roadmap's test-support crate? Answered
   2026-12-10 (the author, through the orchestrator): yes, the `pub mod` route; no crate, no
   `Cargo.toml` or `Cargo.lock` change. Why: the crate would need a workspace member, a
   dev-dependency cycle on `sciml-rs` and a forwarded `flex` feature, outside the task's
   files, for the same result.
2. `generate_precision.py --check` left unrun until a VM session? Answered 2026-12-10: yes,
   `--check` through the shared writer, unrun, pending on the PR.
