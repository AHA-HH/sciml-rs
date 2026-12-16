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
- Not changed: the proposal (its correction is question 2), code, tests, tolerances, fixtures.
- Conventions: none.

## Tests that prove it

Docs, so mechanical checks, run from a clone of `neuraloperator`:

1. The `ast` script run on tag 2.0.0 reproduces the committed 2.0.0 appendix; on `a6648ee` it
   writes the new one.
2. Every public item at `a6648ee` is named in a row, and every row's source file exists there.
3. Every item whose code differs between the two versions (docstrings stripped) is either
   described in its row or changes no output and no option.
4. Every line of the matrix that still says 2.0.0 is read: it contrasts 2.0.0 with main, or names
   evidence from 2.0.0.
5. The 2.0.0 evidence list equals the sidecars whose version is plain 2.0.0.

## Checks

`/verify` for Markdown: every relative link in the changed files resolves. For the metal
question, the existing test on metal (nothing changed): `cargo test --features metal --test
parity_adamw_galore`.

## VM runs

None (the author, 2026-12-16).

## Constraints and risks

Constraint 1: no file in `src/`, `tests/` or `examples/` changes. Risk: a claim measured against
2.0.0 restated as main's where main was not checked; check 5 and the plan review guard it.

## Pending runs

None.

## Open questions

Filled below when they arise.
