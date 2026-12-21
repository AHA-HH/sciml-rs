---
name: neuralop-sync
description: Checks the library objective's record of neuraloperator against upstream - lists neuraloperator's commits on main since the reference pin, picks out those touching the modules the crate mirrors, flags rows of docs/operators/differences.md and the feature matrix they may change and upstream features the matrix lacks, checks that every row's test or fixture still exists, and writes a short git-ignored report that proposes tasks or a pin move. Run by hand only, before a milestone gate, before a milestone's comparisons with neuraloperator, or when moving the reference pin. Changes no code or docs.
---

# neuralop sync

Run by hand only; `/next-task` and `/milestone-gate` do not call it. It reads and reports: it
changes no code, docs, fixtures or pin, and opens no branch or PR. What it proposes is the
author's to decide.

## When

- Before a milestone gate of the `operators` objective (`/milestone-gate`).
- Before a milestone's comparisons with `neuraloperator` (training or benchmark runs against
  it).
- When the author considers moving the reference pin (decision D1, `docs/operators/roadmap.md`).

## 1. The pin and upstream's commits

- The pin: `neuraloperator` main at `a6648ee`
  (`a6648eeeb60fe0837f2d7d021517a945a159a0c8`), as D1 and the header of
  `docs/operators/feature-matrix.md` give it. If the two disagree, stop and report that.
- Upstream's commits since the pin, by the GitHub API (`gh api`) or plain HTTP:
  `gh api --paginate 'repos/neuraloperator/neuraloperator/compare/a6648eeeb60fe0837f2d7d021517a945a159a0c8...main?per_page=100' --jq '.commits[] | [.sha[0:7], .commit.committer.date, (.commit.message | split("\n")[0])] | @tsv'`
  (paginated: one page stops at 250 commits), then each commit's files with
  `gh api 'repos/neuraloperator/neuraloperator/commits/<sha>' --jq '.files[].filename'`. The
  compare's own `files` is the whole range's diff, capped at 300 files: a summary only. A
  blobless clone into the scratchpad
  (`git clone --filter=blob:none https://github.com/neuraloperator/neuraloperator`) is the
  fallback. Never drive the author's personal Chrome; a page that needs a browser goes through
  Orca's embedded browser (`orca tab create --url ...`) or a web.archive.org copy.

## 2. The commits that matter

The modules the crate mirrors are the `Source` column of `feature-matrix.md` (paths under
`neuralop/`). For each commit since the pin, keep those that change one of them, or add a
public item (a top-level class or function without a leading underscore, in a non-test module
of `neuralop/`, the matrix's rule). Ignore tests, examples, docs and CI unless they show a
behaviour change.

## 3. Rows they may change

For each kept commit:

- the rows of `docs/operators/differences.md` whose neuraloperator column describes the changed
  code (a difference upstream removed, made or moved; the "No longer differences from main"
  section for a removed one);
- the rows of `feature-matrix.md` for the changed items, and the appendix's signatures when a
  default or an option changed;
- new public items, or new options of mirrored items, absent from the matrix.

Name the commit (short hash, title, date) and the file in each flag. Read the diff before
flagging; say "may change" where the effect on an output was not worked out.

## 4. Every "checked" still exists

For every row of `differences.md`, every test named in its *Checked* column exists as a
`fn` in `tests/` or the `src/neural_operators/` path given, and every fixture or results file it
names exists. Expand braces and globs (`fno{1,2,3}d_padding`, `fno_block_widths_*`); a
bare name such as `parity_uno` is the test file `tests/<name>.rs`. The same for the test files and fixtures the matrix's rows cite. List each that
is missing.

## 5. The report

Write it git-ignored in this checkout's `docs/code-quality/` (the first entry of
`git worktree list --porcelain`, also from a worktree), as the thermo-nuclear reports:
`docs/code-quality/neuralop-sync-<YYYY-MM-DD>.md`. Short, technical only:

1. The pin, upstream's head (hash and date) and the number of commits between.
2. The kept commits, one line each, with the rows they may change.
3. Upstream features missing from the matrix.
4. Missing tests or fixtures.
5. Proposals: roadmap tasks (with the rows each would settle), or a pin move with what it
   would re-run (fixtures regenerated, parity tests rechecked, rows re-read), or nothing.

Then give the author the report's path and its proposals in a few lines.
