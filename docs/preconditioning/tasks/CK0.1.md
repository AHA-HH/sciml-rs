# CK0.1 Literature check

Started 2026-12-14 on `preconditioning/ck0-1`. Roadmap: "**CK0.1 Literature check.** No
code. Proposal §2.3, and any preconditioned dual Gauss–Newton method or NTK analysis for
neural operators; the side track's §2.2 (its proposal checks its references here); every
reference of both proposals' §13, from memory until now, verified or corrected. […] Added
2026-12-14 (the author): the sampling methods of (ii), the hierarchical-matrix sampling
methods of the side track's CF0.2 question (ii)." Proposal: §10 (K0); §2.3, §8 risk 5, §13;
side track `docs/design/fitted-residual-preconditioner.md` §2.2, §5.2, §13, and its roadmap's
CF0.2 question (ii).

## Goal
Verify every external reference of both proposals, find the closest prior work to each
objective, and survey hierarchical-matrix construction from samples, so that K0's gate and
the side track's D10 rest on read sources.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)
- Roadmap: "a reading note per reference (`docs/preconditioning/tasks/CK0.1.md`), the
  closest prior work stated, and the proposals' corrections listed for K0's gate."
- Proposal §8 risk 5: "Prior art in dual natural-gradient methods for PINNs; CK0.1 checks,
  and the claims are scoped to neural operators and hierarchical preconditioners."
- The author's brief (2026-12-14): cite only what was read; mark anything that could not be
  opened.

## Read first
- Both proposals' §2 and §13; the side track's §5.2; both roadmaps.
- `docs/poisson2d/phase10/conditioning.md` (what T6 found, for the NTK questions).

## Changes
Docs only: this file (the reading notes, below the plan), the roadmap tick and status line,
`progress.md`. The proposals are not edited: their corrections are listed here for K0's gate
and put to the author in the PR.

## Method
- Each reference is checked against a primary record read over plain HTTP: the arXiv
  abstract page or API, the publisher's or DOI landing page (Crossref API), the author's
  page, or a web.archive.org copy. No browser on the author's Chrome.
- Each note gives: the verified citation (authors, title, venue, volume, pages, year,
  arXiv id, DOI), what was read (abstract only, or full text), what it says that the
  proposals rely on, and the correction if any.
- Searches (arXiv API, Crossref, Semantic Scholar API, web search) for: (a) preconditioned
  output-space (dual, kernel, Woodbury) Gauss–Newton or natural gradient, above all with a
  hierarchical or structured preconditioner; (b) NTK analyses of neural operators (FNO,
  DeepONet); (c) hierarchical-matrix construction from matrix–vector products or from
  input/output samples (peeling, randomized HSS/HODLR/H², sketching, operator learning with
  rank structure), and whether fixed data pairs can replace designed probes; (d) learned or
  fitted preconditioners for residual losses.
- Every finding is labelled by what was read: **full text**, **abstract**, or **could not
  open** (with the reason).

## Tests that prove it
None (no code). The check is the independent plan review of each note against its source.

## Checks
`/verify` on a docs-only branch (CI's `changes` job skips the Rust jobs); no Rust run.

## VM runs
None.

## Constraints and risks
Constraint 1: nothing touched outside `docs/preconditioning/`. Risk: paywalled full texts;
then the note says abstract only.

## Pending runs
None.

## Open questions
Filled as they arise.
