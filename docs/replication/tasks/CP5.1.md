# CP5.1 The reading: stochastic against deterministic second-order methods (H12)

Started 2026-12-27 on `replication/cp5-1`, at the author's go of the same day. Roadmap: P5,
CP5.1. Proposal: §5 (H5, H7), §5.1 (H8–H12), §7.1, D17, D19, D21.

## Goal
Say from the literature whether sampling noise is a plausible reason why AdamW has no stall on
Navier–Stokes where our full-batch Gauss–Newton has one, and whether P5 needs a stochastic arm
beyond GN-200.

## Acceptance (roadmap *Done when*, verbatim)
"`docs/replication/references.md`, ending with a recommendation: whether GN-200 (CP5.4) answers
H12, or which further stochastic arm belongs in P5, with its cost."

And from the task's line: the style of `docs/optimisers/references.md` (a key table, the version
read, anything unchecked marked **not verified**); the named candidates "each read before it is
cited"; and "what they predict for a deterministic full-batch method at a stall". The author's go
adds: what the reading says about the damping (H10) that CP5.6 should measure.

## Read first
`results/CP4.4.md`; `results/CP5.4.md` and `results/CP5.5.md` on the draft PR #337 (not on `main`);
`docs/optimisers/references.md`; `results/CP2.3.md` (H5 on Burgers); the damping rule as coded
(`src/neural_operators/optim/gauss_newton/`).

## Changes
- `docs/replication/references.md` (new): the notes and the recommendation.
- `docs/replication/roadmap.md`, `docs/replication/progress.md`: the tick, the status, the entry.
- No code, no convention, no dependency. `docs/experiments.md` only if the author takes up a
  recommended arm: a reading is no experiment.

## Method
- Every cited source is fetched (arXiv PDF or the author's copy, plain HTTP) and the passages
  relied on are read in the text itself; the notes give the version and the section, theorem or
  figure. Sources known only through another paper are marked as such, or left out.
- Downloads stay in the session's scratch folder, outside the repository.
- What a source shows, what our runs show, and what is inferred from the two are kept apart.

## Tests that prove it
None (docs only). In their place, an independent agent checks each cited claim and number
against the downloaded text, and each number of ours against the results files.

## Checks
`/verify` for a docs-only change; the citation check above; the `reviewer` agent against this plan.

## VM runs
None.

## Constraints and risks
- Constraint 1: no output touched.
- The evidence for GN-200 is one seed, on an unmerged PR; the recommendation says so.
- Most theory is for convex problems or for small steps; the notes say where it does not apply here.

## Pending runs
None.

## Open questions
The recommendation, for the author's sign-off (D19).
