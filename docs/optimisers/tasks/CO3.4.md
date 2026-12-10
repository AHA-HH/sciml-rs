# CO3.4 The SOAP tidy

Started 2026-12-10 on `optimisers/co3-4`. Roadmap: "CO3.4 The SOAP tidy. From the O3 gate's
code-quality review (Q3, the author, 2026-12-09; report
`docs/code-quality/thermo-nuclear-review-2026-12-09-optimisers-O3-gate.md`, git-ignored). In
order: (1) F1: a `soap_epoch` case in `tests/fno_bit_identity.rs` (refresh frequency 2),
first, so the rest is checked against it; (2) F2: `SoapConfig::log_first_refresh`,
`SOAP_LOG_FIRST_REFRESH` and `co0_1_runs.sh`'s setting removed (O4 logs no spectra, Q3 (b);
old `train_cfg.json` files still load); (3) F4: the stale text in the optimisers' files …;
(4) F5: `spikes/linalg/src/bin/fingerprint.rs` deleted …; (5) F6: the SOAP Jacobi's sweep
limit named, its behaviour at the limit stated. … *Done when:* the five items; constraint 1
shown with the new case and the four existing dumps. *Needs:* –." Proposal: §5 (SOAP), §2
(constraint 1).

## Goal
Carry out the O3 gate review's five SOAP clean-ups with every existing output, SOAP's
included, unchanged bit for bit.

## Acceptance (roadmap *Done when*, verbatim)
"the five items; constraint 1 shown with the new case and the four existing dumps."

## Read first
- The review's §1.1, §1.2, §2.2 and §4 (first bullet).
- `src/neural_operators/optim/soap/{mod.rs,tests.rs}`; `tests/fno_bit_identity.rs`.

## Changes
1. `tests/fno_bit_identity.rs`: `soap_epoch`, the tiny model of the Gauss–Newton case, six
   samples in batches of 2, `SoapConfig::new().with_precondition_frequency(2)`: the first
   call builds the bases (Jacobi), the next two step, the second of them refreshes (QR).
2. F2: `SoapConfig::log_first_refresh`, `log_spectra`, `host::spectrum_summary` and its test
   removed; the `SOAP_LOG_FIRST_REFRESH` read in `examples/train/common.rs` and its doc lines
   (`common.rs`, `poisson.rs`), the assert in `training/config.rs`'s
   `soap_arm_round_trips`, and `co0_1_runs.sh`'s setting. A test that a CO3.3 `SoapConfig`
   with `log_first_refresh` still loads (Burn's `Config` ignores unknown fields at every
   level, so a whole `train_cfg.json` does too).
3. F4: `Cargo.toml`'s `linalg` comment, `spikes/linalg/REPORT.md`'s D9 note,
   `examples/train/poisson.rs`'s "until CO3.3's pilot".
4. F5: `spikes/linalg/src/bin/fingerprint.rs` deleted; the package description and the
   CLAUDE.md line trimmed.
5. F6: `host::symmetric_eigen`'s literal 100 named (`EIGEN_SWEEPS`), beside the doc sentence
   on the silent stop (the basis stays orthogonal; the next refresh improves it), contrasted
   with GaLore's panicking `JACOBI_SWEEPS`.

Items 2 and 3 reach `training/config.rs` (one test line) and `examples/train/` (CM0.8's
files), beyond the lane's `optim/soap/`: the author's answer (a), 2026-12-10, through the
orchestrator: all five here, no change to the trainer's logic; a conflict with CM0.8 (#272)
is resolved by merging `origin/main` (Open questions, 1).

Also stale and fixed with item 3: `poisson.rs`'s "D6's starting point" (D6 signed off
2026-12-02), and `Cargo.toml`'s comment now names GaLore as the `linalg` user.

No convention changes; no public API change but the removed field (a pilot diagnostic).

## Tests that prove it
- Constraint 1: `cargo test --release --test fno_bit_identity -- --ignored` after item 1
  (this branch's code is `main`'s there) gives the baseline dumps; after every later item
  the dumps `cmp` equal to it, `soap_epoch` and the existing cases alike.
- An old `SoapConfig` with `log_first_refresh` loads (item 2).
- SOAP's unit tests unedited but for the removed summary test.

## Checks
`/verify`; the dumps above.

## VM runs
None.

## Constraints and risks
Constraint 1 (every existing output, SOAP's included): the removed branch changes no
arithmetic (it only printed); shown by the dumps. Nothing in the 2D outputs is touched.
Overlap with CM0.8 (#272) in `examples/train/common.rs` and `poisson.rs`.

## Pending runs
None.

## Open questions
1. (to the orchestrator, 2026-12-10) Items 2 and 3 touch `training/config.rs` and
   `examples/train/` beside CM0.8: do them here, or leave them until CM0.8 merges?
   Answered 2026-12-10 (the author, through the orchestrator): (a), all five here.
