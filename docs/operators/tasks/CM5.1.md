# CM5.1 The comparison's inventory and protocol

Started 2026-12-22 on `operators/cm5-1`. Roadmap: "Each stack's pinned version and what it runs
where (proposal R8: torch 2.9.0's MPS FFTs and their backward; Reactant.jl on the Mac; MLX's
precision on Metal, and whether MLX's CUDA backend runs on the VM's aarch64 Linux, from its
documentation); the feature matrix's new "Other stacks" section (each stack's FNO mapped to the
crate's, option by option); `tools/bench/README.md` with D11's rules and the one JSON record
schema." Proposal (`docs/design/neural-operator-library.md`): §10.1; §8 (R6–R8); §12 (D9–D14).

## Goal

Fix, from each project's sources at a named version, what CM5.2–CM5.6 can run on each machine
and the protocol and record format they share.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "the plan `tasks/CM5.1.md`, the matrix section and the README, checked by an agent
  independent of the writer."
- "*Sign-off:* the stacks' column per machine."
- Proposal R8: "CM5.1 checks each; a stack that cannot run on a device is reported as such, on
  the CPU where it can."
- Proposal §10.1, rule 1: "MLX's default f32 (CM5.1 confirms it has no reduced-precision mode
  on Metal)".

## Read first

Proposal §10.1; `docs/CONVENTIONS.md` §2–§6; `src/neural_operators/models/fno/config.rs`;
`tools/parity/train/`; `env/vm-a100/README.md`. External, each at its tag: PyTorch, MLX,
Reactant.jl, NeuralOperators.jl, and `neuraloperator` at `a6648ee`.

## Changes

Docs only; no Rust, Python or Julia code, no convention, no dependency.
- `docs/operators/results/cm5-1.md`: the inventory (version, machine, evidence, what is still to
  be run), every claim with its URL at a tag or commit.
- `docs/operators/feature-matrix.md`: the section "Other stacks".
- `tools/bench/README.md`: D11's nine rules and the JSON record schema.
- The roadmap (tick, status, any correction as a question), `progress.md`, `docs/README.md` or
  `CLAUDE.md` only where they list what this adds.

## Tests that prove it

No code. Every version, quoted default and support claim is checked against its cited source by
an agent independent of the writer.

## Checks

`/verify` (docs only: CI's `changes` job skips the three jobs); the schema's example record
parses as JSON.

## VM runs

None. Nothing is installed (the orchestrator, 2026-12-22: ask first); a claim documentation
cannot settle is recorded as such, with the task that will run it.

## Constraints and risks

Constraint 1 holds trivially: no file in `src/`, `examples/` or `tests/`. Risk: support inferred
from sources is not a run; the inventory separates the two.

## Pending runs

None.

## Open questions

In `docs/operators/results/cm5-1.md`, "Questions for sign-off": MLX on the A100; the stacks'
column per machine; the corrections to the proposal's §10.1 and to
CM5.3's wording.
