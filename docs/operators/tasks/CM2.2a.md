# CM2.2a The FNO config's checks in one `validate`

Started 2026-12-16 on `operators/cm2-2`. Roadmap: "CM2.2a `FNOConfig::validate`", the first part
of CM2.2 (UNO), split 2026-12-16. Proposal: §10; §1.4, §2. Source: CM2.0d's code-quality
review, F3.

## Goal

Every option check of `FNOConfig::init` in one private `validate`, run before any weight is
drawn, with every FNO output unchanged.

## Acceptance (roadmap *Done when*, verbatim, and the proposal's matching text)

- "`FNOConfig::init` starts with one private `validate` holding every option check it made itself,
  the messages unchanged; the existing panic tests pass unedited; FNO outputs unchanged bit for
  bit."
- Proposal §1.4, constraint 1: every existing FNO output bit for bit identical.

## Read first

- `models/fno/config.rs` (`init`); the panic tests in
  `models/fno/tests/{reference,embedding,resolution,spectral,blocks}.rs`.
- `neuraloperator` main (`a6648ee`) `models/uno.py`, `layers/{fno_block,padding}.py`, for the
  split and the questions.

## Changes

- `models/fno/config.rs`: `fn validate(&self, d: usize)`, the ten checks of `init` moved with
  their messages and their order, the factorised separable weight's `panic!` (in `init`'s match)
  among them. Two values that both the checks and the construction need become private methods:
  the domain padding, dropped when its fractions do not sum above 0, and the projection's width.
- The checks the layers make on their own arguments stay in the layers (`SpectralConv::with_modes`,
  `new_factorized`, `NormKind::init_grouped`, `Skip::local`, Burn's dropout).
- `docs/operators/roadmap.md`: CM2.2 split into CM2.2a–e.

Public API: none changed. Conventions: none.

## Tests that prove it

- The panic tests, unedited: each check's message.
- Constraint 1: `tests/fno_bit_identity.rs` (release), the branch against `main` at 0e1eea3, every
  dump byte for byte.
- No new test: nothing new is checked.

## Checks

`/verify`: fmt, Clippy (lib, `--examples`, `--all-targets`), `cargo test`, `cargo doc --no-deps`,
`fno_bit_identity`. `datagen` and `metal` are not needed: no tensor operation and no
`datagen` code changes. `CARGO_BUILD_JOBS=4`.

## VM runs

None.

## Constraints and risks

- Constraint 1: the checks draw nothing from the RNG, and the modules are built in the same order.
- A config that breaks two rules at once may now report the other one first: a check that ran
  after some weights were drawn now runs before them.
- A factorised separable config with `n_layers = 0` built before, as that check ran once per
  layer; it now panics, as `init` documents.

## Pending runs

None.

## Open questions

None for this part. The questions on CM2.2b–e are below; nothing in this part depends on them.

1. **The split** into CM2.2a–e (roadmap).
2. **The block's code (CM2.2b).** (a) One forward for both models, on a borrowed view of a
   block's parts (`conv`, skips, MLP, norms): the FNO keeps its flat lists, so its parameter paths
   and saved weights stay, and the UNO owns a list of blocks. (b) The UNO gets its own block
   module and forward: no FNO code touched, but two copies of 2.0.0's block. (c) The FNO holds a
   list of blocks: the cleanest model, but every saved FNO's parameter paths change.
   Recommended: (a).
3. **The UNO's config (CM2.2c).** (a) A flat `UNOConfig` with the FNO's field names, each layer
   deriving a one-layer `FNOConfig` for its block, so `validate` and the builders are shared.
   (b) A nested block-options struct shared by both: the FNO's saved configs are flat, so the FNO
   would need a conversion. Recommended: (a).
4. **A model built by name (CM2.2d).** (a) Stay generic: a caller matches on
   `any_model_config` once and calls the same generic function with `FNO<R>` or `UNO<R>`; no
   `Module` enum and no remap. It also gives `any_model_config` a second caller, so it stays.
   (b) A `Model<R>` enum with a path remap at load. (c) A hand-written `Module` enum.
   Recommended: (a).
5. **`SpectralLayers` (CM2.2d).** Main's `IncrementalFNOTrainer` asserts that its model is an
   `FNO` or a `TFNO`, and reads `model.fno_blocks.convs[0]`, which the UNO does not have (its
   `fno_blocks` is a list of blocks), so it cannot train a UNO. (a) The UNO returns `None`; the trait moves to `models/operator.rs`, beside the hook that
   returns it. (b) The UNO implements it too, beyond main. (c) `None`, and the trait stays in
   `models/fno/`. Recommended: (a).
6. **The channel MLP's skip by default (CM2.2c).** Main's default, `"soft-gating"`, cannot be built
   once a layer changes the width, and a layer that takes a horizontal skip nearly always does:
   `UNO(1, 1, 8, …)` with four layers raises `ValueError`, even at a constant width (run at
   `a6648ee`, 2026-12-16). Main's own tests pass `"linear"`. (a) `Linear` by default, the
   difference documented. (b) Main's default, so `init` panics until the caller sets it.
   Recommended: (a).
7. **`iterative_resample` and `resample` on some axes only** (the matrix gives them to CM2.2).
   Nothing at main calls the first, and the UNO resamples every spatial axis. (a) Record both as
   not planned. (b) Port them in CM2.2b. Recommended: (a).
