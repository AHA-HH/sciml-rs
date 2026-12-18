# CM2.3b1 The shared code (CM2.3b LocalNO, split)

Started 2026-12-18 on `operators/cm2-3b1`. Roadmap: CM2.3b's first step, "the domain padding's pad
and crop as functions of `layers/` that the FNO, the UNO and the LocalNO share, and the coordinate
channels (`PositionalEmbedding`, `append_coordinates`) and the layout permutes moved out of
`models/fno/` to `layers/`, FNO outputs unchanged bit for bit". Source: `tasks/CM2.2c.md`, question
2, signed off 2026-12-18 (the author: (a)); its code review's F1 and F5. The author's go
2026-12-18 to take the step as its own PR, before the LocalNO (CM2.3b2).

## Goal

Move the code the FNO and the UNO share, and the LocalNO will share, out of `models/fno/` to
`layers/`, with no change to any output.

## Acceptance

- The FNO and the UNO use the shared functions; no test's assertion edited.
- Constraint 1 (proposal §1.4): every existing FNO output bit for bit identical
  (`fno_bit_identity`, the eight dumps, against `origin/main`).

## Changes

- New `layers/layout.rs`: `to_channels_first`, `to_channels_last` (CONVENTIONS §1), moved from
  `models/fno/mod.rs` unchanged.
- New `layers/domain_padding.rs`: `domain_pads` (`round(f · s)` zeros per end of each spatial
  axis), `total_scaling` (each axis's product of the layers' factors) and `crop_ranges` (the
  ranges left of a `[B, C, spatial..]` output after cropping `round(pad · factor)` from each end,
  panicking if an axis would be cropped away), the code both models had written out. Unit tests
  for each.
- `layers/embedding.rs` gains `PositionalEmbedding` and `coord_channels` (from
  `models/fno/config.rs`), `append_coordinates` and CONVENTIONS §2's grid `grid_cl` (from
  `models/fno/mod.rs`; an associated function of `FNO` before, a free function now), bodies
  unchanged. `models::fno::PositionalEmbedding` stays as a re-export, so public paths and the
  saved configs are unchanged.
- `models/fno/mod.rs`: `pads` and `crop` (was `crop_ranges`) call `domain_pads`, `total_scaling` and the
  shared `crop_ranges` (the FNO passes the extents its layers give the domain-padded input, so
  CONVENTIONS §3's `p` changes none). `models/uno/`: its forward's inline pad, factor product and
  crop call them too. A missing fraction is no longer read as 0: the FNO stores no domain padding
  as an empty vector and skips `domain_pads`; both configs check the length.
- Tests: `models/fno/tests/{mod,activation,grid}.rs` import paths only (`grid_cl`, `Device`,
  `DType`).

The one behaviour change: the FNO's crop now panics with the UNO's "domain_padding crops all of
axis {i}" where it would have failed by an underflow or an empty slice. No existing test expects
either message. And the UNO's crop no longer checks the batch and channel axes, which made an
empty batch (B = 0) with domain padding panic; it now crops nothing there, as the FNO did.

## Tests that prove it

- The existing FNO and UNO tests and parity tests, unedited in their assertions.
- `domain_padding`'s unit tests: rounding half to even with the batch and channel axes untouched;
  the factor product; the crop by the scaled pad; the panic when a crop takes a whole axis.
- `fno_bit_identity` (release, `--ignored`) on this branch and on `origin/main`, each in its own
  target directory, the dumps in each checkout, compared with `cmp`.

## Checks

`/verify`: fmt, clippy (lib, examples, all targets), `cargo test`, `cargo doc --no-deps`,
`fno_bit_identity`. No metal run: code moves only, no tensor op changes. No datagen build: no
datagen code touched.

## VM runs

None.

## Constraints and risks

Constraint 1 binds: the change is in `layers/` and `models/`. Every moved body is unchanged and
the dumps are compared bit for bit. Parallel lanes: CM2.2f touches `layers/resample.rs` and
possibly `models/fno/block.rs`, neither changed here (files sent to the orchestrator 2026-12-18).

## Pending runs

None.

## Open questions

None.
