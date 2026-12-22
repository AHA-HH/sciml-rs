# Differences from neuraloperator

Every known difference between this crate's library (`src/neural_operators/`) and PyTorch
`neuraloperator`, in one place.

**Reference.** `neuraloperator` main at `a6648ee` (D1, amended by the author 2026-12-11,
[roadmap](roadmap.md)). Where main and 2.0.0 (`b307030`) behave differently, or the evidence is
still a run of 2.0.0, the row says so. Read against this repository's `main` at `4257f12`,
2026-12-21.

**What counts.** A difference is an output, default, option, accepted input or file format that
is not neuraloperator's, a feature it has and the crate does not, or a parity bound looser than
D3. It is not a Rust spelling of the same thing (an enum for a string, a method per argument
form), unless the spelling can mislead. Per-feature status stays in the
[feature matrix](feature-matrix.md); this file says what differs and why.

**Columns.** *Kind* is one of:

- **deliberate**: chosen, and kept;
- **limit**: the crate does not do it, or not in every case, and no open task changes that;
- **pending**: an open roadmap task, or a decision not yet in code, changes it;
- **not planned**: decided against.

*Why* gives the decision or task and its date: a decision is the author's; a task's date is its
merge. "No reason recorded" means just that. *Checked* names the test, in `tests/` unless a path
is given (`src/…` is short for `src/neural_operators/…`), or says "unchecked" when no test
compares the two libraries there. D3 is the parity tolerance: max |a − e| / max |e| ≤ 1e-5 in
f32, ≤ 1e-12 in f64. "Constraint 1" is the objective's: every existing FNO output stays bit for
bit identical.

**Keeping it current.** A task that adds, removes or changes a difference edits its row here in
the same pull request. A difference that is gone moves to
[No longer differences](#no-longer-differences-from-main). Row numbers are not reused. When the
reference moves, re-read every row and change the commit above.

## Models

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| MO1 | Models take and return channels first, `[B, C, s…]` | `FNO` takes and returns channels last, `[B, s…, C]`; its layers are channels first | deliberate | [CONVENTIONS §1][conv] | `parity_fno`: the fixtures are permuted at load |
| MO2 | The number of spatial dimensions is a run-time value | It is in the type, `FNO<R>` with R = D + 2; a `modes` of another length panics at `init` | deliberate | [Proposal §6.2][design]; [CM0.4], 2026-11-25 | not a numerical matter |
| MO3 | `FNO`'s defaults: GELU, channel-MLP lifting and projection (ratio 2), a channel MLP per block (expansion 0.5, soft-gating skip), a bias-free linear skip, a bias in the convolution, `init_std="auto"` | `FNOConfig::new` is Li et al.'s: ReLU, linear lifting, projection through 128 channels, a 1×1 skip with bias, no channel MLP, no convolution bias, uniform initial weights. `with_neuralop_defaults` gives neuraloperator's | deliberate | Constraint 1; [CM1.5a], 2026-11-27. The preset follows main, 2026-12-14 ([CM2.0a]) | `parity_fno`: `fno2d_matches_2_0_0` (the preset), `fno2d_crate_matches_crate_fno` (the crate's own) |
| MO4 | The grid is j / s on [0, 1), channels in axis order | The default grid is j / (s − 1) on [0, 1], channels in reverse axis order. neuraloperator's is `PositionalEmbedding::GridNd`, set by the preset | deliberate | [CONVENTIONS §2][conv]; constraint 1; [CM1.4], 2026-11-26 | `parity_embeddings`: `grid_embedding2d_matches_2_0_0` |
| MO5 | `n_modes` counts both signs on every axis; the last is halved inside | `modes` counts per corner, and the bins of the half spectrum on the last axis: a count K becomes K − ⌊K/2⌋, and ⌊K/2⌋ + 1 on the last axis | deliberate | D5, 2026-11-25; [CONVENTIONS §5][conv]; [CM1.2], 2026-11-25 | `parity_spectral_conv` |
| MO6 | A block with neither channel MLP nor norm applies its activation twice in a row | Once in the crate's original block; twice as soon as an FNO skip, channel MLP or norm is set | deliberate | Constraint 1; [CM1.3b], 2026-11-26 | `parity_fno_blocks`: `fno_blocks_plain1d_matches_2_0_0` (the repeated form) |
| MO7 | `fno_skip=None` means no skip | `fno_skip: None` means the crate's original 1×1 skip with bias. No skip is `Some(SkipKind::Disabled)` | deliberate | Saved configs load unchanged; 2026-11-27 ([CM1.5c]) | `parity_fno`: `fno1d_pre_no_skip_matches_2_0_0` |
| MO8 | `lifting_channel_ratio=0` gives one linear layer in 2.0.0. Main always builds two, so 0 makes a layer of no channels and the forward fails | A ratio of 0 gives one linear layer, as 2.0.0 | deliberate | 2026-12-14 ([CM2.0a]: the crate's own FNO is unchanged; question 3 keeps the fixtures) | Against 2.0.0 only: `fno_lift_project2d_linear_f32`, `fno1d_group_skips_f32`; `fno_lift_project2d_linear_f64` `#[ignore]`d at 5.1e-9 |
| MO9 | `rank` without a factorisation, and `norm_groups` without group norm, are ignored | Both panic at `init` | deliberate | [CM2.1b], 2026-12-10; [CM2.0d], 2026-12-16 | The panics: `src/models/fno/tests/{spectral,blocks}.rs` |
| MO10 | Domain padding with resolution scaling in several layers is accepted, then fails with a `KeyError` when unpadding | `init` panics unless the FNO has one layer or every factor is 1 | deliberate | 2026-11-27 ([CM1.5b]) | `parity_fno`: `fno2d_padding_scaling` (one layer); the panic in `src/models/fno/tests/resolution.rs` |
| MO11 | `output_shape` with domain padding fails with a `KeyError`, unless the shape is that of a padded input | Panics at the start, with domain padding and with the crate's own padding (MO12) | deliberate | [CM1.5b], 2026-11-27; [CM1.5d], 2026-11-27 | The panics: `output_shape_with_domain_padding_panics`, `output_shape_with_padding_panics` (`src/models/fno/tests/resolution.rs`) |
| MO12 | Symmetric `DomainPadding` only | Also a one-sided zero padding, `padding`, the crate's original | deliberate | Constraint 1; [CONVENTIONS §3][conv] | `parity_fno`: `fno{1,2,3}d_padding` (the symmetric form). The one-sided form has no counterpart |
| MO13 | `FNO`'s and `UNO`'s `domain_padding` also takes one number for every axis; `resolution_scaling_factor` one number, or one per layer | Full lists only: a fraction per axis, a factor per layer and axis | limit | [CM1.5b], 2026-11-27; [CM2.2c], 2026-12-18 | The panics: `domain_padding_of_the_wrong_rank_panics`, `scaling_of_the_wrong_shape_panics` (`src/models/fno/tests/resolution.rs`); `another_rank_panics`, `lists_of_different_lengths_panic` (`src/models/uno/tests.rs`) |
| MO14 | `FNO` has no AdaIN argument: `norm="ada_in"` works only through `FNOBlocks` | `NormKind::AdaIn` works in the whole `FNO`, by `forward_with_embedding`. No method takes both an embedding and an output shape | deliberate; the missing combination a limit, no reason recorded | [CM1.3b], 2026-11-26 | `parity_fno_blocks`: `fno_blocks_ada_in_*` (the blocks); the whole model has no counterpart |
| MO15 | `set_ada_in_embeddings` takes one embedding, or one per norm, and keeps it as state | One embedding for every norm, an argument of the forward | limit | [CM1.3a], 2026-11-25; [CM1.3b], 2026-11-26 | As MO14, with one embedding |
| MO16 | `non_linearity` is any callable | One of the ten functions of `Activation`; leaky ReLU's slope is fixed | limit | [CM1.3b], 2026-11-26; [CM1.9b2], 2026-12-10 | `parity_fno_blocks`: `activations_match_torch` (the ten) |
| MO17 | `conv_module` swaps the convolution class; the block and integral-operator arguments (`FNO`'s, and `UNO`'s `integral_operator`, `operator_block`) the block's parts | `SpectralConv` and one block, fixed | limit; the spherical convolution pending ([CM3.2][roadmap]) | M1 gate, 2026-12-09 ([gate][M1]); [CM2.2c], 2026-12-18 | unchecked |
| MO18 | `FNOBlocks` is a module of its own, of one layer or several, whose layers may change width | `FNOBlock`, one layer that changes width and resolution (`FNOConfig::init_block`, `forward_to`), main's `FNOBlocks(n_layers=1)` as `UNO` uses it. Several layers only inside the `FNO`, at one width (`FNO::fourier_layers`) | deliberate | 2026-12-16 ([CM2.2a], question 2 (a)); [CM2.2b], 2026-12-16 | `parity_fno_blocks`: `fno_block_widths_{post1d,pre2d,group3d}_matches_main` (≤ 5.6e-7 at CM2.2b; CM2.2f's resize moved the 2D outputs by rounding, within D3) |
| MO19 | `TFNO` is a class and a registry name | `FNOConfig::with_tfno_defaults`: an `FNO`, saved under kind `"fno"` | deliberate | 2026-12-08 ([CM2.1], question 2) | `parity_tfno`: `tfno2d_f32_matches_2_0_0` |
| MO20 | `get_model` builds a model by name | No build by name: the caller names the type. `kind` in `model_cfg.json` (`"fno"`, `"uno"`) says which config a run holds, and each example dispatches on it to a generic function | deliberate | D4, 2026-11-24; [CM0.8], 2026-12-10; kept 2026-12-16 ([CM2.2a], question 4); [CM2.2d], 2026-12-18 | not a numerical matter |
| MO21 | `get_model` multiplies the input channels by the patching levels + 1 | The caller sets `data_channels` | limit | No reason recorded | unchecked |
| MO22 | `BaseModel` writes a `state_dict` with pickled metadata and warns at load when the version differs | A JSON config and Burn's weight file, no version check. PyTorch weights do not load: the converters are test code (`parity_common`) | deliberate; loading PyTorch weights a limit | [CM0.4], 2026-11-25; D5, 2026-11-25 (a centred layout only for checkpoint interchange or a measured gain, opt-in, in a task of its own) | not compared |
| MO23 | Setting `model.n_modes` changes every layer, and a count above the stored one is accepted: the convolution then silently loses modes (in 2D its output is zero but for the bias) | `FNO::with_layer_modes` changes one layer; a count above the stored one panics | deliberate | [CM1.7c], 2026-12-04; [CM0.8], 2026-12-10 | The panic: `with_modes_rejects_more_than_stored` (`src/layers/spectral_convolution/tests.rs`) |
| MO24 | `UNO`'s default `channel_mlp_skip="soft-gating"` raises a `ValueError` in any layer whose width changes, which every layer that takes a horizontal skip does, so the default model cannot be built (run at `a6648ee`) | A linear channel-MLP skip by default, so the default model can be built | deliberate | 2026-12-16 ([CM2.2a], question 6); [CM2.2c], 2026-12-18 | `parity_uno`, with main given `channel_mlp_skip="linear"`; main's default has no counterpart |
| MO25 | A pre-activation block builds its first norm on the output width and runs it on the input, so group and batch norm fail when the widths differ; only the instance norm runs | The first norm is built on the input width | deliberate | [CM2.2b], 2026-12-16 | `src/models/fno/tests/blocks.rs`: `a_pre_activation_block_norms_its_input_s_width`; `parity_fno_blocks`: `fno_block_widths_pre2d_matches_main` (instance norm) |
| MO26 | `complex_data=True`: complex inputs, lifting, projection, skips and activations, and a full FFT | Real data only | pending, optional ([CM2.8][roadmap]) | 2026-12-09 (M1 gate, question 1, [gate][M1]) | unchecked |
| MO27 | `UQNO` | Missing | pending | [CM2.6][roadmap]. `LocalNO` came in [CM2.3b2], 2026-12-21 | unchecked |
| MO28 | `SFNO`, `GINO`, `FNOGNO`, `CODANO` | Missing | pending | [CM3.2, CM3.4, CM3.5][roadmap] | unchecked |
| MO29 | `ConditionalFNO`, `RNO`, `OTNO`, new at main | Missing | pending | [CM2.9, CM2.10, CM3.7][roadmap]; found in [CM2.0a], 2026-12-14 | unchecked |
| MO30 | `FNOBlocks` takes `norm="ada_in"`, its embeddings set beforehand; `UNO` and `LocalNO` build it and give it no embedding | `init_block`, and so `UNOConfig::init`, panic on AdaIN: `forward_to` takes no embedding; so does `LocalNOConfig::init`. AdaIN only in the whole `FNO` (MO14) | deliberate | [CM2.2b], 2026-12-16; [CM2.2c], 2026-12-18; [CM2.3b2], 2026-12-21 | `src/models/fno/tests/blocks.rs`: `an_ada_in_block_panics`; `src/models/local_no/tests.rs`: `adain_panics` |
| MO31 | `FNOBlocks` and `UNO` at their default `enforce_hermitian_symmetry=True` | `FNOBlock` and `UNO` keep the plain inverse (LA2), so they differ when a layer resizes its output and the kept modes fill the last axis | deliberate, as LA2 | [CM2.2b], 2026-12-16; [CM2.2c], 2026-12-18 | unchecked for the block and the `UNO`: their fixtures, at main's default, stay clear of it; LA2's `fno3d_scaling_at_mains_default_is_a_known_difference` |
| MO32 | `UNO`'s and `LocalNO`'s default grid is j / s on [0, 1), as the `FNO`'s | The default is CONVENTIONS §2's grid, as in `FNOConfig` (MO4); main's is `GridNd(GridEmbeddingNd::unit(D))` | deliberate | [CM2.2c], 2026-12-18; [CM2.3b2], 2026-12-21 | `src/models/uno/tests.rs`: `the_default_grid_is_conventions_2` (the `LocalNO` adds its coordinates by the same `append_coordinates`); `parity_uno` and `parity_local_no` set main's grid |
| MO33 | `UNO` builds a horizontal skip from a layer that is not an earlier one and fails at the forward; a disabled horizontal skip with a source fails in the constructor (`AttributeError`) | `UNOConfig::init` panics on both | deliberate | [CM2.2c], 2026-12-18 | `src/models/uno/tests.rs`: `a_skip_from_a_later_layer_panics`, `a_disabled_horizontal_skip_with_a_source_panics` |
| MO34 | `LocalNO` with domain padding and a scaling factor in any block fails: `DomainPadding` is given the per-block factors unconverted and `round`s a list | It runs, the padding cropped from the scaled extents as the `UNO`'s | deliberate | [CM2.3b2], 2026-12-21 | `src/models/local_no/tests.rs`: `domain_padding_under_scaling_keeps_the_scaled_extents`; main has no counterpart |
| MO35 | `LocalNO.forward` takes an `output_shape` | No output shape: the extents the blocks' scaling factors give | limit | [CM2.3b2], 2026-12-21: not needed by the stack | unchecked |
| MO36 | `LocalNO` is a registry name, built by `get_model` and trained by the `Trainer` | No kind `"localno"`: the trainer and the examples do not take a `LocalNO` | pending | [CM2.3c][roadmap] | unchecked |

## Layers

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| LA1 | One complex spectral weight, centred (zero frequency in the middle) | 2^(D−1) corner weights, each a real and an imaginary parameter. The cause of LA4, LA5, LA13, TR8 and TR9 | deliberate | D5, 2026-11-25; [CONVENTIONS §5][conv] | `parity_spectral_conv`, weights converted at load; without conversion it fails (`centred_layout_needs_conversion`) |
| LA2 | Main's default `enforce_hermitian_symmetry=True` zeroes the imaginary part of the last axis's first stored bin, and of its last bin when the output length is even. After a resize that last bin can be an ordinary one | No such option: the inverse is 2.0.0's, main's `False` | deliberate | 2026-12-14 ([CM2.0a], question 6); [CM2.0c], 2026-12-15. Not reported upstream | `parity_fno`: `fno3d_scaling_matches_2_0_0` (option off, 6.1e-7); `fno3d_scaling_at_mains_default_is_a_known_difference` (5.6e-3). With unchanged extents and `norm="forward"` the two are equal |
| LA3 | `fft_norm` is an option, `"forward"` by default | Fixed: the forward FFT is unnormalised, the product the same. With a changed output size the amplitude is always `"forward"`'s | deliberate; `"backward"` with a resize a limit | [CONVENTIONS §4][conv]; [CM1.2], 2026-11-25; [CM1.5b], 2026-11-27 | `parity_spectral_conv`: `spectral_conv2d_backward_f32_matches_2_0_0`; the resize unchecked |
| LA4 | An odd mode count below a larger `max_n_modes`, on an axis other than the last, keeps one negative frequency fewer than the corners do | Not representable: the output differs by 8.5e-4. An incremental schedule that reaches such a count is rejected (TR16) | limit | 2026-12-11 ([CM1.9b3]) | `parity_tfno`: `tfno2d_odd_under_max_modes_is_not_representable` asserts the gap |
| LA5 | An odd mode count n stores n rows on an axis other than the last | The corners store n + 1. The extra row is zero in a converted weight, so outputs agree, but it is trainable, and the incremental gradient criterion counts it | limit | [CM1.2], 2026-11-25 | Outputs: `spectral_conv2d_odd_f32_matches_2_0_0`, `fno2d_odd_stabilizer`. Training unchecked |
| LA6 | More modes than the grid holds: cut to the grid | Panics | limit | [CM1.2], 2026-11-25; [CONVENTIONS §5][conv] | The panics: `forward_rejects_modes_larger_than_axis`, `forward_rejects_modes_beyond_rfft_bins` (`src/layers/spectral_convolution/tests.rs`) |
| LA7 | An odd mode count equal to an odd grid length works | Panics: the two corners would overlap | limit | [CM1.2], 2026-11-25 | The panic: `forward_rejects_overlapping_modes` (`src/layers/spectral_convolution/tests.rs`) |
| LA8 | The layer holds a bias | The `FNO` holds it (`conv_bias`); `SpectralConv` alone has none | deliberate | Saved weights keep their names; [CM1.5a], 2026-11-27 | `parity_fno` |
| LA9 | `init_std` may be a number | Four fixed laws, `SpectralInit`, `"auto"` among them. A factorised weight always draws at the `"auto"` scale | limit | [CM1.8c], 2026-12-03; [CM2.1], 2026-12-09 | Moments only: `spectral_init`; `draws_have_tltorchs_scale` (`src/layers/spectral_convolution/factorized.rs`) |
| LA10 | `implementation="factorized"` contracts the input with the factors | The dense weight is rebuilt once per forward: the same output to rounding, another cost | deliberate | 2026-12-08 ([CM2.1], question 1) | `parity_factorized`, against both implementations |
| LA11 | `rank` is a fraction, an integer or a tuple; `fixed_rank_modes`, `decomposition_kwargs` | A fraction only; given ranks only through `SpectralConv::from_factorized`; the other two absent | limit | [CM2.1], 2026-12-09; [CM2.1b], 2026-12-10 | unchecked |
| LA12 | Separable and factorised weights combine | Panics | limit | [CM2.1b], 2026-12-10 | The panic: `a_factorised_separable_fno_panics` (`src/models/fno/tests/spectral.rs`) |
| LA13 | The ranks of a factorised weight are fractions of its own size | With an odd mode count the stored shape is one row larger (LA5), so the ranks can be larger too | limit | D5, 2026-11-25; read in the code, in no task | unchecked: `parity_factorized` loads the factors |
| LA14 | The legacy `SpectralConv`: `incremental_n_modes`, `joint_factorization`, a bias, `SubConv` | One layer serves both. These four absent; its separable, factorised and scaled forms were not compared with the legacy ones | limit | [CM1.1], 2026-11-25 | `parity_legacy_spectral_conv`: the dense layer, 1D to 3D |
| LA15 | `fno_block_precision="half"` runs cuFFT in half precision, on power-of-two sizes | The FFT runs in f32 with f16 rounding around it, at any size and on every backend | deliberate | Burn's GPU FFTs take no f16; 2026-12-07 ([CM1.7e], question 5); [CM1.7g], 2026-12-08 | `parity_precision`, on the cuda fixtures at main, at the bounds of NU3 |
| LA16 | Batch norm's running variance uses the unbiased batch variance | Burn's uses the biased one, so the statistics drift apart in training | limit | [CM1.5c], 2026-11-27: a task if a model with batch norm is trained | Evaluation: `parity_fno`, `fno2d_batch_norm_matches_2_0_0`. Training unchecked |
| LA17 | Batch norm and dropout follow `train()` and `eval()` | They follow the device: on when the tensors are on an autodiff device. Freezing the model does not turn dropout off | deliberate (dropout); limit (batch norm under second-order optimisers and several devices) | [CM1.5c], 2026-11-27; [CM1.9b3], 2026-12-11 | `parity_fno`: `dropout_is_on_in_training`, `fno2d_dropout_matches_2_0_0` |
| LA18 | Dropout accepts p = 1 | p must be in [0, 1) | limit: Burn's check | [CM1.9b3], 2026-12-11 | The panic: `dropout_of_one_panics` (`src/layers/channel_mlp.rs`); the masks at p = 0.5 by their statistics, `parity_block_parts` |
| LA19 | `AdaIN` takes an MLP of the caller's; `InstanceNorm` and `BatchNorm` pass torch's arguments on | The default MLP and torch's default arguments, fixed | limit | [CM1.3a], 2026-11-25; [CM1.5c], 2026-11-27 | `parity_block_parts`, at the defaults |
| LA20 | `LinearChannelMLP` | Missing | pending, with the graph models ([M3][roadmap]) | [CM1.3a], 2026-11-25 | unchecked |
| LA21 | `skip_connection` has a `bias` option, for the linear and soft-gating skips | No such option: nothing in neuraloperator sets it | limit | [CM1.3a], 2026-11-25 | `parity_block_parts`, without bias |
| LA22 | An identity skip between different widths returns its input | Panics | deliberate | [CM1.3a], 2026-11-25 | The panic: `src/layers/skip.rs` |
| LA23 | A scaling factor or output shape resamples the skip even at an unchanged size; in 3D it casts to f32 | An unchanged size returns the input, in its own precision | deliberate | [CM1.5b], 2026-11-27 | `same_extent_is_the_identity` (`src/layers/resample.rs`) |
| LA24 | The embeddings build grids and frequencies in f32, then cast | Built in the input's precision, so more accurate in f64 | deliberate | [CM1.4], 2026-11-26 | `parity_embeddings_f64`, `#[ignore]`d with the gap recorded |
| LA25 | The embeddings accept unbatched input | Batched input only | limit | [CM1.4], 2026-11-26 | unchecked |
| LA26 | `FCLegendre` inverts with `pinv` and takes an `rcond` | A closed form, no `rcond`. In f64 the bound against neuraloperator is 1e-11, over D3 (measured 3.2e-12), for d ≤ 5 | deliberate | 2026-12-02 ([CM2.4a]) | `parity_losses_f64`: `fourier_continuation_f64_match_2_0_0` |
| LA27 | `FCGram` reads its matrices from any path | The files for d = 2 to 8 and 50 points are in the crate; others by `gram_from_matrices`, as arrays | deliberate | [CM2.4a], 2026-12-02 | `parity_losses`, `parity_losses_f64` |
| LA28 | Fourier continuation with fewer than 2 added points: `restrict` silently returns an empty tensor | Panics | deliberate | [CM2.4a], 2026-12-02 | The panic: `src/layers/fourier_continuation.rs` |
| LA29 | `DiscreteContinuousConv2d`, the transposed DISCO convolutions, the Morlet and Zernike bases; `spectral_projection_divergence_free` | Missing. `FiniteDifferenceConvolution` and `EquidistantDiscreteContinuousConv2d` with the piecewise-linear basis are in ([CM2.3a], 2026-12-18), and `LocalNOBlocks` as the `LocalNO`'s blocks ([CM2.3b2], 2026-12-21) | pending | [CM2.3d, CM2.7][roadmap] | `parity_local_conv{,_f64}` for the two convolutions, `parity_local_no` for the blocks; the rest unchecked |
| LA30 | `SHT`, `SphericalConv`; `GNOBlock`, `IntegralTransform`, `NeighborSearch`, `segment_csr`; `AttentionKernelIntegral`, `CODALayer` | Missing. The transforms exist as a spike, `spikes/sht/`, outside the library ([CM3.1], 2026-12-16) | pending | [CM3.2, CM3.3, CM3.5][roadmap] | unchecked (the spike's comparison with torch_harmonics, f32 ≤ 6.4e-7 on Flex, is a measurement in `spikes/sht/REPORT.md`, not a test) |
| LA31 | A 2D resize (bicubic) is a sum of 16 taps per output point | `FNOBlock`, `UNO` and `LocalNO` resize in 2D by two products with torch's weight matrices (`resample_separable`), which Burn differentiates on every backend; the `FNO` keeps Burn's bicubic, its bits. The two paths agree to rounding (≤ 1e-6) | deliberate | 2026-12-18 ([CM2.2c], question 1 (b); [CM2.2f], question 1 (a)) | `separable_2d_matches_burn_s_bicubic` (`src/layers/resample.rs`); `parity_uno`, `parity_fno_blocks` (`fno_block_widths_*`), `parity_local_no` (`localno2d_scaled_matches_main`) |
| LA32 | Pre-activation with a differential layer (`LocalNOBlocks`) raises, `default_grid_res` never being set | `LocalNOConfig::init` panics | deliberate | 2026-12-18 ([CM2.3a], question 4); [CM2.3b2], 2026-12-21 | The panic: `preactivation_with_a_differential_layer_panics` (`src/models/local_no/tests.rs`) |

## Losses

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| LO1 | `LpLoss.rel` divides by ‖y‖ + 1e-8 | Divides by ‖y‖ | deliberate | Constraint 1; [CONVENTIONS §11][conv]; [CM1.6a], 2026-11-25 | `parity_losses` at D3; `parity_losses_f64` at 1e-8 (measured 6e-10 to 1.9e-9) |
| LO2 | `LpLoss.rel` with a target of zeros is finite and very large | Infinite, or NaN when the prediction is zero too | deliberate | Follows from LO1; [CONVENTIONS §11][conv] | The crate's side: `rel_zero_target_is_inf_or_nan_as_documented` (`src/losses/data_losses.rs`) |
| LO3 | `LpLoss` (p > 1), `H1Loss` and `HdivLoss` have a NaN gradient when a whole example equals its target | The gradient is 0 | deliberate | [CONVENTIONS §7 and §11][conv] (`LpLoss`); [CM1.6a], 2026-11-25 | The crate's side: `rel_gradient_at_exact_match_is_zero_not_nan`, `abs_gradient_at_exact_match_is_zero_not_nan` (`src/losses/data_losses.rs`), `exact_match_gives_zero_and_zero_gradient` (`src/losses/sobolev.rs`) |
| LO4 | `LpLoss.abs` weighs each point by measure / s; `measure` and `quadrature` are arguments | By 1 / (s − 1), on the unit domain; neither argument. `SobolevLoss` uses measure / s | deliberate | Constraint 1; [CONVENTIONS §11][conv]; [CM1.6a], 2026-11-25 | The crate's formula: `abs_2d_square_matches_reference_formula` (`src/losses/data_losses.rs`). Unchecked against neuraloperator |
| LO5 | `LpLoss` flattens the last d axes and takes each channel as a further example; the reduction is a sum by default; `take_root=False` gives the power | `rel` takes `[B, n]`, so channels flattened with the points share one norm; `abs` has no channel axis; the reduction must be given; p is an integer; the root is always taken | deliberate; `take_root` a limit | [CONVENTIONS §11][conv]; [CM1.6a], 2026-11-25 | `parity_losses`, `rel` only |
| LO6 | `H1Loss` and `HdivLoss` take a `quadrature` per call, and `take_root=False` in `abs` and `rel` | One `SobolevLoss`, without either; a quadrature q is `measure` = q s | limit | [CM1.6a], 2026-11-25 | `parity_losses`, `parity_losses_f64`, on the shared options |
| LO7 | `MSELoss` takes the axes to average over | The default only. `mse_loss` is `MSELoss` (a sum over the batch); torch's mean is `mean_squared_error` | limit | [CM1.6a], 2026-11-25; [CM2.5], 2026-11-26 | `parity_losses`, at the default |
| LO8 | `PointwiseQuantileLoss` does not check α, and divides by zero at 0 and 1 | α outside (0, 1) panics | deliberate | [CM1.6a], 2026-11-25 | The panic: `quantile_rejects_alpha_one` (`src/losses/pointwise.rs`) |
| LO9 | `FiniteDiff.gradient` has no component axis in 1D; the deprecated `central_diff_*` functions | The axis is always there; no `central_diff_*`, `partial` per axis instead | deliberate | [CM1.6a], 2026-11-25; [CM1.6c], 2026-11-26 | `parity_losses`, the axis dropped for the comparison |
| LO10 | `FieldwiseAggregatorLoss` reshapes the prediction of a field and not its target, so only one-channel fields of `[N, C]` outputs work as meant | Prediction and target are sliced alike; a field is a range of channels | deliberate | [CM1.6b], 2026-11-25 | `parity_losses`, the one-channel use |
| LO11 | `FieldwiseAggregatorLoss(logging=True)` returns the aggregate and the last field's loss only | `field_losses` returns every field's loss | deliberate | [CM1.6b], 2026-11-25 | The single losses unchecked; their mean in `parity_losses`, `meta_losses_*` |
| LO12 | `SoftAdapt` and `Relobralo` take losses and weights by name, with missing weights 1, and keep their state in the `state_dict`; a step above 0 before step 0 divides by zeros | By position, all weights or none. The state is host f64 and has no save or load; such a step panics | deliberate; saving a limit | [CM1.6b], 2026-11-25 | `parity_losses`: `meta_losses_*`; the panics: `softadapt_step_before_step_0_panics`, `relobralo_step_before_step_0_panics` (`src/losses/meta_losses.rs`); saving unchecked |
| LO13 | `Relobralo` draws from torch's global generator | From a seeded ChaCha8 of its own, or draws given to it | deliberate | [CM1.6b], 2026-11-25 | `parity_losses`, with neuraloperator's draws replayed |
| LO14 | `FourierDiff` with `FCGram` and an odd number of points scales the domain by the number asked for, one more than it adds | Scaled by the points added | deliberate, the task's choice | [CM2.4b], 2026-12-02, which lists it as an open question; no answer is recorded | unchecked: no `FourierDiff` fixture has `FCGram` with an odd count |
| LO15 | `FourierDiff` with Fourier continuation in f32 is up to 1.2e-3 from its own f64 | Held to 2e-3, over D3 (measured 9.5e-4) | deliberate | 2026-12-02 ([CM2.4b]) | `parity_losses`: `fourier_diff_options_f32_match_2_0_0`, with a control that fails |
| LO16 | `non_uniform_fd` gives the minimum-norm solution for too few or collinear neighbours | Panics, unless regularised | limit | [CM1.6c], 2026-11-26 | The panics: `too_few_neighbours_panic`, `collinear_points_panic` (`src/losses/non_uniform_fd.rs`) |
| LO17 | `non_uniform_fd` is differentiable in the points and the values | In the values only: the weights are computed on the host in f64 | limit | [CM1.6c], 2026-11-26 | The crate's side: `gradients_flow_to_values` (`src/losses/non_uniform_fd.rs`) |
| LO18 | `non_uniform_fd` with the ridge term in f32 is 4.0e-2 from its own f64 | The crate's f32 is compared with neuraloperator's f64; in f64 the bound is 1e-9, over D3 (measured 6.4e-11) | deliberate | 2026-11-26 ([CM1.6c]) | `parity_losses`, `parity_losses_f64`: `non_uniform_fd_*` |
| LO19 | The equation losses take any base loss, and `F.mse_loss` broadcasts | The mean squared error, fixed; different shapes panic | limit | [CM2.5], 2026-11-26 | `parity_losses`: `equation_losses_f32_match_2_0_0`, with that loss |
| LO20 | `PoissonInteriorLoss(method="autograd")` differentiates the model in the query points | The derivatives are arguments: Burn's autodiff is first order | limit; a route for the GINO pending ([CM3.4][roadmap]) | [CM2.5], 2026-11-26 | `parity_losses`, from neuraloperator's derivatives |
| LO21 | `PoissonInteriorLoss(method="finite_difference")` is not implemented | `PoissonEqnLoss::grid` works, with any grid operator, Chebyshev matrices included (`MatrixDiff`) | deliberate | [CM2.5], 2026-11-26 | No counterpart; closed forms: `poisson_grid_finite_differences_second_order`, `poisson_grid_chebyshev_spectral` (`src/losses/equation_losses.rs`) |
| LO22 | The Poisson losses take dictionaries and an `out_sub_level`, and assert that the interior derivatives are not NaN | Plain tensors, the sub-level fixed at 1, no NaN check | deliberate | [CM2.5], 2026-11-26 (the sub-level); no reason recorded for the rest | As LO20 |

## Data

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| DA1 | `UnitGaussianNormalizer` normalises over axes of choice, with `eps` 1e-7, a mask, `partial_fit` and `from_dataset` | A mean and standard deviation per grid point over the samples, `eps` 1e-5, fitted at once on at least 2 samples; none of the options | deliberate; the options a limit, no reason recorded | [CONVENTIONS §10][conv] | unchecked |
| DA2 | A data processor normalises each batch, inside the training loop, with special ones for Burgers, the Poisson GINO, The Well and car CFD; `Normalizer` and `DictUnitGaussianNormalizer` | The loaders normalise once, at load, and the trainer decodes. No data-processor interface, neither class | deliberate; the classes a limit | [CONVENTIONS §10][conv] | unchecked |
| DA3 | `PTDataset`, HDF5, Zarr, dictionary and The Well datasets | `.mat` and `.npz` readers, and the crate's own Poisson sets | pending, each with the first operator that needs it | 2026-12-09 (M0 gate, question 2, [gate][M0]) | unchecked |
| DA4 | `Burgers1dTimeDataset`: the solution in space and time | Another task: u(x, 0) to u(x, 1), from Li et al.'s `.mat` file | pending, as DA3 | As DA3 | unchecked |
| DA5 | `DarcyDataset` and `NavierStokesDataset` load `.pt` files from Zenodo | Li et al.'s files: Darcy `.mat` files, and for Navier–Stokes the ν = 1e-3 files of `fourier_3d.py`, in space and time | pending, as DA3 | As DA3 | unchecked |
| DA6 | Nonlinear Poisson, spherical shallow water and car CFD datasets, `MeshDataModule`; `OTDataModule` and `CarOTDataset`, new at main | Missing | pending, as DA3; the last two [CM3.7][roadmap] | As DA3; [CM2.0a], 2026-12-14 | unchecked |
| DA7 | Multigrid patching is channels first; a scalar padding fraction is accepted. `make_patches` takes 1D input, but fails when it splits it | Channels last, 2D only, a fraction per axis | deliberate | [CONVENTIONS §1][conv]; [CM1.7d], 2026-12-03 | `parity_patching`, `parity_patching_f64`, bit for bit |
| DA8 | Patching with `levels=0` cannot be undone (`AttributeError`), and a margin on one axis only gives an empty tensor when undone | Both work | deliberate | [CM1.7d], 2026-12-03 | The crate's side: `levels_zero_is_the_identity`, `one_axis_margin_unpads_that_axis` (`src/data/transforms/patching.rs`) |
| DA9 | When a level has more windows than 2^levels, torch raises or folds them into the channels; a margin wider than the field raises | The first always panics; the second wraps periodically | deliberate | [CM1.7d], 2026-12-03 | The panic: `a_fifth_window_panics` (`src/data/transforms/patching.rs`); the wrap unchecked |
| DA10 | `MGPatchingDataProcessor` has normalisers and a device, and runs in the `Trainer` | Neither, and not connected to the crate's trainer | deliberate (normalisers, 2026-12-03); limit (trainer) | [CM1.7d], question 1 | `parity_patching`, without normalisers |
| DA11 | `MGPatchingTransform`, `RandomMGPatch`, `MGPTensorDataset` | Missing. The first cannot be built in neuraloperator (`super.__init__()`) | limit: the matrix's task, CM1.7, is closed | Left out of [CM1.7d], 2026-12-03 | unchecked |
| DA12 | `IncrementalDataProcessor` tests `self.train`, a method, so always true: in evaluation it still normalises the target and never decodes | No normalisers: the data are normalised at load, the decoder is subsampled with the batch, and evaluation decodes | deliberate | [CM1.7c], 2026-12-04; [CM1.7f], 2026-12-04, question 2. The always-true test is not recorded there | `parity_incremental`: `resolution_matches_2_0_0` (the schedule and the subsampling) |
| DA13 | `IncrementalDataProcessor` subsamples axes 2 and 3, from `[2, 1]` and a resolution of 16 by default | The rates must be given; the trainer subsamples every spatial axis, and reads the resolution from the data | deliberate | [CM1.7f], 2026-12-04 | As DA12 |

## Training and optimisers

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| TR1 | The `Trainer` takes any model, and batches as dictionaries | Any `GridOperator<R>`, one tensor in and one out, with one output channel | deliberate (the type); limit (the channel) | D4, 2026-11-24; [CM0.3], 2026-11-25; [CONVENTIONS §1][conv] | not a numerical matter |
| TR2 | With an output normaliser, the training loss is on normalised outputs and targets | On decoded outputs and physical targets, in training as in evaluation | deliberate | [CONVENTIONS §10][conv] | Not compared. [CM1.8]'s Python runs used the crate's loss |
| TR3 | Any torch scheduler, stepped once per epoch | A cosine stepped once per batch, or a step schedule | deliberate; other schedules a limit | Constraint 1 | Not compared. [CM1.8]'s Python runs stepped the cosine per batch |
| TR4 | Any training loss, `LpLoss(d=2)` by default, any evaluation losses, several test loaders, `eval_interval`, a regulariser, autoregressive evaluation | The relative L² or the squared one; one test set, every epoch; none of the rest | limit | No task set (the matrix's `Trainer` row) | unchecked |
| TR5 | `save_every` and `save_best`; a resumed run repeats the saved epoch | A checkpoint at fixed epochs and after the last, no `save_best`; a resumed run continues at the next epoch, bit for bit on Flex, incremental schedules included | deliberate; `save_best` a limit | 2026-11-02 ([2D Phase 9](../poisson2d/phase9/README.md), P2 and P3); [CM1.7f], 2026-12-04 | The crate's side: `incremental_run_resumes_bit_for_bit` (`src/training/trainer/tests/incremental.rs`). neuraloperator's read, not run |
| TR6 | `DistributedDataParallel`, and `setup` from a config | Data parallel by the crate's own replicas, no `setup` | deliberate | 2D Phase 9 T2 (`src/training/data_parallel.rs`) | unchecked |
| TR7 | Its examples train with its own `AdamW` | Adam with coupled decay by default. `OptimizerConfig::NeuralopAdamW` is neuraloperator's; `OptimizerConfig::AdamW` is Burn's, another algorithm | deliberate | Constraint 1; [CM1.7a], 2026-12-02 | `parity_adamw`, `parity_adamw_f64` |
| TR8 | `AdamW` keeps one second moment, the squared modulus, for a complex weight | Two real parameters, each with its own: 0.4 % apart after 1 step, 1.3 % after 5 | deliberate | 2026-12-02 ([CM1.7a], question 1); not reopened, as training parity was met ([results][cm1-8]) | `parity_adamw`: `complex_split_f32_matches_2_0_0` (on the parts), `complex_weight_with_shared_moment_fails_parity` (the gap) |
| TR9 | GaLore in `AdamW` projects a complex weight with one complex projector | A real projector per part: 0.8 % apart after 1 step, 1.6 % after 5. The complex projector exists, outside the optimiser | deliberate | 2026-12-03 ([CM1.7b], question 1) | `parity_adamw_galore`: `complex_weight_by_parts_f32_matches_2_0_0_on_parts`, `complex_weight_by_parts_misses_2_0_0_complex_projector` (the gap) |
| TR10 | Main recomputes GaLore's factors every `update_proj_gap` steps, in at most 10 sweeps, from the previous ones | 2.0.0's by default: computed once, up to 100 sweeps. Main's by `refresh`, `warm_restart: Some(true)`, `tucker_n_iter_max: Some(10)` | deliberate | 2026-12-14 ([CM2.0a], question 1); [CM2.0e], 2026-12-16 | Main's schedule: `parity_galore_main`, `parity_galore_main_f64`. The default, against 2.0.0 only: `parity_galore`, `parity_galore_f64` |
| TR11 | `AdamW` with GaLore on a matrix: 2.0.0's f32 is 1.4e-5 from its own f64 | The crate's f32 is compared with that f64, at 2.0.0's own error (1.395e-5) on Flex, over D3: 8.3e-6. On a GPU backend the bound is twice that, 2.79e-5: Metal gives 1.316e-5 or 1.604e-5, by the kernel Burn's autotuner picks | deliberate | 2026-12-03 ([CM1.7b], question 2); the GPU bound 2026-12-16 ([CM2.0g], question 1) | `parity_adamw_galore`: `matrix_galore_f32_matches_2_0_0_f64`, against 2.0.0; main's schedule in f64 only |
| TR12 | Complex Tucker factors have phases that a 1e-7 change can turn | Compared up to phase, not entry by entry, where an unfolding is tall | deliberate | 2026-11-27 ([CM3.6b]) | `parity_galore`: `complex_matrix_f32_matches_2_0_0_up_to_phase` |
| TR13 | A `cdouble` gradient fails in GaLore, which casts to `cfloat` | Works in f64 | deliberate | [CM3.6b], 2026-11-27 | `parity_galore_f64`, against neuraloperator with the cast removed |
| TR14 | GaLore accepts ranks above an unfolding's width and, at main, a first projection at any step. 2.0.0 also accepts `warm_restart`, which never acts there | Such ranks panic, and so does `warm_restart` without `refresh`; without `refresh`, so does a first projection at a step that is not a multiple of the gap | deliberate; large ranks a limit | [CM3.6a], 2026-11-27; [CM1.7b], 2026-12-03; [CM2.0e], 2026-12-16 | The panics: `src/optim/galore/tests.rs` |
| TR15 | `activation_checkpoint` in GaLore; `TensorGRaD`, `UnstructuredSparseProjector` and `fno_tensorgrad_param_groups`, new at main | None of them. TensorGRaD's dense projector is the crate's GaLore one | limit (the checkpointing changes memory only); the rest pending ([CM3.8][roadmap]) | [CM3.6a], 2026-11-27; [CM2.0a], 2026-12-14 | unchecked |
| TR16 | Incremental modes grow through odd counts | A schedule that can set an odd count below the maximum, on an axis other than the last, is rejected: in 2D and above a run grows by at most one step | limit (LA4) | 2026-12-11 ([CM1.9b3]) | `odd_counts_below_the_maximum_are_rejected` (`src/training/incremental/tests.rs`); the bare schedule in `parity_incremental` |
| TR17 | `IncrementalFNOTrainer` works with any optimiser whose `step` needs no closure. `use_distributed=True` is accepted, but a model wrapped for it fails at the first incremental update, after the first epoch | Adam-type and SOAP steps on one device; Gauss–Newton, L-BFGS, several devices, and a separable first layer under the gradient criterion are rejected at the start | limit | [CM1.7f], 2026-12-04 | The panics: `src/training/trainer/tests/incremental.rs`, `src/training/incremental/tests.rs`, `src/training/config.rs` |
| TR18 | The gradient criterion fails when there are fewer layers than axes; the loss criterion reads whatever loss is trained | No such failure; it always reads the unsquared relative L² | deliberate | [CM1.7f], 2026-12-04, question 4 (the loss). The failure is not recorded in a task | `parity_incremental`, with enough layers |
| TR19 | `mixed_precision=True` is torch's autocast: each operation picks its precision, the loss included; bf16 on the CPU by default | The whole forward runs on an f16 copy of the model, but for the spectral layer's FFTs, in f32 like the loss. f16 only | deliberate; bf16 a limit | Burn has no autocast; 2026-12-07 ([CM1.7e]); [CM1.7h], 2026-12-09 | Unchecked against neuraloperator. Against the crate's f32, within 7e-3: `mixed_losses_track_f32` (`src/training/trainer/tests/mixed_precision.rs`) |
| TR20 | Mixed precision has no loss scaling | An optional fixed `loss_scale`, off by default | deliberate | 2026-12-07 ([CM1.7e], question 3) | `unscale_undoes_a_power_of_two_scale` (`src/training/trainer/tests/mixed_precision.rs`) |
| TR21 | Mixed precision works with batch norm, frozen parameters, several devices and any optimiser whose `step` needs no closure | Batch norm, frozen parameters, Gauss–Newton, L-BFGS and several devices are rejected | limit | [CM1.7h], 2026-12-09 | The panics for batch norm and Gauss–Newton: `src/training/trainer/tests/mixed_precision.rs`; several devices: `one_device_only_names_the_option` (`src/training/config.rs`); the rest unchecked |
| TR22 | Under mixed precision autocast also decides for the resampling and the continuation | Their FFTs (resampling in 3D and above, Fourier continuation) run in f16, which panics on a GPU | limit | [CM1.7h], 2026-12-09 | unchecked |
| TR23 | Weights & Biases in the trainer | MLflow, by export or live | deliberate; W&B not planned (NP3) | 2026-12-09 (M0 gate, [gate][M0]) | not a numerical matter |

## Numerics and backends

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| NU1 | The spectrum is `cfloat` and the embeddings' grids are f32 whatever the input, so an f64 model is accurate to f32 | Flex's f64 FFT uses f32 twiddles, so the same holds. D3 in f64 is not shown for anything with an FFT or those grids | limit, of both | D3, amended 2026-11-25; `upstream/burn/flex-f64-fft-f32-twiddles` | The FFT and embedding tests of `parity_*_f64`, `#[ignore]`d with the error recorded (5e-10 to 1.6e-6) |
| NU2 | Half and mixed blocks at main's default `enforce_hermitian_symmetry=True`: in 2D the split inverse moves the output 2.7e-5 and 2.2e-5 (`fno2d_{half,mixed}`) from 2.0.0's; in 1D the two are equal bit for bit | The plain inverse (LA2), within NU3's bounds of the fixtures at main: 5.3e-5 and 3.4e-5 on Flex | deliberate, as LA2 | [CM2.0b2], 2026-12-16 | `parity_precision`, on the cuda fixtures at main, on Flex, Metal and cuda ([results][cm2-0b]) |
| NU3 | Half and mixed blocks have the accuracy of f16 | Held to 2e-3 for the layer and 2e-4 for the FNO, over D3 (measured on Flex 9.6e-4 and 5.3e-5 at main's fixtures, 5.7e-5 at 2.0.0's) | deliberate | 2026-12-07 and 2026-12-08 ([CM1.7g]); [CM2.0b2], 2026-12-16 | `parity_precision`: the layer in 1D, the FNO in 2D |
| NU4 | Runs in f64 on cuda | Burn 0.23.0-pre.2 has no f64 matmul on cuda | limit | Upstream; `CLAUDE.md`, "Burn" | unchecked |
| NU5 | torch's random generator | Burn's: for one seed, the initial weights, shuffles and dropout masks are never torch's | limit | [Proposal §1.3][design]; parity loads the weights | Distributions only: `spectral_init`, `parity_block_parts` |
| NU6 | Training to the same error: 2D Poisson, 3 seeds, 1.0321e-2 (the crate's original FNO) and 7.9125e-3 (neuraloperator's defaults) | 1.0521e-2 (+1.9 %) and 7.6437e-3 (−3.4 %), within the 10 % rule. Measured against 2.0.0, not repeated at main | deliberate: not rerun, 2026-12-14 | [CM1.8], 2026-12-08; [CM2.0a] | [results][cm1-8] |
| NU7 | 0.71 s and 0.96 s per epoch on an A100, in the same runs | 5.97 s and 6.89 s, 8.4 and 7.2 times slower; another process shared the GPU for most runs | limit | Burn 0.23; reported, not a gate | [results][cm1-8] |
| NU8 | Peak memory, by torch's allocator | No allocator figure: a reading of the whole device. By process, the same way for both (2.0.0, one seed): arm A 848 MiB against 900, arm B 920 against 1006; which is smaller on arm A is not settled | limit: the crate reports no figure of its own | CM1.8d, 2026-12-22 ([gate][M1]) | `results/cm1-8.md`, "Memory" |
| NU9 | torch differentiates bicubic interpolation on every device | Burn's GPU backends have no backward for it, so a 2D `FNO` whose layers change the resolution trains on Flex only (the forward runs everywhere). The `UNO` and `FNOBlock` avoid it (LA31) | limit | Upstream (`cubek-interpolate` 0.4.0-pre.2); [CM2.2c], 2026-12-18 | unchecked: no GPU training test of a scaled 2D `FNO` |

## Not planned

Decided against by the author. Other rows name single options that are left out.

| # | neuraloperator | The crate | Kind | Why | Checked |
| --- | --- | --- | --- | --- | --- |
| NP1 | `mpu.*`, model parallelism, and the distributed form of multigrid patching | Data parallel only | not planned | 2026-12-09 (M0 gate, [gate][M0]); [CM1.7d], 2026-12-03 | – |
| NP2 | `web_utils`: downloads and checksums | None | not planned | 2026-12-09 ([gate][M0]) | – |
| NP3 | `wandb_login`, the API-key helpers, `get_project_root` | None; MLflow (TR23) | not planned | 2026-12-09 ([gate][M0]) | – |
| NP4 | `partialclass` | None: a preset is a method of the config | not planned | 2026-12-09 ([gate][M0]) | – |
| NP5 | `Transform`, `CompositeTransform`, `DictTransform` | None | not planned | 2026-12-09 ([gate][M0]) | – |
| NP6 | `spectrum_2d` | None | not planned | 2026-12-09 ([gate][M0]) | – |
| NP7 | `compute_rank`, `compute_stable_rank`, `compute_explained_variance` | None public. The explained variance is inside the incremental schedule; `metrics::pod` is another method | not planned | 2026-12-09 ([gate][M0]) | The explained variance, through `parity_incremental` |
| NP8 | `iterative_resample`, and `resample` by a factor on chosen axes | `resample` takes output lengths, over every spatial axis | not planned | 2026-12-16 ([CM2.2a], question 7) | `parity_fno`: `fno{1,2,3}d_scaling` (every axis) |

## No longer differences from main

Differences from 2.0.0 that main's own changes removed:

- **Odd grid lengths on an axis other than the last.** 2.0.0 shifted the kept modes by one bin;
  main fixed it (#688) and gives the crate's output ([CM2.0c], 2026-12-15;
  `parity_spectral_conv`: `spectral_conv2d_odd_extent_f32_matches_main`).
- **`ICLoss`.** 2.0.0 compared the first channel with the input; main compares every channel with
  the label (#683), and `ic_loss` follows main (decided 2026-12-14, [CM2.0f], 2026-12-15;
  `parity_losses`: `ic_loss2d_f32_matches_main`).

## Upstream behaviour copied as it is

Not differences, but easy to take for mistakes of the crate:

- A resized spectrum is cut or padded at the end of every axis ([CM1.5b]).
- `FourierDiff`'s low-pass filter in 2D and 3D exchanges the x and y cutoffs, and its mask is
  one-sided ([CM2.4b]).
- The incremental modes change layer 0 only and accumulate its weight, not its gradient; the
  paper's form is not offered (2026-12-03, [CM1.7c]). In 1D the count, already halved, is halved
  again at each update.
- `EquidistantDiscreteContinuousConv2d`: `periodic` does not reach the forward, which pads
  with zeros, so the crate's config has no `periodic`; the weight has more kernel slots than
  the basis fills; with a stride the output extents are `conv2d`'s, not `out_shape`
  ([CM2.3a]).
- `LocalNOBlocks` with pre-activation adds the differential and DISCO terms to the skip, so a
  block without a skip drops them ([CM2.3b2]).
- Dropout also follows the last layer of a channel MLP, against neuraloperator's own docstring
  ([CM1.9b3]).

[conv]: ../CONVENTIONS.md
[design]: ../design/neural-operator-library.md
[roadmap]: roadmap.md
[M0]: gates/M0.md
[M1]: gates/M1.md
[cm1-8]: results/cm1-8.md
[CM0.3]: tasks/CM0.3.md
[CM0.4]: tasks/CM0.4.md
[CM0.8]: tasks/CM0.8.md
[CM1.1]: tasks/CM1.1.md
[CM1.2]: tasks/CM1.2.md
[CM1.3a]: tasks/CM1.3a.md
[CM1.3b]: tasks/CM1.3b.md
[CM1.4]: tasks/CM1.4.md
[CM1.5a]: tasks/CM1.5a.md
[CM1.5b]: tasks/CM1.5b.md
[CM1.5c]: tasks/CM1.5c.md
[CM1.5d]: tasks/CM1.5d.md
[CM1.6a]: tasks/CM1.6a.md
[CM1.6b]: tasks/CM1.6b.md
[CM1.6c]: tasks/CM1.6c.md
[CM1.7a]: tasks/CM1.7a.md
[CM1.7b]: tasks/CM1.7b.md
[CM1.7c]: tasks/CM1.7c.md
[CM1.7d]: tasks/CM1.7d.md
[CM1.7e]: tasks/CM1.7e.md
[CM1.7f]: tasks/CM1.7f.md
[CM1.7g]: tasks/CM1.7g.md
[CM1.7h]: tasks/CM1.7h.md
[CM1.8]: tasks/CM1.8.md
[CM1.8c]: tasks/CM1.8c.md
[CM1.9b2]: tasks/CM1.9b2.md
[CM1.9b3]: tasks/CM1.9b3.md
[CM2.0a]: tasks/CM2.0a.md
[CM2.0b2]: tasks/CM2.0b2.md
[CM2.0c]: tasks/CM2.0c.md
[CM2.0d]: tasks/CM2.0d.md
[CM2.0e]: tasks/CM2.0e.md
[CM2.0f]: tasks/CM2.0f.md
[CM2.1]: tasks/CM2.1.md
[CM2.1b]: tasks/CM2.1b.md
[CM2.2a]: tasks/CM2.2a.md
[CM2.2b]: tasks/CM2.2b.md
[CM2.4a]: tasks/CM2.4a.md
[CM2.4b]: tasks/CM2.4b.md
[CM2.5]: tasks/CM2.5.md
[CM3.6a]: tasks/CM3.6a.md
[CM3.6b]: tasks/CM3.6b.md
[CM2.0g]: tasks/CM2.0g.md
[CM3.1]: tasks/CM3.1.md
[cm2-0b]: results/cm2-0b.md
[CM2.2c]: tasks/CM2.2c.md
[CM2.2d]: tasks/CM2.2d.md
[CM2.2f]: tasks/CM2.2f.md
[CM2.3a]: tasks/CM2.3a.md
[CM2.3b2]: tasks/CM2.3b2.md
