"""Write output-parity fixtures from neuraloperator 2.0.0 (library objective, CM0.2).

Each fixture is `tests/fixtures/parity/<config>_<dtype>.npz` with a `.json` sidecar:
the weights of a seeded 2.0.0 model, a seeded input and the model's output on the CPU.
See README.md for the format.

    uv run python generate.py            # write every fixture
    uv run python generate.py --check    # regenerate in memory, compare bit for bit
"""

import numpy as np
import torch
import torch.nn.functional as F
from neuralop.layers.channel_mlp import ChannelMLP
from neuralop.layers.embeddings import GridEmbeddingND, RotaryEmbedding2D, SinusoidalEmbedding
from neuralop.layers.fno_block import FNOBlocks
from neuralop.layers.legacy_spectral_convolution import SpectralConv as LegacySpectralConv
from neuralop.layers.spectral_convolution import SpectralConv
from neuralop.layers.normalization_layers import AdaIN, InstanceNorm
from neuralop.layers.skip_connections import skip_connection
from neuralop.models import FNO, UNO
from neuralop.models.local_no import LocalNO

import fixtures
from fixtures import DTYPES, MAX_PARAMS, PREFIX, platform_name, versions

WEIGHT_SEED = 0
INPUT_SEED = 1
DROPOUT_SEED = 3


class AdaINWithEmbedding(AdaIN):
    """2.0.0's `AdaIN` with its embedding drawn at build and kept as a buffer, so the fixture
    carries it (2.0.0 sets it by `set_embedding` before each forward)."""

    def __init__(self, embed_dim, in_channels):
        super().__init__(embed_dim, in_channels)
        del self.embedding
        self.register_buffer("embedding", torch.randn(embed_dim))


def legacy_conv(in_channels, out_channels, n_modes, **_):
    """2.0.0's legacy layer as `FNOBlocks`' `conv_module`, without its bias (the crate's
    `SpectralConv` has none). `FNOBlocks` also passes the new layer's keywords
    (`max_n_modes`, `separable`, …), all at their defaults, which the legacy layer lacks."""
    return LegacySpectralConv(in_channels, out_channels, n_modes, bias=False)


class FNOBlocksRun(torch.nn.Module):
    """2.0.0's `FNOBlocks` over every layer index, as its `FNO.forward` runs them, by default with
    the legacy convolution; with AdaIN one seeded embedding, a buffer, set on every norm."""

    def __init__(self, ada_in_features=None, conv_module=legacy_conv, **kwargs):
        super().__init__()
        self.fno_blocks = FNOBlocks(conv_module=conv_module, ada_in_features=ada_in_features, **kwargs)
        embedding = None if ada_in_features is None else torch.randn(ada_in_features)
        self.register_buffer("embedding", embedding)

    def forward(self, x):
        if self.embedding is not None:
            self.fno_blocks.set_ada_in_embeddings(self.embedding)
        for i in range(self.fno_blocks.n_layers):
            x = self.fno_blocks(x, i)
        return x


# The activations `FNOConfig::activation` offers, in the order of the crate's `Activation`
# (`F.leaky_relu` at its default slope, 0.01).
ACTIVATIONS = [F.relu, F.gelu, torch.tanh, torch.sigmoid, F.silu, F.leaky_relu, F.selu, F.mish, F.hardswish, F.softsign]


class Activations(torch.nn.Module):
    """Each of `ACTIVATIONS` applied to a one-channel input, stacked along the channels."""

    def forward(self, x):
        return torch.cat([f(x) for f in ACTIVATIONS], dim=1)


class Rotary2d(torch.nn.Module):
    """2.0.0's `RotaryEmbedding2D(dim)` applied in 2D: channels 0 and 1 of the input are the x
    and y coordinates, the remaining `2 · dim` the features `t`; the output is
    `apply_2d_rotary_pos_emb(t, rope(x), rope(y))`."""

    def __init__(self, dim):
        super().__init__()
        self.rope = RotaryEmbedding2D(dim)

    def forward(self, x):
        freqs_x, freqs_y = self.rope(x[..., 0]), self.rope(x[..., 1])
        return RotaryEmbedding2D.apply_2d_rotary_pos_emb(x[..., 2:], freqs_x, freqs_y)


BOUNDARIES = [[0.0, 2.0], [-1.0, 1.0]]


def fno_boundaries(in_channels, **kwargs):
    """2.0.0's `FNO` with a `GridEmbeddingND` on `BOUNDARIES` instead of the unit square."""
    grid = GridEmbeddingND(in_channels=in_channels, dim=2, grid_boundaries=BOUNDARIES)
    return FNO(in_channels=in_channels, positional_embedding=grid, **kwargs)


class FNOOutputShape(FNO):
    """2.0.0's `FNO` whose forward passes `output_shape`: a tuple (the last layer's shape), or a
    list of one shape or `None` per layer (CM1.9b3)."""

    def __init__(self, output_shape, **kwargs):
        super().__init__(**kwargs)
        self.output_shape = output_shape

    def forward(self, x):
        return super().forward(x, output_shape=self.output_shape)


class ChannelMLPTrainStep(ChannelMLP):
    """2.0.0's `ChannelMLP` with torch's RNG seeded at `DROPOUT_SEED` before the forward, so a
    training step's output (one draw of the masks; `build` leaves it in train mode, CM1.9b3) is
    reproducible."""

    def forward(self, x):
        torch.manual_seed(DROPOUT_SEED)
        return super().forward(x)


class CrateFNO(torch.nn.Module):
    """This crate's default `FNO` (`FNOConfig::new(modes, in, out)` with no block option; CONVENTIONS
    §1-§2) from 2.0.0's legacy (corner) convolution and torch layers (library CM1.8a, arm A of
    CM1.8): the crate's grid (`linspace(0, 1)` per axis, endpoints included, the last axis's
    channel first) after the data channels, a linear lift `fc0`, per layer
    `relu(conv(x) + w(x))` (no activation after the last) with a 1×1 skip `w` with bias, then
    `fc2(relu(fc1(x)))`, `fc1` 128 wide. `modes` are the crate's per corner: the legacy
    layer's `n_modes` are twice them. Channels first, `(batch, in_channels, *grid)`."""

    def __init__(self, modes, in_channels, out_channels, hidden_channels=32, n_layers=4, projection=128):
        super().__init__()
        d = len(modes)
        self.fc0 = torch.nn.Linear(in_channels + d, hidden_channels)
        self.convs = torch.nn.ModuleList(
            LegacySpectralConv(hidden_channels, hidden_channels, tuple(2 * m for m in modes), bias=False)
            for _ in range(n_layers)
        )
        self.ws = torch.nn.ModuleList(torch.nn.Conv1d(hidden_channels, hidden_channels, 1) for _ in range(n_layers))
        self.fc1 = torch.nn.Linear(hidden_channels, projection)
        self.fc2 = torch.nn.Linear(projection, out_channels)

    def grid(self, x):
        batch, _, *extents = x.shape
        # the crate's `grid_cl`: the last spatial axis's coordinate is channel 0
        lines = [torch.linspace(0, 1, n, dtype=x.dtype, device=x.device) for n in extents]
        mesh = torch.meshgrid(*lines, indexing="ij")[::-1]
        return torch.stack(mesh).expand(batch, -1, *extents)

    def forward(self, x):
        x = torch.cat([x, self.grid(x)], dim=1)
        x = self.fc0(x.movedim(1, -1)).movedim(-1, 1)
        for i, (conv, w) in enumerate(zip(self.convs, self.ws)):
            x = conv(x) + w(x.flatten(2)).view(x.shape)
            if i < len(self.convs) - 1:
                x = F.relu(x)
        x = F.relu(self.fc1(x.movedim(1, -1)))
        return self.fc2(x).movedim(-1, 1)


def blocks(n_modes, channels=4, n_layers=2, **kwargs):
    """`FNOBlocks(channels, channels, n_modes, n_layers, **kwargs)`, 2.0.0's defaults otherwise."""
    return FNOBlocksRun(in_channels=channels, out_channels=channels, n_modes=n_modes, n_layers=n_layers, **kwargs)


FNO3D_SCALING = dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2, resolution_scaling_factor=[[2, 1, 1.5], [1, 0.5, 1]])

UNO_SMALL = dict(lifting_channels=8, projection_channels=8, channel_mlp_skip="linear")

# name -> (model class, kwargs, input shape (batch, channels, *grid)).
# 2.0.0's defaults except the sizes.
CONFIGS = {
    "fno1d": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=8), (2, 1, 64)),
    "fno2d": (FNO, dict(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=8), (2, 1, 32, 32)),
    # CM1.1: the legacy corner-layout layer, in ≠ out, odd and non-power-of-two extents.
    "legacy_spectral_conv1d": (LegacySpectralConv, dict(in_channels=3, out_channels=4, n_modes=(12,)), (2, 3, 50)),
    "legacy_spectral_conv2d": (LegacySpectralConv, dict(in_channels=3, out_channels=4, n_modes=(8, 6)), (2, 3, 24, 21)),
    "legacy_spectral_conv3d": (LegacySpectralConv, dict(in_channels=2, out_channels=3, n_modes=(6, 4, 4)), (2, 2, 12, 10, 9)),
    # CM1.2: the centred layer (`fft_norm="forward"`), converted to corners at load.
    "spectral_conv2d": (SpectralConv, dict(in_channels=3, out_channels=4, n_modes=(8, 6)), (2, 3, 24, 21)),
    "spectral_conv2d_backward": (SpectralConv, dict(in_channels=3, out_channels=4, n_modes=(8, 6), fft_norm="backward"), (2, 3, 24, 21)),
    "spectral_conv2d_odd": (SpectralConv, dict(in_channels=3, out_channels=4, n_modes=(7, 6)), (2, 3, 24, 21)),
    "spectral_conv3d": (SpectralConv, dict(in_channels=2, out_channels=3, n_modes=(6, 5, 4)), (2, 2, 12, 10, 9)),
    "spectral_conv2d_separable": (SpectralConv, dict(in_channels=4, out_channels=4, n_modes=(8, 6), separable=True), (2, 4, 24, 21)),
    "spectral_conv2d_max_modes": (SpectralConv, dict(in_channels=3, out_channels=4, n_modes=(6, 6), max_n_modes=(10, 8)), (2, 3, 24, 21)),
    # CM2.0c: odd extents on the shifted axes. Main undoes its `fftshift` with `ifftshift` (#688);
    # 2.0.0 applied `fftshift` twice, moving its output spectrum by one bin there.
    "spectral_conv2d_odd_extent": (SpectralConv, dict(in_channels=3, out_channels=4, n_modes=(8, 6)), (2, 3, 23, 21)),
    "spectral_conv3d_odd_extent": (SpectralConv, dict(in_channels=2, out_channels=3, n_modes=(6, 5, 4)), (2, 2, 13, 11, 9)),
    "fno2d_odd_extent": (FNO, dict(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=8), (2, 1, 23, 21)),
    # CM1.3a: the block parts of FNOBlocks, 1D to 3D.
    "channel_mlp1d": (ChannelMLP, dict(in_channels=4, hidden_channels=2), (2, 4, 7)),
    "channel_mlp3d": (ChannelMLP, dict(in_channels=3, out_channels=5, hidden_channels=4, n_layers=3, non_linearity=torch.tanh), (2, 3, 5, 4, 3)),
    "linear_skip3d": (skip_connection, dict(in_features=3, out_features=5, n_dim=3, skip_type="linear"), (2, 3, 5, 4, 3)),
    "soft_gating2d": (skip_connection, dict(in_features=4, out_features=4, n_dim=2, skip_type="soft-gating"), (2, 4, 6, 5)),
    "instance_norm1d": (InstanceNorm, dict(), (2, 4, 9)),
    "group_norm3d": (torch.nn.GroupNorm, dict(num_groups=1, num_channels=4), (2, 4, 5, 4, 3)),
    "ada_in2d": (AdaINWithEmbedding, dict(embed_dim=3, in_channels=4), (2, 4, 6, 5)),
    # CM1.3b: FNOBlocks, post- and pre-activation, for each norm.
    "fno_blocks_post1d": (blocks, dict(n_modes=(8,)), (2, 4, 20)),
    "fno_blocks_pre1d": (blocks, dict(n_modes=(8,), preactivation=True), (2, 4, 20)),
    "fno_blocks_instance_post2d": (blocks, dict(n_modes=(6, 4), norm="instance_norm"), (2, 4, 12, 10)),
    "fno_blocks_instance_pre2d": (blocks, dict(n_modes=(6, 4), norm="instance_norm", preactivation=True), (2, 4, 12, 10)),
    "fno_blocks_group_post3d": (blocks, dict(n_modes=(4, 4, 4), norm="group_norm", fno_skip="soft-gating", channel_mlp_skip="linear", channel_mlp_expansion=1.0), (2, 4, 8, 7, 6)),
    "fno_blocks_group_pre3d": (blocks, dict(n_modes=(4, 4, 4), norm="group_norm", fno_skip="identity", channel_mlp_skip="identity", preactivation=True), (2, 4, 8, 7, 6)),
    # AdaIN's MLP is 512 wide: one layer and 2 channels keep P within D8.
    "fno_blocks_ada_in_post2d": (blocks, dict(n_modes=(6, 4), channels=2, n_layers=1, norm="ada_in", ada_in_features=2), (2, 2, 12, 10)),
    "fno_blocks_ada_in_pre2d": (blocks, dict(n_modes=(6, 4), channels=2, n_layers=1, norm="ada_in", ada_in_features=2, preactivation=True), (2, 2, 12, 10)),
    # No channel MLP, no norm: 2.0.0 applies the activation twice per layer (tanh shows it).
    "fno_blocks_plain1d": (blocks, dict(n_modes=(8,), use_channel_mlp=False, fno_skip="soft-gating", non_linearity=torch.tanh), (2, 4, 20)),
    # CM2.2b: one block (a UNO layer) whose width and resolution change, with main's centred
    # convolution. Soft gating keeps the width, so the MLP skip is linear.
    "fno_block_widths_post1d": (FNOBlocksRun, dict(conv_module=SpectralConv, in_channels=3, out_channels=5, n_modes=(8,), resolution_scaling_factor=[[1.5]], channel_mlp_skip="linear"), (2, 3, 20)),
    "fno_block_widths_pre2d": (FNOBlocksRun, dict(conv_module=SpectralConv, in_channels=3, out_channels=6, n_modes=(6, 4), resolution_scaling_factor=[[0.5, 1.5]], channel_mlp_skip="linear", norm="instance_norm", preactivation=True), (2, 3, 12, 10)),
    "fno_block_widths_group3d": (FNOBlocksRun, dict(conv_module=SpectralConv, in_channels=4, out_channels=6, n_modes=(4, 4, 4), resolution_scaling_factor=[[2, 1, 1.5]], channel_mlp_skip="linear", norm="group_norm", norm_groups=3, factorization="tucker", rank=0.5), (2, 4, 6, 7, 6)),
    "activations1d": (Activations, dict(), (2, 1, 64)),
    # CM1.4: the embedding, lifting and projection alone (`n_layers=0`: no Fourier layer).
    "fno_lift_project1d": (FNO, dict(n_modes=(8,), in_channels=2, out_channels=1, hidden_channels=6, n_layers=0), (2, 2, 20)),
    # Lifting ratio 0: one layer; projection int(1.5 · 5) = 7 wide.
    "fno_lift_project2d_linear": (FNO, dict(n_modes=(4, 4), in_channels=2, out_channels=3, hidden_channels=5, n_layers=0, lifting_channel_ratio=0, projection_channel_ratio=1.5, non_linearity=torch.tanh), (2, 2, 6, 5)),
    "fno_lift_project3d_no_grid": (FNO, dict(n_modes=(4, 4, 4), in_channels=3, out_channels=2, hidden_channels=4, n_layers=0, positional_embedding=None), (2, 3, 5, 4, 3)),
    "fno_lift_project2d_boundaries": (fno_boundaries, dict(n_modes=(4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=0), (2, 2, 6, 5)),
    # CM1.5a: the whole FNO (centred convolutions with bias) over a sweep of its options.
    "fno3d": (FNO, dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2), (2, 2, 8, 6, 5)),
    "fno2d_instance_pre": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, norm="instance_norm", preactivation=True, non_linearity=torch.tanh), (2, 1, 16, 12)),
    "fno1d_group_skips": (FNO, dict(n_modes=(10,), in_channels=2, out_channels=1, hidden_channels=6, norm="group_norm", fno_skip="soft-gating", channel_mlp_skip="linear", channel_mlp_expansion=1.0, lifting_channel_ratio=0, projection_channel_ratio=1.5, positional_embedding=None, non_linearity=F.silu), (2, 2, 40)),
    "fno2d_separable": (FNO, dict(n_modes=(6, 6), max_n_modes=(8, 8), separable=True, in_channels=1, out_channels=1, hidden_channels=6), (2, 1, 16, 16)),
    # An odd centred count (7): the crate's corners carry a zero row for it (CM1.2).
    "fno2d_odd_stabilizer": (FNO, dict(n_modes=(7, 6), in_channels=1, out_channels=1, hidden_channels=6, fno_skip="identity", channel_mlp_skip=None, stabilizer="tanh"), (2, 1, 16, 14)),
    "fno1d_pre_no_mlp": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, use_channel_mlp=False, preactivation=True, stabilizer="tanh", non_linearity=F.relu), (2, 1, 32)),
    # CM1.5b: domain padding (symmetric, a fraction per axis) and resolution scaling (the
    # convolution's output size, the skips resampled: linear 1D, bicubic 2D, Fourier 3D).
    "fno1d_padding": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, domain_padding=0.25), (2, 1, 40)),
    "fno2d_padding": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, domain_padding=[0.2, 0.1]), (2, 1, 20, 18)),
    "fno3d_padding": (FNO, dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2, domain_padding=0.25), (2, 2, 8, 6, 5)),
    "fno1d_scaling": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, resolution_scaling_factor=[1.5, 1, 0.5, 1]), (2, 1, 32)),
    "fno2d_scaling": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, resolution_scaling_factor=[[2, 1.5], [0.5, 1]]), (2, 1, 12, 10)),
    # CM2.0c: main's `enforce_hermitian_symmetry=True` (its default, #702) zeroes the imaginary
    # part of the last stored bin when the output's last extent is even; here the kept modes fill
    # that axis and it is resized, so the bin is an ordinary one. The crate keeps 2.0.0's inverse,
    # main's `False` (CM2.0a question 6 (b)); `_hermitian` is the default, a known difference.
    "fno3d_scaling": (FNO, dict(FNO3D_SCALING, enforce_hermitian_symmetry=False), (2, 2, 8, 6, 5)),
    "fno3d_scaling_hermitian": (FNO, FNO3D_SCALING, (2, 2, 8, 6, 5)),
    # Padding with scaling runs in 2.0.0 only when one layer scales (its unpad lookup).
    "fno2d_padding_scaling": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=1, domain_padding=0.25, resolution_scaling_factor=2), (2, 1, 12, 10)),
    "fno2d_output_shape": (FNOOutputShape, dict(output_shape=(20, 15), n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2), (2, 1, 12, 10)),
    # CM1.9b3: a list, one shape (or `None`: the layer's own) per layer.
    "fno2d_layer_shapes": (FNOOutputShape, dict(output_shape=[(16, 13), None, (20, 15)], n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=3), (2, 1, 12, 10)),
    # CM1.9b3: the block channel MLPs' dropout, off in eval; and one training step of a
    # dropout MLP (one layer, so a kept entry is the eval output times 1 / (1 - p)).
    "fno2d_dropout": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, channel_mlp_dropout=0.5), (2, 1, 12, 10)),
    "channel_mlp_dropout1d": (ChannelMLPTrainStep, dict(in_channels=4, hidden_channels=4, n_layers=1, dropout=0.5), (2, 4, 512)),
    # CM1.5c: 2.0.0's batch norm (eval: the running statistics), and no FNO skip at all.
    "fno2d_batch_norm": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, norm="batch_norm"), (2, 1, 16, 12)),
    "fno1d_pre_no_skip": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, norm="batch_norm", fno_skip=None, preactivation=True), (2, 1, 32)),
    # CM2.0d, main's block options (not in 2.0.0): the linear skip as a "same" convolution of
    # kernel k (an even k pads its extra cell on the high side), and group norm with G groups.
    "fno1d_conv_bias_k3": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, conv_bias_kernel=3), (2, 1, 32)),
    "fno1d_conv_bias_k4": (FNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, conv_bias_kernel=4), (2, 1, 32)),
    "fno2d_conv_bias_k4": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, conv_bias_kernel=4), (2, 1, 16, 12)),
    "fno3d_conv_bias_k2": (FNO, dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2, conv_bias_kernel=2), (2, 2, 8, 6, 5)),
    "fno3d_conv_bias_k3": (FNO, dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, n_layers=2, conv_bias_kernel=3), (2, 2, 8, 6, 5)),
    "fno2d_norm_groups": (FNO, dict(n_modes=(6, 4), in_channels=1, out_channels=1, hidden_channels=6, n_layers=2, norm="group_norm", norm_groups=3), (2, 1, 16, 12)),
    # CM2.2c: main's `UNO`. Its default MLP skip, soft gating, cannot be built once a layer changes
    # the width. No layer's kept modes fill its output's last axis (`fno3d_scaling`'s note).
    "uno1d": (UNO, dict(in_channels=1, out_channels=1, hidden_channels=4, n_layers=4, uno_out_channels=[4, 6, 6, 4], uno_n_modes=[[8], [6], [6], [8]], uno_scalings=[[1], [0.5], [1], [2]], channel_mlp_skip="linear"), (2, 1, 32)),
    "uno2d_skips": (UNO, dict(UNO_SMALL, in_channels=1, out_channels=1, hidden_channels=4, n_layers=5, uno_out_channels=[4, 6, 6, 4, 4], uno_n_modes=[[6, 4], [4, 4], [4, 4], [4, 4], [6, 4]], uno_scalings=[[1, 1], [0.5, 0.75], [1, 1], [1.5, 1], [1, 2]], horizontal_skips_map={2: 0, 4: 0, 3: 1}, norm="group_norm", norm_groups=2, domain_padding=[0.2, 0.1]), (2, 1, 15, 13)),
    "uno2d_pre": (UNO, dict(UNO_SMALL, in_channels=2, out_channels=3, hidden_channels=4, n_layers=4, uno_out_channels=[4, 5, 5, 4], uno_n_modes=[[6, 4]] * 4, uno_scalings=[[1, 1], [0.5, 0.5], [1, 1], [2, 2]], norm="instance_norm", preactivation=True, horizontal_skip="soft-gating", non_linearity=torch.tanh), (2, 2, 16, 14)),
    "uno3d": (UNO, dict(UNO_SMALL, in_channels=2, out_channels=1, hidden_channels=4, n_layers=3, uno_out_channels=[4, 4, 4], uno_n_modes=[[4, 4, 4]] * 3, uno_scalings=[[1, 1, 1], [0.5, 1, 0.75], [2, 1, 1.5]], norm="group_norm", norm_groups=2, domain_padding=[0.25, 0, 0.1], positional_embedding=None), (2, 2, 8, 6, 9)),
    # CM2.3b2: main's `LocalNO`. Its defaults (DISCO and differential layers on every layer,
    # periodic padding), small; then a layer of each off, unmixed derivatives, zero padding, a
    # group norm, a channel MLP, domain padding and an input off `default_in_shape`; a scaled
    # layer; and 1D and
    # 3D, differential layers only.
    "localno2d": (LocalNO, dict(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=4, default_in_shape=(16, 16), n_layers=2), (2, 1, 16, 16)),
    "localno2d_mixed": (LocalNO, dict(n_modes=(4, 4), in_channels=2, out_channels=1, hidden_channels=4, default_in_shape=(16, 16), n_layers=3, disco_layers=[True, False, True], diff_layers=[False, True, True], disco_kernel_shape=[3, 4], radius_cutoff=0.3, mix_derivatives=False, conv_padding_mode="zeros", norm="group_norm", norm_groups=2, use_channel_mlp=True, domain_padding=[0.1, 0.2]), (2, 2, 18, 20)),
    # A scaled layer, without domain padding: main's `LocalNO` hands its per-layer factors to
    # `DomainPadding` unconverted, which then fails on `round` of a list.
    "localno2d_scaled": (LocalNO, dict(n_modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=4, default_in_shape=(16, 16), n_layers=3, resolution_scaling_factor=[[1, 1], [0.5, 0.5], [2, 2]]), (2, 1, 16, 16)),
    "localno1d": (LocalNO, dict(n_modes=(8,), in_channels=1, out_channels=1, hidden_channels=4, default_in_shape=(32,), n_layers=2, disco_layers=False, conv_padding_mode="replicate"), (2, 1, 32)),
    "localno3d": (LocalNO, dict(n_modes=(4, 4, 4), in_channels=2, out_channels=1, hidden_channels=4, default_in_shape=(8, 6, 9), n_layers=2, disco_layers=False, fin_diff_kernel_size=5, norm="group_norm", norm_groups=2, positional_embedding=None), (2, 2, 8, 6, 9)),
    "grid_embedding2d": (GridEmbeddingND, dict(in_channels=3, dim=2, grid_boundaries=BOUNDARIES), (2, 3, 6, 5)),
    "sinusoidal_transformer": (SinusoidalEmbedding, dict(in_channels=3, num_frequencies=4), (2, 10, 3)),
    "sinusoidal_nerf": (SinusoidalEmbedding, dict(in_channels=3, num_frequencies=4, embedding_type="nerf"), (2, 10, 3)),
    "rotary2d": (Rotary2d, dict(dim=8), (2, 10, 18)),
    # CM1.8a: arm A's 2.0.0 side, the crate's default FNO, at a size within D8.
    "fno2d_crate": (CrateFNO, dict(modes=(4, 4), in_channels=1, out_channels=1, hidden_channels=8, n_layers=2), (2, 1, 32, 32)),
}
# Models with parameters whose 2.0.0 init is a constant (ones, zeros): those parameters (and
# only those) are redrawn from a seeded normal, so the fixture tests the map and not only the
# constant.
# CM1.5a's sweeps: the soft-gating and group-norm weights.
# CM1.5c's: the batch norm's weights, and its running statistics (buffers, redrawn apart).
BATCH_NORM = {"fno2d_batch_norm", "fno1d_pre_no_skip"}
SWEEPS = {"fno3d", "fno2d_instance_pre", "fno1d_group_skips", "fno2d_separable", "fno2d_odd_stabilizer", "fno1d_pre_no_mlp"} | BATCH_NORM
# CM1.5b's sweeps: padding, scaling, the output shape.
SWEEPS |= {n for n in CONFIGS if n.endswith(("_padding", "_scaling", "_output_shape"))}
# CM1.9b3's: the per-layer shapes, the dropout (the training step's MLP has no constant init).
SWEEPS |= {"fno2d_layer_shapes", "fno2d_dropout"}
# CM2.0d's: main's block options.
SWEEPS |= {n for n in CONFIGS if "_conv_bias_" in n} | {"fno2d_norm_groups"}
# CM2.0c's: the default FNO on odd extents, and main's Hermitian default on a resized output.
SWEEPS |= {"fno2d_odd_extent", "fno3d_scaling_hermitian"}
# CM2.2c's: the UNO.
SWEEPS |= {n for n in CONFIGS if n.startswith("uno")}
# And the LocalNO (CM2.3b2).
SWEEPS |= {n for n in CONFIGS if n.startswith("localno")}
REDRAW = {"soft_gating2d", "group_norm3d"} | {n for n in CONFIGS if n.startswith("fno_block")} | SWEEPS
# f32 only: the legacy layer computes its spectrum in `cfloat` and returns f32 (no bias to
# promote it), so an f64 reference would be f32-accurate, and torch refuses a norm with f64
# parameters on it.
F32_ONLY = {n for n in CONFIGS if n.startswith("fno_blocks")}
# And CM2.2b's blocks, as the sweeps below.
F32_ONLY |= {n for n in CONFIGS if n.startswith("fno_block_widths")}
# And the activations: D3 needs f32 parity, and an f64 test would need a binary of its own.
F32_ONLY.add("activations1d")
# And the sweeps: f32 parity is D3's test; the f64 defaults (`fno1d`, `fno2d`) record the f64 error.
F32_ONLY |= SWEEPS
# And the training step: its statistics are the test, not an f64 error.
TRAIN_STEP = {"channel_mlp_dropout1d"}
F32_ONLY |= TRAIN_STEP
# And arm A's model: its f32 parity is CM1.8a's proof, and the training runs in f32.
F32_ONLY.add("fno2d_crate")


def build(name, dtype):
    """The seeded model and input, in `dtype`, on the CPU.

    Both are drawn in f32 and cast: 2.0.0 creates its spectral weights as `cfloat` whatever
    the default dtype, so an f64 model exists only by casting. The f64 fixture thus has the
    f32 fixture's weights and input, and differs only in the precision of the forward.
    """
    cls, kwargs, shape = CONFIGS[name]
    torch.manual_seed(WEIGHT_SEED)
    model = cls(**kwargs).train(name in TRAIN_STEP)
    if name in REDRAW:
        with torch.no_grad():
            for p in model.parameters():
                # shortcut: "constant" is read from the values, so a 1-element parameter is
                # never redrawn; name the parameters if a constant scalar init appears. Complex
                # (spectral) weights are drawn at random, never constant.
                if not p.is_complex() and p.numel() > 1 and p.unique().numel() == 1:
                    p.copy_(torch.randn_like(p))
            if name in BATCH_NORM:
                # torch's initial statistics (mean 0, variance 1) would leave the map untested;
                # the variance kept positive.
                for k, b in model.named_buffers():
                    if k.endswith("running_mean"):
                        b.copy_(torch.randn_like(b))
                    elif k.endswith("running_var"):
                        b.copy_(torch.rand_like(b) + 0.5)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(INPUT_SEED))
    if dtype == torch.float64:
        for t in list(model.parameters()) + list(model.buffers()):
            t.data = t.data.to(torch.complex128 if t.is_complex() else torch.float64)
        x = x.double()
    return model, x


def arrays(model, x, dtype):
    """The fixture's arrays (complex as a trailing (real, imag) axis) and the complex names."""
    with torch.no_grad():
        y = model(x)
    out = {"input": x.numpy(), "output": y.numpy()}
    complex_names = []
    for k, v in model.state_dict().items():
        if not torch.is_tensor(v):
            continue  # `_metadata`: 2.0.0's init kwargs, recorded in the sidecar instead
        if not (v.is_floating_point() or v.is_complex()):
            continue  # batch norm's integer `num_batches_tracked`: not used in eval
        if v.is_complex():
            complex_names.append(k)
            v = torch.view_as_real(v)
        out[PREFIX + k] = v.detach().numpy()
    want = np.dtype(np.float32 if dtype == torch.float32 else np.float64)
    bad = {k: a.dtype for k, a in out.items() if a.dtype != want}
    assert not bad, f"arrays not in {want} (NpzFileReader reads f32/f64 only): {bad}"
    return out, complex_names


def reload_output(path, name, dtype, complex_names):
    """The output of a fresh model with the weights read back from `path`."""
    model, _ = build(name, dtype)
    for p in model.parameters():  # same seed, same weights: zero them so only the file's count
        p.data.zero_()
    with np.load(path) as f:
        state = {}
        for k in f.files:
            if not k.startswith(PREFIX):
                continue
            t = torch.from_numpy(f[k])
            key = k[len(PREFIX):]
            state[key] = torch.view_as_complex(t.contiguous()) if key in complex_names else t
        x = torch.from_numpy(f["input"])
    # 2.0.0's load_state_dict tolerates no `_metadata`; only `num_batches_tracked` is left out.
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.endswith("num_batches_tracked") for k in missing), (missing, unexpected)
    with torch.no_grad():
        return model(x).numpy()


def sidecar(name, dtype_name, model, x, complex_names):
    _, kwargs, _ = CONFIGS[name]
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    return {
        "config": name,
        "model": type(model).__name__,
        "kwargs": kwargs,
        "dtype": dtype_name,
        "weight_seed": WEIGHT_SEED,
        "input_seed": INPUT_SEED,
        "input_shape": list(x.shape),
        "n_params_real": n_params,
        "param_prefix": PREFIX,
        "complex_params": complex_names,
        "complex_layout": "trailing axis of 2: (real, imag), torch.view_as_real",
        "mode": "train (one seeded step: dropout on), torch.no_grad, CPU" if name in TRAIN_STEP else "eval, torch.no_grad, CPU",
        "versions": versions(),
        "platform": platform_name(),
    }


def fixtures_all():
    """Every configuration's fixture, in each of its dtypes."""
    for name in CONFIGS:
        for dtype_name, dtype in DTYPES.items():
            if dtype_name == "f64" and name in F32_ONLY:
                continue
            if f"{name}_{dtype_name}" in fixtures.FROZEN:
                print(f"{name}_{dtype_name}.npz: frozen at 2.0.0, skipped")
                continue
            model, x = build(name, dtype)
            data, complex_names = arrays(model, x, dtype)
            meta = sidecar(name, dtype_name, model, x, complex_names)
            assert meta["n_params_real"] <= MAX_PARAMS, f"{name}_{dtype_name}: P = {meta['n_params_real']}"
            yield f"{name}_{dtype_name}", data, meta


def round_trip(path, data, meta):
    """The reloaded output equals the written one, bit for bit."""
    y = reload_output(path, meta["config"], DTYPES[meta["dtype"]], meta["complex_params"])
    assert np.array_equal(y, data["output"]), f"{path.name}: reloaded output differs"
    print(f"{path.name}: P = {meta['n_params_real']}, round trip bit for bit")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    fixtures.main(fixtures_all(), after_write=round_trip)
