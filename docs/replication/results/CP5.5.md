# CP5.5 The problem (H8): Adam's half

*Run 2026-12-23 to 2026-12-24, written 2026-12-25. Plan: `docs/replication/tasks/CP5.4.md`. One seed, 42.
GN-μ0 has not been run, so H8 has no verdict yet. The runtime figure (CP5.10) is still to be added.*

**Removing the weight decay changes nothing that matters here.** Adam (AdamW at `WEIGHT_DECAY=0`, D15 (a))
has no stall and follows AdamW's curve at the same seed to within 0.4 % for 100 epochs.

CP4.4b's AdamW with the decay at 0 instead of 1e-4, and nothing else changed (`train_cfg.json`). Run by the
orchestrator on the VM (A100 80GB PCIe, GPU 0, cuda, f32) through `docs/replication/p5_runs.sh` at commit
`8c1cc28`; status `ok`, peak 30,448 MiB. Files on the Mac: `~/Code/sciml-rs/runs/2d_ns_stall_causes/`.

## Beside AdamW

| Epoch | Adam 42 | AdamW 42 | AdamW 43 | AdamW 44 |
|---|---|---|---|---|
| 1 | 0.2316 | 0.2316 | 0.2279 | 0.2163 |
| 10 | 0.0638 | 0.0638 | 0.0655 | 0.0608 |
| 25 | 0.0435 | 0.0435 | 0.0404 | 0.0432 |
| 50 | 0.0318 | 0.0318 | 0.0305 | 0.0307 |
| 100 | 0.0256 | 0.0256 | 0.0223 | 0.0222 |
| 150 | 0.0217 | 0.0217 | 0.0194 | 0.0194 |
| 200 | 0.0205 | 0.0196 | 0.0192 | 0.0190 |
| 241 | 0.0189 | 0.0189 | 0.0173 | 0.0177 |

- **The plateau (D5).** None in any of the four runs: each is below 0.5 after its first epoch.
- **Against the same seed.** Adam / AdamW-42 is 0.997–1.004 over epochs 1–100. The first difference above 1 % is at
  epoch 169. Over epochs 101–241 the ratio is 0.95–1.11, with a median of 1.000 and one epoch
  more than 5 % away; over 201–241 it is 0.99–1.01. AdamW's seeds 43 and 44 are 0.82–1.16 times seed 42.
- **Against the three seeds' range.** Adam is outside it at 59 of 241 epochs, 57 of them above. AdamW-42 is itself
  the highest of the three at 215 epochs, so the smallest rise above it counts; Adam is more than 1 % above the
  range at 11.
- **The later differences have no known cause.** They could be the decay, or f32 rounding growing over
  thousands of steps. Only a repeat of AdamW-42 would tell, and they are smaller than a change of seed.

This is what the proposal expected (§5.1): at decay 1e-4 and a rate of at most 1e-3, a step decays the weights by at
most 1e-7 of themselves.

## H8 so far

Adam and AdamW agree, so the decay is not why the first-order runs avoid the stall. Whether the
regulariser *causes* Gauss–Newton's is the other half: GN-μ0, the baseline at μ = 0
(`RUNS='gnmu0:42'` of `p5_runs.sh`), at the author's go.

By D21, Adam's seeds 43–44 are not called for: its stall (none) does not differ from the baseline's.

## On the four axes

| run | plateau steps | plateau s | best test | final test | epochs | steps | oracle calls | passes (fwd / bwd) | time (s) | peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Adam-42 | 100 | 431.9 | 1.887e-2 | 1.888e-2 | 241 | 24100 | 482 | 24100 / 24100 | 86663.3 | unavailable |
| AdamW-42 | 100 | 425.4 | 1.852e-2 | 1.878e-2 | 274 | 27400 | 548 | 27400 / 27400 | 86529.4 | unavailable |
| AdamW-43 | 100 | 320.4 | 1.708e-2 | 1.708e-2 | 265 | 26500 | 530 | 26500 / 26500 | 86706.3 | unavailable |
| AdamW-44 | 100 | 421.2 | 1.736e-2 | 1.736e-2 | 270 | 27000 | 540 | 27000 / 27000 | 86795.6 | unavailable |
| PETScML-REF | 100 | 44.7 | 2.838e-2 | 2.838e-2 | 50 | 5000 | 150 | 10002 / 5001 | 2191.6 | 24014 MiB |

100 steps is one epoch, the resolution of the plateau statistic, so 100 means no stall. The counts include the epoch that crosses 24 h;
240 of Adam's end within it, the last at 0.0189.

**Wall clock.** Adam's epochs have a median of 342 s against AdamW's 315–317 s, so it ran 241 against 265–274.
The decay cannot be told apart from the machine here: the GPUs share a host, the other one was running GN-200, and the build is a later
one. Compare the two by epochs.

The figures (`adam_test.png`, `adam_loss.png`) are not committed; they are in the run folder's `plots/`.
The AdamW runs are read from copies with `costs.json`'s step counts corrected, as in `results/CP4.4.md` (its
command makes them, in `$C`).

```sh
P=~/Code/sciml-rs/runs/2d_ns_stall_causes
R=~/Code/sciml-rs/runs/2d_ns_petscml_four_solvers/runs-cp4-2
cargo run --release --example replication_plots -- target/p5/adam.md \
  Adam-42=$P/adam_42_navier_stokes_fno_adamw_1798026073 \
  AdamW-42=$C/navier_stokes_fno_adamw_1797694808 \
  AdamW-43=$C/navier_stokes_fno_seed43_adamw_1797781376 \
  AdamW-44=$C/navier_stokes_fno_seed44_adamw_1797868118 \
  PETScML-REF=$R/navier_stokes_petscml_ref_seed42_1796837303
```
