# CM2.2e The UNO's benchmark run

Main's UNO (`MODEL=uno`: `examples/models/plot_UNO_darcy.py` at `a6648ee`, CM2.2d's preset) and
the crate's FNO, trained one after the other on 2D Poisson at the Phase 5 baseline and scored by
`predict_poisson`. Plan `docs/operators/tasks/CM2.2e.md`; script `docs/operators/cm2_2e_runs.sh`.

- **Setting:** `train_poisson -- 0 129 64 42`: stage 129 (K = 64), learning grid s = 64, no cell
  padding, N = 1,000 train / 200 test, seed 42, 500 epochs, Adam (lr 1e-3, weight decay 1e-4),
  cosine to 1e-5, batch 20 (25,000 steps). One seed per model.
- **Machine:** the A100 VM, GPU 0 (NVIDIA A100 80GB PCIe, driver 610.57.04), cuda build
  (`--no-default-features --features cuda`, TF32 off), commit `2744b98`, 2026-12-19. CP4.4b ran
  on GPU 1 at the same time.
- **Runs:** `runs/2d_poisson_uno_benchmark/` (Mac; git-ignored):
  `poisson_fno_n129_s64_p0_1797686815`, `poisson_uno_n129_s64_1797689595`, `predict_*.log`,
  `cm2-2e.log`.

## The table

Errors on the test split (200 samples) as `predict_poisson` defines them (design §7, §13.3): error
1 is the reference solver's, the same for both (solver A's floor ≤ 1e-12 from n = 33, A against C
order 1.993–1.999; 2D Phase 1 T2, T3); error 2 the transfer-only floor ‖P R u − u‖ / ‖u‖; error 3
the coarse error on the learning grid; error 4 the fine-grid error on the CGL grid; error 5 the
boundary error (relative RMS on ∂Ω, and the max ratio). Mean [max] over the test samples.

| model | parameters | error 2 | error 3 | error 4 | error 5 (rel. RMS) | error 5 (max ratio) | boundary / error 4 | final train L² | final test L² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FNO | 2,368,001 | 2.455e-5 [9.498e-5] | 9.757e-3 [3.027e-2] | 9.761e-3 [3.027e-2] | 9.079e-5 [1.781e-4] | 7.468e-5 [2.031e-4] | 0.009 | 3.091e-3 | 9.757e-3 |
| UNO | 1,405,761 | 2.455e-5 [9.498e-5] | 4.658e-3 [1.550e-2] | 4.658e-3 [1.550e-2] | 9.820e-5 [1.848e-4] | 7.766e-5 [1.763e-4] | 0.021 | 3.667e-3 | 4.658e-3 |

| model | s/epoch (median, epochs 2–500) | min–max | epoch 1 | training time | inference time (test split) |
| --- | --- | --- | --- | --- | --- |
| FNO | 5.34 | 4.73–6.41 | 42.4 s | 2738 s | 0.27 s |
| UNO | 10.09 | 9.44–10.88 | 84.9 s | 5123 s | 0.44 s |

Both runs passed `predict_poisson`'s cross-checks (mean error 3 against the run's last `test_l2`).
Neither boundary ratio reaches 0.1, so for both the hard-constraint ablation is not warranted.
Peak GPU memory is not recorded on cuda (`costs.json`: "unavailable").

## Findings

- **Error.** The UNO's mean error 4 is 2.10× lower than the FNO's (4.66e-3 against 9.76e-3), with
  0.59× the parameters. It fits the training set slightly less closely (train L² 3.67e-3 against
  3.09e-3), so at this seed the gain is in generalisation: test over train L² is 1.27 for the UNO and 3.16 for
  the FNO. The worst test sample is the same for both (66).
- **Time.** The UNO takes 1.89× the FNO's time per epoch. Per wall-clock second the two are close (times
  below are cumulative sums of `epoch_time_s`, a few seconds under `costs.json`'s training time):
  test L² ≤ 2e-2 at 573 s (FNO, epoch 93) and 787 s (UNO, epoch 71); ≤ 1e-2 at 2348 s (FNO, epoch
  427) and 2523 s (UNO, epoch 245). The UNO passes the FNO's final 9.76e-3 at epoch 245, 2523 s,
  less than the FNO's 2738 s of training.
- **Error and solution size.** corr(ln error 4, ln ‖u‖) is −0.92 for the UNO and −0.68 for the
  FNO: the UNO's remaining relative error sits more on the samples with small solutions.
- **The FNO against earlier runs.** At this commit the FNO's error 4 (9.761e-3) matches CM1.8's
  arm A, crate, seed 42 (9.858e-3; Burn 0.23 pin, cuda), and lies just below Phase 5's seeds
  42–46 (1.041e-2 to 1.127e-2; seed 42 1.095e-2; Burn fork). Its 5.34 s per epoch matches the pin's
  measured cost (CM1.8 5.97 s, optimisers CO0.1 5.93 s), not Phase 5's 1.7 s on the fork
  (`docs/operators/results/cm1-8.md`, "Time per epoch"). So the FNO had to be rerun here for a
  like-for-like comparison of seconds per epoch.

## Limits

- One seed per model. Phase 5's spread over five FNO seeds at this setting is 8.6e-4 in error 4.
  The UNO's lead, 5.1e-3, is about six times that, but the UNO's own spread is not measured.
- The UNO's epoch time includes its 2D resizes' bicubic matrices, built on the host on every call
  (CM2.2f). How much of the 1.89× they account for is not measured here.
- CP4.4b's job on GPU 1 shared the host. The FNO's time per epoch is below CM1.8's 5.97 s, which
  suggests little contention, but it is not measured.
- Speed is reported, not gated (CM1.8's decision 2, `docs/operators/tasks/CM1.8.md`).
