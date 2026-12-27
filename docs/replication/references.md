# Replication: reference notes (stochastic against deterministic second-order methods)

Notes for CP5.1 and hypothesis H12 (proposal §5.1): AdamW is stochastic and our full-batch
Gauss–Newton is deterministic, so is the Navier–Stokes stall what a deterministic method does at
this start? Read 2026-12-27 from the arXiv PDFs or the authors' copies. For each source only the
parts named here were read, not the whole paper. Anything not checked against a source is
marked **not verified**. Three kinds of statement are kept apart: what a source says (with its
key), what our runs show (with the results file or log), and **inference**, which is ours.

**In short.**
- GN-200 (CP5.4) answers H12 for Gauss–Newton at batch 200 as far as the runs go: over the 14 steps it
  shares with the full batch, noise changes nothing (seed 42). The full batch was not seen later, so the
  two stalls' lengths cannot be compared. No further stochastic arm is recommended (§6).
- One optional deterministic arm, AdamW on ten fixed samples, would give some evidence on the
  first-order side for under one GPU-hour and no code.
- Our own logs point at the damping (H10), not at noise. From step 5 to step 11 the step is
  gradient descent in all but cost, its length set by λ, and λ takes 13 steps to fall from 1 to
  0.005 (§4). §7 says what CP5.6 should measure.

| Key | Paper | Where | Version and part read |
|---|---|---|---|
| [Martens10] | Martens, "Deep learning via Hessian-free optimization" | ICML 2010 | author's copy; §4 |
| [Kiros13] | Kiros, "Training Neural Networks with Stochastic Hessian-Free Optimization" | 1301.3641 | v3; §4, §5 |
| [Byrd11] | Byrd, Chin, Neveitt, Nocedal, "On the Use of Stochastic Hessian Information in Optimization Methods for Machine Learning" | 10.1137/10079923X | preprint, 13 Jan 2011; Theorem 2.1, the experiments |
| [Byrd12] | Byrd, Chin, Nocedal, Wu, "Sample Size Selection in Optimization Methods for Machine Learning" | author's copy | preprint, 16 Jan 2012; §3 |
| [RM-I] | Roosta-Khorasani, Mahoney, "Sub-Sampled Newton Methods I: Globally Convergent Algorithms" | 1601.04737 | v3; §1, §2 |
| [RM-II] | the same, "Sub-Sampled Newton Methods II: Local Convergence Rates" | 1601.04738 | v3; the statements of results |
| [BBN] | Bollapragada, Byrd, Nocedal, "Exact and Inexact Subsampled Newton Methods for Optimization" | 1609.08502 | v1; the statements of results |
| [SGN] | Gargiani, Zanelli, Diehl, Hutter, "On the Promise of the Stochastic Generalized Gauss-Newton Method for Training DNNs" | 2006.02409 | v4; §2, §4 |
| [KFAC] | Martens, Grosse, "Optimizing Neural Networks with Kronecker-factored Approximate Curvature" | 1503.05671 | v7; §6.5, §13 |
| [SLM] | Bergou, Diouane, Kungurtsev, Royer, "A Stochastic Levenberg-Marquardt Method Using Random Models with Complexity Results" | 1807.02176 | v4; the algorithm and its assumptions |
| [EGN] | Korbit, Adeoye, Bemporad, Zanon, "Exact Gauss-Newton Optimization for Training Deep Neural Networks" | 2405.14402 | v2; the damping |
| [Buffelli] | Buffelli, McGowan, Xu, Cioba, Shiu, Hennequin et al., "Exact, Tractable Gauss-Newton Optimization in Deep Reversible Architectures Reveal Poor Generalization" | 2411.07979 | v2; §5 |
| [Abreu] | Abreu, Vyas et al., "The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton" | 2510.09378 | v2; the batch-size experiments |
| [Dauphin] | Dauphin et al., "Identifying and attacking the saddle point problem in high-dimensional non-convex optimization" | 1406.2572 | v1; §2–§4 |
| [Jin] | Jin, Ge, Netrapalli, Kakade, Jordan, "How to Escape Saddle Points Efficiently" | 1703.00887 | v1; the main theorem |
| [Daneshmand] | Daneshmand, Kohler, Lucchi, Hofmann, "Escaping Saddles with Stochastic Gradients" | 1803.05999 | v2; §1 and the main results |
| [Sato] | Sato, Tsutsui, Fujiwara, "Noise-induced degeneration in online learning" | 2008.10498 | v5; abstract, the conclusion |
| [Inoue] | Inoue, Park, Okada, "On-Line Learning Theory of Soft Committee Machines with Correlated Hidden Units – Steepest Gradient Descent and Natural Gradient Descent –" | cond-mat/0212006 | v1; the order-parameter dynamics (Fig. 2) |
| [Saxe] | Saxe, McClelland, Ganguli, "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks" | 1312.6120 | v3; the learning dynamics |
| [TS12] | Transtrum, Sethna, "Improvements to the Levenberg-Marquardt algorithm for nonlinear least-squares minimization" | 1201.5885 | v1; §1, §2.1 |
| [Madsen] | Madsen, Nielsen, Tingleff, "Methods for Non-Linear Least Squares Problems" | IMM lecture notes | 2nd ed., 2004; §2.4, §3.2 |
| [LH] | Loshchilov, Hutter, "Decoupled Weight Decay Regularization" | 1711.05101 | v3; §2 |
| [PETScML] | Zampini, Zerbinati, Turkiyyah, Keyes, the paper this objective replicates | 2403.12188 | v1; §4.1, §4.3, Fig. 8 |
| [Rathore] | Rathore et al., "Challenges in Training PINNs: A Loss Landscape Perspective" | 2402.01868 | v2; the comparison of first- and second-order methods |
| [Jnini] | Jnini, Vella, Zeinhofer, "Gauss-Newton Natural Gradient Descent for Physics-Informed Computational Fluid Dynamics" | 2402.10680 | v1; the algorithm and experiments |
| [Dangel] | Dangel, Müller, Zeinhofer, "Kronecker-Factored Approximate Curvature for Physics-Informed Neural Networks" | 2405.15603 | v3; §4, App. A |
| [Wang-SOAP] | Wang, Bhartari, Li, Perdikaris, "Gradient Alignment in Physics-informed Neural Networks: A Second-Order Optimization Perspective" | 2502.00604 | v2; the optimiser comparison |
| [Chen-PINO] | Chen, Cui, Chen, Wang, Ma, "On the Training of Physics-Informed Neural Operators for Solving Parametric Partial Differential Equations" | 2606.06164 | v1; the optimiser comparison |

SOAP and Shampoo, and SOAP on neural operators, are in `docs/optimisers/references.md`.

## 1. Sampling in second-order methods is there to save cost

- **Sub-sampled curvature, full or large gradient.** [Byrd11] takes the gradient on a large sample
  and the Hessian–vector products on a much smaller one (typically 5 % and 10 % of it), to make CG
  cheap; its convergence theorem assumes a uniformly convex objective. [Martens10] §4.3 does the
  same for neural networks: mini-batches for the curvature products only, the gradient on the
  entire dataset. It wants "relatively large mini-batches, the optimal size of which grows as the
  optimization progresses", because small ones lack curvature information.
- **How large the sample must be.** [RM-I] asks only that the sub-sampled Hessian stay positive
  definite, with a sample that grows with the condition number and as 1/ε² (Lemma 1); [RM-II] asks more,
  that it preserve the full Hessian's spectrum; [BBN] needs gradient and Hessian samples that grow for a
  superlinear rate. [RM-I]'s global results are for convex problems, [RM-II] is local, near a
  minimiser. None covers a flat, non-convex start.
- **Schedules start small.** [Byrd12] grows the sample when the gradient's variance is large
  against its norm. [KFAC] §13 grows the batch exponentially from 1,000 to the whole set. [RM-I]
  (Comment 3) suggests small samples with heavy regularisation early and large samples with
  light regularisation later, because a heavily regularised step is close to gradient descent.
- **Stochastic Levenberg–Marquardt.** [SLM] proves its complexity when the random models and
  function values are accurate with high enough probability, that is, when the noise is controlled.

**What this predicts for a full-batch method at a stall (inference).** The theory treats the sampled
method as an approximation of the full one, so it gives no reason for the full batch to stall longer, in steps,
than a well-sampled one. GN-200 did follow the full batch while both ran (§3). What can hold up either is that
G has no negative curvature to use (§2, [Dauphin]).

## 2. Does noise end a plateau?

**For noise.**
- [Jin]: gradient descent with occasional random perturbations leaves strict saddle points, at a
  cost almost independent of the dimension. The perturbation need not come from sampling.
- [Daneshmand]: the noise of stochastic gradients has a component along directions of negative
  curvature, and plain SGD escapes under that condition.

**Against noise as the explanation.**
- [Sato]: in a small perceptron, noise *creates* a strong plateau "which is not observed in
  deterministic gradient descent". One noise size minimises the escape time; stronger noise lengthens it.
- [Inoue]: in a two-layer network learning online, gradient descent has a long plateau and natural
  gradient descent almost none at a small enough learning rate. Both learn online; the curvature
  scaling makes the difference.
- [Saxe]: long plateaus followed by fast transitions appear, and end, in the deterministic
  dynamics of deep linear networks.
- [PETScML] §4.3, Fig. 8 (GreenLearning): "The reference solver shows a very long plateau before
  converging". The reference is AdamW, apparently full batch (no mini-batch is stated for this case, and full
  batch is the paper's default). In the figure the other solvers leave the top sooner, except LS, which "never
  escapes the initial plateau phase". So a first-order method can plateau too, here probably without noise.

**Undecided.** In [PETScML]'s two FNO cases the reference is stochastic and has no plateau, and the
full-batch solvers have one. That is H12's pattern, but the paper does not separate noise from the
method's order or from the number of updates per epoch.

**What a Gauss–Newton method lacks at a saddle.** [Dauphin] §4: methods that ignore negative
curvature "cannot escape saddle points", and the difference S between the Hessian and the Fisher
matrix (G, for a squared loss) can dominate near saddles with strong negative curvature. This is a
property of the matrix, not of the batch.

**Mini-batch against full-batch Gauss–Newton, measured.**
- [Buffelli] (exact Gauss–Newton, image classification): on 1,024 fixed images, full batch, it
  converges much faster than Adam and SGD; with mini-batches Adam reaches lower training and test loss.
- [Abreu] (language models): Gauss–Newton and SOAP are similar at smaller batches; the gain of
  Gauss–Newton appears at larger ones.
- [SGN]: useful curvature needs larger batches than SGD's; some of its experiments use 1,000.

[Abreu] and [SGN] find that Gauss–Newton gains from a larger batch; [Buffelli] that it does well on a
fixed set and saturates when the batch changes, at the same size of 1,024. None studies a stall at the
start.

**Neural operators and PINNs.** One web search and the papers above gave no study of stochastic
against deterministic Gauss–Newton on a neural operator besides [PETScML]. The nearest:
- [Rathore]: on PINNs, Adam followed by L-BFGS beats either alone, which supports the hybrid (H9).
  The authors' explanation, an intuition they do not test, is that Adam avoids saddles that would attract
  L-BFGS; they expect it of "(full-gradient) Adam", so not through noise.
- [Jnini]: Gauss–Newton on Navier–Stokes PINNs with a damping of at most 1e-5, five orders below our
  λ₀, and a line search.
- [Wang-SOAP], [Chen-PINO]: SOAP does better than Adam on several PDEs; for [Chen-PINO]'s
  physics-informed FNO, on Burgers and the wave equation but not on shallow water or the lid-driven
  cavity. Neither isolates noise.

## 3. What our runs already say

**GN-200 follows the full batch** (`results/CP5.4.md`, on the draft PR #337, not yet on `main`; seed
42 only, seeds 43–44 pending). Over the 14 steps both have, λ is the same, the step norm is
within 2.4 % and ρ within 1 %. GN-200 crosses 0.5 between steps 16 and 20. The full batch had not
crossed at its last step, the 14th (`results/CP4.4.md`).

**"AdamW has no stall" is partly the unit.** One AdamW epoch is 100 updates; one full-batch
Gauss–Newton epoch is one. AdamW's test metric is read once per epoch, so first after 100
updates (0.216–0.232, from 0.566). The only finer record is CP4.4c's probe
(`runs/2d_ns_profile/adamw_f32.run`: 100 training samples, 10 updates an epoch, 50 test samples, the
rate halved every epoch):

| updates | 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| learning rate of the last 10 | – | 1e-3 | 5e-4 | 2.5e-4 | 1.25e-4 | 6.25e-5 |
| test metric | 0.5673 | 0.5627 | 0.5514 | 0.5417 | 0.5349 | 0.5307 |

So AdamW, noise included, falls below 0.56 between 10 and 20 updates, about as many as GN-200's 10–15 steps
(0.5659, then 0.5022), and is still at 0.551 after 20, where GN-200 is at 0.194. The falling rate slows
this run, so it does not say where the baseline crosses 0.5, only that AdamW does not leave in a few
updates either. **Inference:** what AdamW has over Gauss–Newton is a hundred cheap updates per pass over
the data: a cost argument, not a noise argument. On the wall clock it is decisive: the first 100 updates
took 5–7 minutes, GN-200's 20 steps 21.2 h.

## 4. What the step logs say about the damping

From `gn_steps.csv` of CP4.4b's three Gauss–Newton runs and of GN-200. g is the gradient of Φ, s the
step, c = λ + μ; steps are counted from 1. If G did nothing, the step would be s = −g/c: gradient
descent, of length ‖g‖/c.

| Step (seed 42) | λ | ‖s‖ | ‖g‖/c | ‖s‖c/‖g‖ | \|ΔΦ\| / (‖g‖‖s‖) |
|---|---|---|---|---|---|
| 1 | 1 | 0.0041 | 0.0063 | 0.65 | 0.82 |
| 5 | 0.198 | 0.0070 | 0.0072 | 0.98 | 0.99 |
| 8 | 0.0585 | 0.0237 | 0.0237 | 0.998 | 1.01 |
| 11 | 0.0173 | 0.0910 | 0.0924 | 0.98 | 1.11 |
| 12 | 0.0116 | 0.164 | 0.173 | 0.95 | 1.26 |
| 13 | 0.0077 | 0.327 | 0.416 | 0.79 | 1.44 |
| 14 | 0.0051 | 0.593 | 1.283 | 0.46 | 1.00 |

1. **From step 5 to step 11 the step is gradient descent.** ‖s‖ is 98–99.9 % of ‖g‖/c in all
   four runs, with CG converged at every one of these solves. For (G + cI)s = −g that bounds G's curvature
   along the step by about 2 % of c, and the angle between s and −g by about 11°. So λ alone sets the
   length, and the method is second-order in cost only.
2. **The way out has negative curvature.** A step cannot lower Φ by more than ‖g‖‖s‖ unless the mean
   curvature along it is negative. In all four runs the last column is above 1 at steps 11, 12 and
   13: 1.07–1.12, 1.26–1.31 and 1.43–1.57. G is positive semi-definite, so the negative part is the S
   that G leaves out ([Dauphin]). This is also why ρ exceeds 1 there. It is consistent with leaving a saddle's
   neighbourhood, as is ‖g‖, which at seed 42 falls from 0.0063 to 0.0014 by step 7, then grows. Before
   step 11 the column is not above 1 at every seed, so nothing is shown about the start itself.
3. **Escape starts when λ comes down to the size of that curvature (inference).** For gradient
   descent of length 1/c along a curvature −h, the gradient grows by 1 + h/c a step. The logged
   growth into steps 12–14 gives h ≈ 0.003–0.010, about the size λ has by then (0.017–0.005). But h is not
   constant: at seed 42 it is 0.0003 into step 8 and 0.0026 into step 11. Either the curvature develops as the
   weights move, or the growing component is hidden in ‖g‖ early on; the logs cannot tell which.
4. **The schedule then fixes the length (inference).** From λ₀ = 1 at × 2/3 a step, λ needs
   ln 250 / ln 1.5 ≈ 13.6 steps to reach 0.004. Every step of the ramp was accepted with ρ above
   0.75, so λ fell as fast as the rule allows.

**Limits.** This is the ramp's share of the stall, not all of it. PETScML's LS-GN has no λ, its
steps 2–4 are 0.43–1.69 long, and it still stays at the top for 4 steps (`results/CP4.4.md`). So
removing the ramp may leave a stall of about that length. Point 3 treats the run as gradient descent
in one direction.

## 5. What the literature says about our damping rule

- Our rule (× 3/2 when ρ < 1/4, × 2/3 when ρ > 3/4) is [Martens10] §4.1's. The same section calls a
  fixed λ not viable, as the scale of the curvature changes during training: a risk for GN-fixed.
- **λ₀ should follow the matrix.** [Madsen] (3.14): µ₀ = τ · max diag(JᵀJ), with τ = 1e-6 near a
  solution, otherwise 1e-3 "or even τ = 1". We use λ₀ = 1 whatever G is. [KFAC] §6.5 says its
  starting λ and decay may depend on the application, and that a poor choice "could significantly slow
  down K-FAC". [Kiros13] §5.1 suspects its λ₀ is conservative
  on one data set (Reuters), because that problem is convex. The best Hessian-free runs in [Dangel] start from
  1e-4 to 500, depending on the problem and network.
- **Lower λ faster than it is raised.** [TS12] §2.1: ÷ 3 and × 2 for moderate problems, ÷ 5 and × 1.5
  for larger ones; no scheme wins everywhere. [Madsen] (2.21): × max(1/3, 1 − (2ρ − 1)³), so ÷ 3 at
  ρ ≥ 1. By §4's arithmetic, λ would reach 0.004 from 1 in about 5 steps at ÷ 3 and 3.4 at ÷ 5.
- **With small batches the rule must be softer.** [Kiros13] §4.2 finds Martens' factors too harsh in the
  stochastic setting (λ oscillates) and uses 99/100; [EGN] adopts its rule. A Gauss–Newton arm at a much
  smaller batch would therefore change two factors.
- **Truncated CG is damping too** ([Kiros13] §4.1), as the proposal's H10 row says of the cap of 20.
- **Weight decay (H8).** [LH] §2: L2 regularisation and decoupled decay differ for adaptive methods, as
  the proposal states. On the first-order side it does not matter here: CP5.5's Adam stays within 0.4 % of
  AdamW over the first 100 epochs and has no stall (draft PR #337; GN-μ0 not run).

## 6. Recommendation (for the author's sign-off, D19)

**R1. GN-200 is enough for H12 on Gauss–Newton; no further stochastic arm.** The verdict to record: sampling
noise at batch 200 changes nothing over the 14 steps seen of the full batch (seed 42; seeds 43–44 pending).
Whether it shortens the whole stall in steps stays open, because the full batch was never seen to leave; that
needs a longer full-batch run (about 3 h a step at step 14, rising to 10–20 h at GN-200's later CG counts), not another stochastic arm. Smaller batches are
untested. If a seed separates from the full batch within the 14 steps, reopen this.

| Arm considered | What it would test | Cost, one A100 (from `results/CP4.4.md`) | Why not |
|---|---|---|---|
| Gauss–Newton on one fixed batch of 200 (the H11 row's deterministic arm) | the batch's size against its noise, which GN-200 moves together | about 24 GPU-hours, as GN-200; no code (`N_TRAIN=200`) | over the shared steps GN-200 shows neither effect, so there is nothing to separate; and it is another problem |
| Full gradient, curvature on 200 samples (the H12 row's example) | whether noisy curvature matters | about 2,600–2,900 s a step at 13 CG iterations, against 11,100 s; needs code | at steps 5–11 the step hardly depends on G (§4), so the ramp stays. A cheaper Gauss–Newton, worth a task of its own, not an answer to H12 |
| Gauss–Newton at batch 20 | stronger noise | about 125 s a step at 4 CG iterations; no code | ρ is judged on the step's own batch, so the same ramp is expected; a softer λ rule would be a second factor (§5). The first to run if noise is still suspected |
| K-FAC or SOAP | another curvature | K-FAC: new code; SOAP exists (optimisers O3) | changes the method, not only the noise |

**R2. Optional: a deterministic AdamW, "AdamW-10".** GN-200 adds noise to Gauss–Newton; the other half of
H12 is a first-order method without noise. The baseline AdamW at `N_TRAIN=10` has a batch equal to its
whole training set, so every gradient is exact, with no code.
- *Run:* seed 42, `OPTIMIZER=adamw N_TRAIN=10 N_TEST=20 EPOCHS=500` (one update an epoch, the rate
  halved every 100).
- *Cost (estimate, not measured):* about 3 s an update and 2 s an evaluation, under one GPU-hour.
- *Read:* the **training** metric per update (`metrics.csv`'s row e, from 0, is the metric after e updates),
  since the test metric will show overfitting. Below 0.5 within 100 updates, the baseline's first epoch: a
  first-order method can leave this start without noise on ten samples, which is evidence against H12 but no
  verdict on the 1,000-sample problem, as ten are easier to fit. Still at the top at 100: noise or the size of the
  data set matters, and a larger fixed set is the next question.
- The clean version, full-batch AdamW on all 1,000 samples, costs about 295 s an update (8.2 h for 100)
  and needs gradient accumulation in the Adam path. Only if AdamW-10 is unclear.

R2 is low priority: §3 already gives a simpler reason for AdamW's advantage, and CP5.6 bears more
directly on the stall's cause.

## 7. What CP5.6 (H10) should measure

No new arm. Items 1 and 2 need no code, only `gn_steps.csv`.
1. **‖s‖(λ + μ)/‖g‖ per step**, for GN-fixed and LM-200. Near 1, the damping sets the step; well
   below 1, G does (or CG's cap).
2. **|ΔΦ| / (‖g‖‖s‖) per step.** Above 1 shows negative curvature along the step.
3. **The scale of G at the start.** `lanczos` at the *initial* weights as well as during and after the
   stall: λ_max(G) says how large λ₀ = 1 is on [Madsen]'s scale. The logged Ritz values cannot, being of the
   preconditioned, damped matrix. This asks that one of the three saved points be step 0.
4. **The two readings apart.** Judge the ramp on GN-fixed's first steps and the ceiling on its later loss. A
   fixed λ may fail later ([Martens10]) even if the ramp is the cause.
5. **Where CG's cap of 20 binds**, per arm: GN-200 took 48–100 iterations from step 17.

*Expected if §4 is right (inference):* GN-fixed leaves sooner than LM-200. Read it on the fall of Φ within a step,
`phi_before − phi_after`, since at five steps an epoch the test metric cannot resolve it and Φ itself moves with the
batch. A threshold must be fixed in the plan: at 1 % of Φ, GN-200 first passes at step 14 and LS-GN's 4 steps at the
top suggest about step 5 for GN-fixed. CP5.6 can support §4's reading more easily than refute it. An equally long
stall would refute it only with few rejected steps and CG not stopped by its cap of 20, and at a shift of about 1e-4
the cap will probably bind.

*The follow-up if it is right, not proposed now:* λ₀ on G's scale, or a faster decrease (÷ 3 or ÷ 5). Both are
fields of `GaussNewtonConfig` (`lambda_init`, `lambda_lower`), but no variable of the example sets either on its
own (CP5.3's `GN_LAMBDA_FIXED` pins λ₀, λ_min and λ_max together).

## 8. Not verified

- The search was short: a paper on noise and Gauss–Newton stalls in neural operators may exist.
- §4's negative curvature is the mean along each step; no Hessian eigenvalue was computed.
- That Fig. 8's reference in [PETScML] is full batch is read from the paper's default, not stated there.
