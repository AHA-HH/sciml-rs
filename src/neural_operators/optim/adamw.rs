//! `neuraloperator` 2.0.0's `AdamW` (`neuralop/training/adamw.py`), as Burn's per-parameter
//! [`Optimizer`] (library CM1.7a), with its GaLore options (CM1.7b).
//!
//! For a parameter θ with gradient g at step t (from 1), in 2.0.0's order:
//!
//! - m ← β₁ m + (1 − β₁) g, v ← β₂ v + (1 − β₂) g²;
//! - θ ← θ − s · m / (√v + ε), with s = lr · √(1 − β₂ᵗ) / (1 − β₁ᵗ), or s = lr without
//!   `correct_bias`;
//! - then, when the weight decay is positive, θ ← θ − lr · weight_decay · θ, on the updated
//!   θ.
//!
//! Burn's `AdamWConfig` differs in all three places that matter here: it adds ε to the
//! bias-corrected √v̂, decays the weights before the update, and always corrects the bias.
//!
//! A complex weight is two real parameters in this crate (`weights_re`, `weights_im`), each
//! with its own second moment: 2.0.0's `AdamW` on `torch.view_as_real` of the weight. 2.0.0
//! on the complex weight shares |g|² between the two parts.
//!
//! GaLore (CM1.7b): a parameter whose Burn path contains one of `galore.params` has its
//! gradient projected by a [`TensorGaLoreProjector`] at the step count (0 first), Adam's
//! moments kept in the low-rank space, and the normalised step m / (√v + ε) projected back
//! (times `galore.scale`) before the update and the decay, as 2.0.0. The projector's factors
//! are computed from the first gradient and kept (2.0.0 never recomputes them;
//! `galore.refresh` opts into GaLore's refresh every `galore.update_proj_gap` steps, and with
//! `galore.warm_restart` and `galore.tucker_n_iter_max` into main's, library CM2.0e). A
//! complex weight's parts each get their own real projector, where 2.0.0 projects the complex
//! weight as one complex tensor.

use burn::{
    config::Config,
    module::ParamGroup,
    optim::{LearningRate, ModuleOptimizer, Optimizer, RecordState, StateSink, StateSource},
    prelude::*,
    store::burn_pack::Scalar,
};

use super::{
    bias_corrections, ema,
    galore::{GaLoreRank, TensorGaLoreConfig, TensorGaLoreProjector},
};

/// 2.0.0's `AdamW` hyperparameters, at its defaults. The learning rate is not here: Burn
/// passes it to every step (the trainer's schedule).
#[derive(Config, Debug)]
pub struct NeuralopAdamWConfig {
    /// β₁ (first moment).
    #[config(default = 0.9)]
    pub beta_1: f64,
    /// β₂ (second moment).
    #[config(default = 0.999)]
    pub beta_2: f64,
    /// Added to the uncorrected √v.
    #[config(default = 1e-6)]
    pub epsilon: f64,
    /// Decoupled weight decay: θ ← θ − lr · weight_decay · θ after each update; 0 for none.
    #[config(default = 0.0)]
    pub weight_decay: f64,
    /// Scale the step by √(1 − β₂ᵗ) / (1 − β₁ᵗ).
    #[config(default = true)]
    pub correct_bias: bool,
    /// 2.0.0's GaLore options (CM1.7b); `None` (the default, 2.0.0's `galore_params=None`),
    /// no GaLore. An `Option` so a config saved before CM1.7b, without the field, still
    /// loads.
    pub galore: Option<AdamWGaLoreConfig>,
}

/// 2.0.0's `AdamW` GaLore options, at its defaults (`galore_` prefix dropped). Flat, as
/// 2.0.0's arguments, rather than a nested [`TensorGaLoreConfig`]: `AdamW`'s gap default is
/// 50, the projector's 200, and run configs keep 2.0.0's names.
#[derive(Config, Debug)]
pub struct AdamWGaLoreConfig {
    /// 2.0.0's `galore_params`, by name: a parameter whose Burn path (e.g.
    /// `fourier_layers.0.spectral.weights_re.0`) contains any of these strings is optimised
    /// with GaLore. Empty, [`NeuralopAdamWConfig::init`] adds no GaLore group, while
    /// [`NeuralopAdamWConfig::build_galore`]'s optimiser (stepped by hand) projects every
    /// parameter it is given.
    pub params: Vec<String>,
    /// The Tucker rank of a GaLore parameter's projected gradient (2.0.0's default 1.0).
    #[config(default = "GaLoreRank::Fraction(1.0)")]
    pub rank: GaLoreRank,
    /// The projector's `update_proj_gap` (2.0.0's `AdamW` default 50; see
    /// [`TensorGaLoreConfig`]).
    #[config(default = 50)]
    pub update_proj_gap: usize,
    /// The factor on the projected-back step (2.0.0's default 1.0).
    #[config(default = 1.0)]
    pub scale: f64,
    /// Recompute the projector's factors every `update_proj_gap` steps (GaLore's schedule;
    /// [`TensorGaLoreConfig::refresh`]); off (the default), 2.0.0's: once.
    #[config(default = false)]
    pub refresh: bool,
    /// Start each refresh from the previous factors ([`TensorGaLoreConfig::warm_restart`]):
    /// main's default, `Some(true)` here; `None` (the default), off. An `Option`, as
    /// `tucker_n_iter_max`, so a config saved before CM2.0e still loads.
    pub warm_restart: Option<bool>,
    /// The sweeps a computation of the factors may take
    /// ([`TensorGaLoreConfig::tucker_n_iter_max`]): main's `AdamW` fixes 10; `None` (the
    /// default), 2.0.0's 100.
    pub tucker_n_iter_max: Option<usize>,
}

impl NeuralopAdamWConfig {
    /// The bare [`NeuralopAdamW`], for [`ModuleOptimizer::with_group`] or a step by hand;
    /// [`init`](Self::init) is the whole-module optimiser.
    ///
    /// # Panics
    /// If a β is outside [0, 1), or ε or the weight decay is negative (2.0.0 checks the
    /// first two).
    pub fn build(&self) -> NeuralopAdamW {
        for (name, b) in [("beta_1", self.beta_1), ("beta_2", self.beta_2)] {
            assert!(
                (0.0..1.0).contains(&b),
                "NeuralopAdamWConfig: {name} {b} not in [0, 1)"
            );
        }
        assert!(
            self.epsilon >= 0.0 && self.weight_decay >= 0.0,
            "NeuralopAdamWConfig: epsilon and weight_decay must be non-negative"
        );
        // `galore` is the optimiser's own field, set by `build_galore` only
        NeuralopAdamW {
            config: NeuralopAdamWConfig {
                galore: None,
                ..self.clone()
            },
            galore: None,
        }
    }

    /// As [`build`](Self::build), projecting every parameter it steps with GaLore: the
    /// optimiser of the `galore.params` group, or of a parameter stepped by hand.
    ///
    /// # Panics
    /// As [`build`](Self::build), if `galore` is `None`, if its `update_proj_gap` is 0, or
    /// if its `warm_restart` is on without `refresh`.
    pub fn build_galore(&self) -> NeuralopAdamW {
        let g = self
            .galore
            .as_ref()
            .expect("NeuralopAdamWConfig: build_galore needs the galore options");
        let galore = TensorGaLoreConfig::new(g.rank.clone())
            .with_update_proj_gap(g.update_proj_gap)
            .with_scale(g.scale)
            .with_refresh(g.refresh)
            .with_warm_restart(g.warm_restart)
            .with_tucker_n_iter_max(g.tucker_n_iter_max);
        galore.validate();
        NeuralopAdamW {
            galore: Some(galore),
            ..self.build()
        }
    }

    /// The whole-module optimiser: [`build`](Self::build)'s for every parameter, and
    /// [`build_galore`](Self::build_galore)'s for those `galore.params` names, if any.
    ///
    /// # Panics
    /// As [`build_galore`](Self::build_galore).
    pub fn init(&self) -> ModuleOptimizer {
        let all = ModuleOptimizer::from(self.build());
        match &self.galore {
            Some(g) if !g.params.is_empty() => {
                let group = ParamGroup::from_any_predicates(g.params.clone());
                all.with_group(group, self.build_galore(), None)
            }
            _ => all,
        }
    }
}

/// 2.0.0's `AdamW` (see the [module documentation](self)).
#[derive(Clone, Debug)]
pub struct NeuralopAdamW {
    config: NeuralopAdamWConfig,
    /// The projector's settings when this optimiser applies GaLore.
    galore: Option<TensorGaLoreConfig>,
}

/// The state of one parameter of rank D.
#[derive(Clone, Debug)]
pub struct NeuralopAdamWState<const D: usize> {
    /// Steps taken, t.
    pub step: usize,
    /// The first moment m, the parameter's shape (with GaLore, the projected gradient's:
    /// the Tucker ranks).
    pub exp_avg: Tensor<D>,
    /// The second moment v, `exp_avg`'s shape.
    pub exp_avg_sq: Tensor<D>,
    /// With GaLore, the projector's factors Fₖ (`[I_k, r_k]` each); `None` without.
    pub factors: Option<[Tensor<2>; D]>,
}

impl Optimizer for NeuralopAdamW {
    type State<const D: usize> = NeuralopAdamWState<D>;

    /// One step for `tensor` with gradient `grad`, both of any shape; no state is a first
    /// step from zero moments.
    ///
    /// # Panics
    /// Past `i32::MAX` steps (the bias correction's exponent). With GaLore, as
    /// `tucker_factors` (a rank above a mode's size), and when GaLore was added to a resumed
    /// run: on the moments' shape with `refresh`, and without it as
    /// [`TensorGaLoreProjector::project`], at a step that is not a multiple of
    /// `update_proj_gap`. A state with factors stepped without GaLore fails on the moments'
    /// shape.
    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let c = &self.config;
        let (step, moments, factors) = match state {
            Some(s) => (s.step, Some((s.exp_avg, s.exp_avg_sq)), s.factors),
            None => (0, None, None),
        };
        let mut projector: Option<TensorGaLoreProjector<D>> =
            self.galore.as_ref().map(|g| g.init_with(factors));
        let grad = match projector.as_mut() {
            Some(p) => p.project(grad, step),
            None => grad,
        };
        let (exp_avg, exp_avg_sq) =
            moments.unwrap_or_else(|| (grad.zeros_like(), grad.zeros_like()));
        let step = step + 1;
        let exp_avg = ema(exp_avg, grad.clone(), c.beta_1);
        let exp_avg_sq = exp_avg_sq
            .mul_scalar(c.beta_2)
            .add(grad.clone().mul_scalar(1.0 - c.beta_2).mul(grad));
        let denom = exp_avg_sq.clone().sqrt().add_scalar(c.epsilon);
        let mut step_size = lr;
        if c.correct_bias {
            // (lr · √(1 − β₂ᵗ)) / (1 − β₁ᵗ), left to right as 2.0.0 (and SOAP) round it
            let (c1, c2) = bias_corrections(c.beta_1, c.beta_2, step);
            step_size = step_size * c2 / c1;
        }
        let mut direction = exp_avg.clone().div(denom);
        if let Some(p) = &projector {
            direction = p.project_back(direction);
        }
        let mut tensor = tensor.sub(direction.mul_scalar(step_size));
        if c.weight_decay > 0.0 {
            // θ + (−lr·wd)·θ, as torch's `p.add_(p, alpha=-lr*wd)` rounds, not θ·(1 − lr·wd)
            tensor = tensor.clone().add(tensor.mul_scalar(-lr * c.weight_decay));
        }
        let state = NeuralopAdamWState {
            step,
            exp_avg,
            exp_avg_sq,
            factors: projector.and_then(TensorGaLoreProjector::into_factors),
        };
        (tensor, Some(state))
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        NeuralopAdamWState {
            step: state.step,
            exp_avg: state.exp_avg.to_device(device),
            exp_avg_sq: state.exp_avg_sq.to_device(device),
            factors: state.factors.map(|f| f.map(|f| f.to_device(device))),
        }
    }
}

/// By hand: Burn's derive works only inside `burn-optim` (as `SoapState`'s).
impl<const D: usize> RecordState for NeuralopAdamWState<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        out.push_scalar(prefix, "step", Scalar::from(self.step));
        out.push_tensor(prefix, "exp_avg", self.exp_avg.clone().into_data());
        out.push_tensor(prefix, "exp_avg_sq", self.exp_avg_sq.clone().into_data());
        for (k, f) in self.factors.iter().flatten().enumerate() {
            out.push_tensor(prefix, &format!("factor.{k}"), f.clone().into_data());
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        // all D factors (GaLore) or none; a partial set is a corrupt record, and `None` drops
        // the parameter's state as Burn does for any missing leaf
        let factors: Vec<Tensor<2>> = (0..D)
            .map_while(|k| src.take_tensor(prefix, &format!("factor.{k}")))
            .map(|d| Tensor::from_data(d, device))
            .collect();
        let factors = match factors.len() {
            0 => None,
            _ => Some(<[Tensor<2>; D]>::try_from(factors).ok()?),
        };
        Some(Self {
            step: usize::try_from(src.take_scalar(prefix, "step")?).ok()?,
            exp_avg: Tensor::from_data(src.take_tensor(prefix, "exp_avg")?, device),
            exp_avg_sq: Tensor::from_data(src.take_tensor(prefix, "exp_avg_sq")?, device),
            factors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(values: &[f32]) -> Tensor<1> {
        Tensor::from_floats(values, &Device::default())
    }

    fn host(t: Tensor<1>) -> Vec<f32> {
        t.into_data().try_to_vec().unwrap()
    }

    /// From zero moments m = (1 − β₁)g and v = (1 − β₂)g², so the corrected first step is
    /// lr · g / (|g| + ε / √(1 − β₂)), before the decay on the updated weights.
    #[test]
    fn first_step_is_the_closed_form() {
        let (lr, wd) = (0.1, 0.5);
        let c = NeuralopAdamWConfig::new().with_weight_decay(wd);
        let (theta, g) = ([1.0_f32, -2.0, 0.5], [0.3_f32, -1e-6, 2.0]);
        let (out, state) = c.build().step(lr, tensor(&theta), tensor(&g), None);
        assert_eq!(state.unwrap().step, 1);
        let eps = c.epsilon / (1.0 - c.beta_2).sqrt();
        for ((o, t), g) in host(out).iter().zip(theta).zip(g) {
            let (t, g) = (f64::from(t), f64::from(g));
            let updated = t - lr * g / (g.abs() + eps);
            let want = updated * (1.0 - lr * wd);
            assert!(
                (f64::from(*o) - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{o} vs {want}"
            );
        }
    }

    /// Without `correct_bias` the first step is lr · m / (√v + ε), m and v uncorrected.
    #[test]
    fn first_step_without_bias_correction() {
        let c = NeuralopAdamWConfig::new().with_correct_bias(false);
        let (out, _) = c.build().step(0.1, tensor(&[0.0]), tensor(&[2.0]), None);
        let (m, v) = (0.1 * 2.0, 0.001 * 4.0_f64);
        let want = -0.1 * m / (v.sqrt() + c.epsilon);
        assert!((f64::from(host(out)[0]) - want).abs() <= 1e-6, "{want}");
    }

    /// A state written and read back continues the run bit for bit.
    #[test]
    fn record_state_round_trip_continues_identically() {
        let adamw = NeuralopAdamWConfig::new().with_weight_decay(0.1).build();
        let device = Device::default();
        let (theta, s1) = adamw.step(0.01, tensor(&[1.0, 2.0]), tensor(&[0.5, -0.25]), None);
        let s1 = s1.unwrap();
        let mut sink = StateSink::default();
        s1.state_flatten("p", &mut sink);
        let mut src = StateSource::new(sink.scalars.into_iter().collect());
        for (name, data) in sink.tensors {
            src.insert_tensor(name, data);
        }
        let back = NeuralopAdamWState::<1>::state_unflatten("p", &mut src, &device).unwrap();
        let g = tensor(&[0.125, 0.75]);
        let (a, _) = adamw.step(0.01, theta.clone(), g.clone(), Some(s1));
        let (b, _) = adamw.step(0.01, theta, g, Some(back));
        assert_eq!(host(a), host(b));
    }

    // --- CM1.7b: GaLore ---

    use burn::module::{Module, Param};
    use burn::optim::GradientsParams;

    /// Deterministic values: no RNG (Burn's lazy init draws from Flex's shared RNG).
    fn wave<const D: usize>(shape: [usize; D], phase: f64, device: &Device) -> Tensor<D> {
        let n = shape.iter().product::<usize>();
        let values: Vec<f32> = (0..n)
            .map(|i| (0.5 * (i as f64 * 0.73 + phase).sin()) as f32)
            .collect();
        Tensor::from_data(TensorData::new(values, shape), device)
    }

    /// Two weights, `a` and `b`, by `Param::from_tensor` (no lazy init).
    #[derive(Module, Debug)]
    struct Pair {
        a: Param<Tensor<2>>,
        b: Param<Tensor<3>>,
    }

    impl Pair {
        fn new(device: &Device) -> Self {
            Self {
                a: Param::from_tensor(wave([6, 5], 0.1, device)),
                b: Param::from_tensor(wave([4, 3, 5], 0.7, device)),
            }
        }

        /// Σ sin(a ⊙ w) + Σ b² ⊙ w': generic, full-rank gradients.
        fn loss(&self) -> Tensor<1> {
            let device = self.a.val().device();
            let (a, b) = (self.a.val(), self.b.val());
            let wa = wave([6, 5], 1.3, &device).add_scalar(1.0);
            let wb = wave([4, 3, 5], 2.1, &device);
            (a.mul(wa).sin().sum() + b.clone().mul(b).mul(wb).sum()).reshape([1])
        }
    }

    fn train(optim: &mut ModuleOptimizer, mut model: Pair, steps: usize) -> Pair {
        for _ in 0..steps {
            let grads = GradientsParams::from_grads(model.loss().backward(), &model);
            model = optim.step(1e-2, model, grads);
        }
        model
    }

    fn bits<const D: usize>(p: &Param<Tensor<D>>) -> Vec<u32> {
        let v: Vec<f32> = p.val().inner().into_data().try_to_vec().unwrap();
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn galore_config() -> NeuralopAdamWConfig {
        let galore = AdamWGaLoreConfig::new(vec!["a".into()]).with_rank(GaLoreRank::Uniform(2));
        NeuralopAdamWConfig::new()
            .with_weight_decay(0.1)
            .with_galore(Some(galore))
    }

    /// `galore.params` selects by path: `a` is projected, and `b` steps exactly as without
    /// GaLore (bit for bit), while `a` does not.
    #[test]
    fn galore_params_select_by_path() {
        let device = Device::default().autodiff();
        let with = train(&mut galore_config().init(), Pair::new(&device), 3);
        let plain_config = galore_config().with_galore(None);
        let without = train(&mut plain_config.init(), Pair::new(&device), 3);
        assert_eq!(bits(&with.b), bits(&without.b));
        assert_ne!(bits(&with.a), bits(&without.a));
    }

    /// The factors are kept (2.0.0) unless `refresh`, which recomputes them at every multiple
    /// of `update_proj_gap`.
    #[test]
    fn galore_refresh_recomputes_factors_at_the_gap() {
        let device = Device::default();
        let run = |refresh: bool| {
            let galore = AdamWGaLoreConfig::new(vec![])
                .with_rank(GaLoreRank::Uniform(2))
                .with_update_proj_gap(2)
                .with_refresh(refresh);
            let adamw = NeuralopAdamWConfig::new()
                .with_galore(Some(galore))
                .build_galore();
            let (mut theta, mut state) = (wave([6, 5], 0.1, &device), None);
            let mut factors = Vec::new();
            for i in 0..3 {
                let grad = wave([6, 5], 1.0 + i as f64, &device);
                (theta, state) = adamw.step(1e-2, theta, grad, state);
                let f = state.as_ref().unwrap().factors.clone().unwrap();
                factors.push(f.map(|f| f.into_data().try_to_vec::<f32>().unwrap()));
            }
            factors
        };
        let kept = run(false);
        assert!(kept[1] == kept[0] && kept[2] == kept[0]);
        let refreshed = run(true);
        assert!(
            refreshed[1] == refreshed[0],
            "step 1 is not a multiple of the gap"
        );
        assert!(refreshed[2] != refreshed[0], "step 2 should refresh");
    }

    /// Three steps, the optimiser saved to bytes and reloaded, three more: the same weights
    /// bit for bit as without the reload, the factors carried in the record.
    #[test]
    fn galore_record_round_trip() {
        let device = Device::default().autodiff();
        let mut optim = galore_config().init();
        let model = train(&mut optim, Pair::new(&device), 3);
        let mut reloaded = galore_config()
            .init()
            .from_bytes(optim.into_bytes().unwrap())
            .unwrap();
        let twin = train(&mut reloaded, model.clone(), 3);
        let model = train(&mut optim, model, 3);
        assert_eq!(bits(&model.a), bits(&twin.a));
        assert_eq!(bits(&model.b), bits(&twin.b));
    }

    /// A CM1.7a config (no GaLore fields) loads with GaLore off.
    #[test]
    fn cm1_7a_config_loads_without_galore() {
        let json = r#"{"beta_1":0.9,"beta_2":0.999,"epsilon":1e-6,"weight_decay":0.1,"correct_bias":true}"#;
        let c = NeuralopAdamWConfig::load_binary(json.as_bytes()).unwrap();
        assert!(c.galore.is_none());
        assert_eq!(c.weight_decay, 0.1);
    }

    /// A GaLore config saved before CM2.0e loads with 2.0.0's behaviour: no warm start,
    /// tensorly's sweep limit.
    #[test]
    fn cm1_7b_galore_config_loads() {
        let json = r#"{"params":["weights"],"rank":{"Uniform":2},"update_proj_gap":50,"scale":1.0,"refresh":true}"#;
        let c = AdamWGaLoreConfig::load_binary(json.as_bytes()).unwrap();
        assert!(c.refresh);
        assert_eq!((c.warm_restart, c.tucker_n_iter_max), (None, None));
    }

    /// The GaLore options are checked when the optimiser is built, not at the first step.
    #[test]
    #[should_panic(expected = "warm_restart needs refresh")]
    fn galore_warm_restart_without_refresh_is_rejected_at_build() {
        let galore = AdamWGaLoreConfig::new(vec!["a".into()]).with_warm_restart(Some(true));
        NeuralopAdamWConfig::new().with_galore(Some(galore)).init();
    }

    /// One GaLore step is project (step 0) → Adam on the projected gradient → project_back →
    /// update → decay, composed by hand from the projector, bit for bit.
    #[test]
    fn galore_step_is_project_adam_project_back() {
        let device = Device::default();
        let (lr, wd) = (1e-2, 0.1);
        let galore = AdamWGaLoreConfig::new(vec![])
            .with_rank(GaLoreRank::Uniform(2))
            .with_scale(0.5);
        let c = NeuralopAdamWConfig::new()
            .with_weight_decay(wd)
            .with_galore(Some(galore));
        let (theta, g) = (wave([6, 5], 0.1, &device), wave([6, 5], 1.0, &device));
        let (out, state) = c.build_galore().step(lr, theta.clone(), g.clone(), None);

        let mut p = TensorGaLoreConfig::new(GaLoreRank::Uniform(2))
            .with_update_proj_gap(50)
            .with_scale(0.5)
            .init::<2, Tensor<2>>();
        let low = p.project(g, 0);
        let m = ema(low.zeros_like(), low.clone(), c.beta_1);
        let v = low
            .zeros_like()
            .mul_scalar(c.beta_2)
            .add(low.clone().mul_scalar(1.0 - c.beta_2).mul(low));
        let (c1, c2) = bias_corrections(c.beta_1, c.beta_2, 1);
        let direction = p.project_back(m.div(v.sqrt().add_scalar(c.epsilon)));
        let updated = theta.sub(direction.mul_scalar(lr * c2 / c1));
        let want = updated.clone().add(updated.mul_scalar(-lr * wd));

        let host = |t: Tensor<2>| t.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(host(out), host(want));
        let factors = state.unwrap().factors.unwrap();
        for (a, b) in factors.iter().zip(p.factors().unwrap()) {
            assert_eq!(host(a.clone()), host(b.clone()));
        }
    }
}
