//! A run's configs, model weights and normalizers: `model_cfg.json`, `train_cfg.json`,
//! `data_cfg.json`, `model_weights.bpk`, `x_normalizer.json` and `y_normalizer.json`
//! (split from `runs/mod.rs`, replication CP2.6).

use std::error::Error;
use std::io;

use burn::{
    config::Config,
    module::Module,
    store::{BurnpackStore, ModuleSnapshot},
    tensor::Device,
};

use super::{DATA_CFG, MODEL_CFG, RunDir, TRAIN_CFG, WEIGHTS_STEM, X_NORMALIZER, Y_NORMALIZER};
use crate::neural_operators::{
    data::{
        loaders::common::Normalizers,
        transforms::normalizers::{NormalizerRecord, UnitGaussianNormalizer},
    },
    models::{
        fno::FNOConfig,
        operator::Operator,
        registry::{KindField, ModelConfig, OperatorConfig, Tagged},
    },
    training::config::TrainingConfig,
};

impl RunDir {
    /// Writes `model_cfg.json` (the model's `kind`, then its config; CM0.4),
    /// `train_cfg.json` and `data_cfg.json`.
    ///
    /// # Errors
    /// If a file can't be written.
    pub fn save_configs(
        &self,
        model: &impl OperatorConfig,
        train: &impl Config,
        data: &impl Config,
    ) -> io::Result<()> {
        Tagged::new(model).save(self.path.join(MODEL_CFG))?;
        train.save(self.path.join(TRAIN_CFG))?;
        data.save(self.path.join(DATA_CFG))
    }

    /// Writes `x_normalizer.json` and `y_normalizer.json`.
    ///
    /// # Errors
    /// If a file can't be written.
    pub fn save_normalizers(&self, normalizers: &Normalizers) -> io::Result<()> {
        normalizers
            .x
            .to_record()
            .save(self.path.join(X_NORMALIZER))?;
        normalizers.y.to_record().save(self.path.join(Y_NORMALIZER))
    }

    /// Writes the model's weights to `model_weights.bpk`.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save_weights(&self, model: &impl Module) -> Result<(), Box<dyn Error>> {
        model.save_into(&mut BurnpackStore::from_file(self.path.join(WEIGHTS_STEM)))?;
        Ok(())
    }

    /// Loads the run's model, an `M`: the architecture from `model_cfg.json` (as
    /// `M::Config`), the weights from `model_weights.bpk`, on `device`. Pass a plain
    /// (non-autodiff) device for inference, so forward passes record no backward graph.
    ///
    /// # Errors
    /// If `model_cfg.json` can't be read, is of another kind than `M`'s, or doesn't parse
    /// as `M::Config`, or `model_weights.bpk` can't be read or doesn't fit the
    /// architecture.
    pub fn load_model<M: Operator>(&self, device: &Device) -> Result<M, Box<dyn Error>> {
        let mut model = M::init(&self.model_config_of()?, device);
        model.load_from(&mut BurnpackStore::from_file(self.path.join(WEIGHTS_STEM)))?;
        Ok(model)
    }

    /// The model's architecture, from `model_cfg.json`.
    ///
    /// # Errors
    /// If the file can't be read or parsed, or isn't an FNO's.
    pub fn model_config(&self) -> Result<FNOConfig, Box<dyn Error>> {
        self.model_config_of()
    }

    /// The model's architecture, from `model_cfg.json`, of whichever registered kind it
    /// is (a file without `kind` is the FNO's; CM0.4).
    ///
    /// # Errors
    /// If the file can't be read or parsed, or its kind isn't registered.
    pub fn any_model_config(&self) -> Result<ModelConfig, Box<dyn Error>> {
        ModelConfig::load(&self.path.join(MODEL_CFG))
    }

    /// `model_cfg.json` as `C`, after checking that its kind is `C`'s.
    pub(super) fn model_config_of<C: OperatorConfig>(&self) -> Result<C, Box<dyn Error>> {
        let kind = self.load_config::<KindField>(MODEL_CFG)?.kind();
        if kind != C::KIND {
            let path = self.path.join(MODEL_CFG);
            return Err(format!(
                "{}: a model of kind `{kind}`, not `{}`",
                path.display(),
                C::KIND
            )
            .into());
        }
        self.load_config(MODEL_CFG)
    }

    /// The training config, from `train_cfg.json`.
    ///
    /// # Errors
    /// If the file can't be read or parsed.
    pub fn training_config(&self) -> Result<TrainingConfig, Box<dyn Error>> {
        self.load_config(TRAIN_CFG)
    }

    /// The dataset config, from `data_cfg.json`, as the PDE's config type `C` (for example
    /// `DarcyConfig`).
    ///
    /// # Errors
    /// If the file can't be read or doesn't parse as `C`.
    pub fn data_config<C: Config>(&self) -> Result<C, Box<dyn Error>> {
        self.load_config(DATA_CFG)
    }

    pub(super) fn load_config<C: Config>(&self, file: &str) -> Result<C, Box<dyn Error>> {
        let path = self.path.join(file);
        C::load(&path).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// The config file `name`, or `None` if the run has none.
    pub(super) fn optional_config<C: Config>(
        &self,
        name: &str,
    ) -> Result<Option<C>, Box<dyn Error>> {
        if self.path.join(name).exists() {
            self.load_config(name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The run's normalizers, or `None` for a run that has none (Burgers).
    ///
    /// # Errors
    /// If `y_normalizer.json` exists but either normalizer file can't be read or parsed.
    pub fn normalizers(&self) -> Result<Option<Normalizers>, Box<dyn Error>> {
        let Some(y) = self.optional_config::<NormalizerRecord>(Y_NORMALIZER)? else {
            return Ok(None);
        };
        let x: NormalizerRecord = self.load_config(X_NORMALIZER)?;
        Ok(Some(Normalizers {
            x: UnitGaussianNormalizer::from_record(&x),
            y: UnitGaussianNormalizer::from_record(&y),
        }))
    }
}
