//! A run's configs, model weights and normalizers: `model_cfg.json`, `train_cfg.json`,
//! `data_cfg.json`, `model_weights.bpk`, `x_normalizer.json` and `y_normalizer.json`
//! (split from `runs/mod.rs`, replication CP2.6).

use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};

use burn::{
    config::Config,
    module::Module,
    store::{BurnpackStore, ModuleSnapshot},
    tensor::Device,
};

use super::{
    DATA_CFG, INIT_WEIGHTS_JSON, MODEL_CFG, RunDir, TRAIN_CFG, WEIGHTS_STEM, X_NORMALIZER,
    Y_NORMALIZER,
};
use crate::neural_operators::{
    data::{
        loaders::common::Normalizers,
        transforms::normalizers::{NormalizerRecord, UnitGaussianNormalizer},
    },
    models::{
        operator::{Operator, OperatorConfig},
        registry::{self, ModelConfig, Tagged},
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

    /// Writes the model's weights after `epochs` epochs of training to
    /// `model_weights_epoch<epochs>.bpk`, beside the final `model_weights.bpk`, and returns its
    /// path (replication CP5.3: a training example's `SAVE_EPOCHS`). [`load_weights`] reads it.
    /// An existing file is replaced, as a resumed run re-trains the epochs after its
    /// checkpoint; the write is atomic, so a crash leaves the old file or the new one.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save_epoch_weights(
        &self,
        epochs: usize,
        model: &impl Module,
    ) -> Result<PathBuf, Box<dyn Error>> {
        let path = self
            .path
            .join(format!("{WEIGHTS_STEM}_epoch{epochs}"))
            .with_extension("bpk");
        model.save_into(&mut BurnpackStore::from_file(&path).overwrite(true))?;
        Ok(path)
    }

    /// Writes `init_weights.json`: `source`, the weights file the run starts from in place of
    /// its seed's draw (replication CP5.3: a training example's `INIT_WEIGHTS`), as given.
    ///
    /// # Errors
    /// If the file can't be written.
    pub fn save_init_weights(&self, source: &Path) -> io::Result<()> {
        InitWeights::new(source.display().to_string()).save(self.path.join(INIT_WEIGHTS_JSON))
    }

    /// The weights file the run started from, from `init_weights.json`; `None` for a run that
    /// started from its seed's draw, which has no such file.
    ///
    /// # Errors
    /// If the file exists but can't be read or parsed.
    pub fn init_weights(&self) -> Result<Option<PathBuf>, Box<dyn Error>> {
        Ok(self
            .optional_config::<InitWeights>(INIT_WEIGHTS_JSON)?
            .map(|w| PathBuf::from(w.path)))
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
        let mut model = M::init(&self.model_config()?, device);
        model.load_from(&mut BurnpackStore::from_file(self.path.join(WEIGHTS_STEM)))?;
        Ok(model)
    }

    /// The model's architecture, from `model_cfg.json`, as `C` (for example
    /// `run.model_config::<FNOConfig>()`); a file without `kind` is the FNO's (CM0.4).
    ///
    /// # Errors
    /// If the file can't be read or parsed, or is of another kind than `C`'s; the message
    /// starts with the path.
    pub fn model_config<C: OperatorConfig>(&self) -> Result<C, Box<dyn Error>> {
        registry::read_model_cfg(&self.path.join(MODEL_CFG), registry::config_of)
    }

    /// The model's architecture, from `model_cfg.json`, of whichever registered kind it
    /// is (a file without `kind` is the FNO's; CM0.4).
    ///
    /// # Errors
    /// If the file can't be read or parsed, or its kind isn't registered.
    pub fn any_model_config(&self) -> Result<ModelConfig, Box<dyn Error>> {
        ModelConfig::load(&self.path.join(MODEL_CFG))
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

/// `init_weights.json`: where a run's starting weights came from (replication CP5.3).
#[derive(Config, Debug)]
struct InitWeights {
    /// The weights file, as the run was given it.
    path: String,
}

/// `model` with every parameter read from the weights file at `path` (`model_weights.bpk`, or
/// [`RunDir::save_epoch_weights`]'s), its architecture unchanged: a run started from another
/// run's weights (replication CP5.3, `INIT_WEIGHTS`), or a model measured at saved weights.
///
/// # Errors
/// If the file can't be read, or doesn't hold exactly `model`'s tensors at their shapes: a
/// tensor missing, one `model` lacks, or a shape that differs (never a partial load).
pub fn load_weights<M: Module>(mut model: M, path: &Path) -> Result<M, Box<dyn Error>> {
    let applied = model.load_from(&mut BurnpackStore::from_file(path))?;
    if !applied.unused.is_empty() {
        return Err(format!(
            "{} holds tensors the model lacks: {:?}",
            path.display(),
            applied.unused
        )
        .into());
    }
    Ok(model)
}
