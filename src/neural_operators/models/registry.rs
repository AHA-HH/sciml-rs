//! The model registry (library CM0.4; proposal §6.2): a model's kind, saved as the `kind`
//! field of the run directory's `model_cfg.json`, maps to its config and constructor, the
//! analogue of `neuraloperator`'s `get_model`. A `model_cfg.json` without `kind` (every run
//! before CM0.4) reads as [`DEFAULT_KIND`], the FNO.
//!
//! Static dispatch, as for the [`Operator`](crate::neural_operators::models::operator::Operator)
//! trait (D4): [`ModelConfig`] is an enum with one variant per kind, so adding a kind is a
//! compile error at every `match` on it. [`KINDS`] and [`ModelConfig::from_json`]'s arms are
//! kept by hand; a test round-trips every variant through both. A model enum built by name
//! (CM0.4's `Model<R>`) was removed in CM0.8: Burn's derived `Module` on an enum puts the
//! variant name in every parameter path (`Fno.…`), so it could not load the saved weights.
//! The second kind, the UNO (CM2.2d), did not bring it back: each example dispatches on the
//! kind to a generic function (`tasks/CM2.2a.md`, question 4).

// see `models/fno/mod.rs`: Burn's `#[derive(Config)]` writes `field: field`
#![allow(clippy::redundant_field_names)]

use std::{error::Error, path::Path};

use burn::{
    config::Config,
    serde::{Deserialize, Serialize},
};

use crate::neural_operators::models::{fno::FNOConfig, operator::OperatorConfig, uno::UNOConfig};

/// The kind a `model_cfg.json` without a `kind` field reads as.
pub const DEFAULT_KIND: &str = FNOConfig::KIND;

/// Every registered kind, in the order of [`ModelConfig`]'s variants.
pub const KINDS: &[&str] = &[FNOConfig::KIND, UNOConfig::KIND];

/// A model config of any registered kind, as read from `model_cfg.json`.
#[derive(Clone, Debug)]
pub enum ModelConfig {
    /// [`FNOConfig`], kind `"fno"`.
    Fno(FNOConfig),
    /// [`UNOConfig`], kind `"uno"` (CM2.2d).
    Uno(UNOConfig),
}

impl ModelConfig {
    /// The config's kind, one of [`KINDS`].
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Fno(_) => FNOConfig::KIND,
            Self::Uno(_) => UNOConfig::KIND,
        }
    }

    /// Parses a `model_cfg.json` by its `kind` (missing: [`DEFAULT_KIND`]).
    ///
    /// # Errors
    /// If `json` doesn't parse, its kind isn't registered, or it doesn't parse as that
    /// kind's config.
    pub fn from_json(json: &str) -> Result<Self, Box<dyn Error>> {
        match kind_of(json)?.as_str() {
            FNOConfig::KIND => Ok(Self::Fno(FNOConfig::load_binary(json.as_bytes())?)),
            UNOConfig::KIND => Ok(Self::Uno(UNOConfig::load_binary(json.as_bytes())?)),
            kind => Err(format!(
                "unknown model kind `{kind}`; registered: {}",
                KINDS.join(", ")
            )
            .into()),
        }
    }

    /// Reads the `model_cfg.json` at `path` ([`from_json`](Self::from_json)).
    ///
    /// # Errors
    /// If the file can't be read, or as [`from_json`](Self::from_json); the message starts
    /// with the path.
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        read_model_cfg(path, Self::from_json)
    }
}

/// A `model_cfg.json` as `C`, after checking that its kind ([`kind_of`]) is `C`'s.
///
/// # Errors
/// If `json` doesn't parse, its kind isn't [`C::KIND`](OperatorConfig::KIND), or it doesn't
/// parse as `C`.
pub(crate) fn config_of<C: OperatorConfig>(json: &str) -> Result<C, Box<dyn Error>> {
    let kind = kind_of(json)?;
    if kind != C::KIND {
        return Err(format!("a model of kind `{kind}`, not `{}`", C::KIND).into());
    }
    Ok(C::load_binary(json.as_bytes())?)
}

/// The `model_cfg.json` at `path`, parsed by `parse`; an error's message starts with the
/// path.
///
/// # Errors
/// If the file can't be read, or as `parse`.
pub(crate) fn read_model_cfg<T>(
    path: &Path,
    parse: impl FnOnce(&str) -> Result<T, Box<dyn Error>>,
) -> Result<T, Box<dyn Error>> {
    std::fs::read_to_string(path)
        .map_err(Box::<dyn Error>::from)
        .and_then(|json| parse(&json))
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

/// A `model_cfg.json`'s kind: its `kind` field, or [`DEFAULT_KIND`] without one.
fn kind_of(json: &str) -> Result<String, Box<dyn Error>> {
    Ok(KindField::load_binary(json.as_bytes())?.kind())
}

/// The `kind` field alone; every other field is ignored.
#[derive(Config, Debug)]
struct KindField {
    kind: Option<String>,
}

impl KindField {
    /// The kind, or [`DEFAULT_KIND`] without one.
    fn kind(self) -> String {
        self.kind.unwrap_or_else(|| DEFAULT_KIND.to_string())
    }
}

/// `model_cfg.json` as written since CM0.4: `kind` first, then the config's own fields.
/// Burn's config readers ignore unknown fields, so a plain `C::load` still reads it.
#[derive(Serialize, Deserialize, Debug)]
#[serde(crate = "burn::serde")]
pub(crate) struct Tagged<C> {
    pub(crate) kind: String,
    #[serde(flatten)]
    pub(crate) config: C,
}

impl<C: OperatorConfig> Tagged<C> {
    /// `config` with its kind.
    pub(crate) fn new(config: &C) -> Self {
        Self {
            kind: C::KIND.to_string(),
            config: config.clone(),
        }
    }
}

impl<C: OperatorConfig> Config for Tagged<C> {}

#[cfg(test)]
mod tests {
    use burn::config::config_to_json;

    use super::*;

    fn fno_cfg() -> FNOConfig {
        FNOConfig::new(vec![2], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1)
    }

    fn uno_cfg() -> UNOConfig {
        UNOConfig::new(1, 1, 4, vec![4, 4], vec![vec![2]; 2], vec![vec![1.0]; 2])
    }

    /// Every variant, written as `model_cfg.json` and read back by its kind.
    #[test]
    fn every_kind_round_trips_through_from_json() {
        let every = [ModelConfig::Fno(fno_cfg()), ModelConfig::Uno(uno_cfg())];
        assert_eq!(KINDS.len(), every.len());
        for config in every {
            let json = match &config {
                ModelConfig::Fno(c) => config_to_json(&Tagged::new(c)),
                ModelConfig::Uno(c) => config_to_json(&Tagged::new(c)),
            };
            assert!(KINDS.contains(&config.kind()));
            assert_eq!(ModelConfig::from_json(&json).unwrap().kind(), config.kind());
        }
    }

    #[test]
    fn kinds_lists_every_variant() {
        assert_eq!(KINDS, &["fno", "uno"]);
        assert_eq!(ModelConfig::Fno(fno_cfg()).kind(), "fno");
        assert_eq!(ModelConfig::Uno(uno_cfg()).kind(), "uno");
    }

    #[test]
    fn tagged_writes_kind_first_and_reads_as_the_plain_config() {
        let json = config_to_json(&Tagged::new(&fno_cfg()));
        assert!(json.starts_with("{\n  \"kind\": \"fno\",\n"), "{json}");
        let plain = FNOConfig::load_binary(json.as_bytes()).unwrap();
        assert_eq!(config_to_json(&plain), config_to_json(&fno_cfg()));
        assert_eq!(kind_of(&json).unwrap(), "fno");
    }

    #[test]
    fn from_json_reads_a_missing_kind_as_the_fno() {
        let json = config_to_json(&fno_cfg());
        assert!(!json.contains("kind"));
        let Ok(ModelConfig::Fno(c)) = ModelConfig::from_json(&json) else {
            panic!("not the FNO")
        };
        assert_eq!(config_to_json(&c), json);
    }

    #[test]
    fn from_json_reads_a_config_older_than_its_optional_fields() {
        // as written before `spectral_init` and `padding` existed
        let json = r#"{"modes": [2], "hidden_channels": 4, "data_channels": 1,
            "out_channels": 1, "n_layers": 1}"#;
        let Ok(ModelConfig::Fno(c)) = ModelConfig::from_json(json) else {
            panic!("not the FNO")
        };
        assert_eq!((c.modes, c.spectral_init, c.padding), (vec![2], None, None));
    }

    #[test]
    fn from_json_rejects_an_unknown_kind() {
        let err = ModelConfig::from_json(r#"{"kind": "gino", "modes": [2]}"#).unwrap_err();
        assert_eq!(
            err.to_string(),
            "unknown model kind `gino`; registered: fno, uno"
        );
    }

    /// The one kind check: `C`'s kind parses as `C`, a missing kind as the FNO, any other
    /// kind (registered or not) is the mismatch error.
    #[test]
    fn config_of_checks_the_kind_once() {
        let tagged = config_to_json(&Tagged::new(&fno_cfg()));
        let c: FNOConfig = config_of(&tagged).unwrap();
        assert_eq!(config_to_json(&c), config_to_json(&fno_cfg()));
        let plain: FNOConfig = config_of(&config_to_json(&fno_cfg())).unwrap();
        assert_eq!(config_to_json(&plain), config_to_json(&fno_cfg()));
        let err = config_of::<FNOConfig>(&tagged.replacen("\"fno\"", "\"uno\"", 1)).unwrap_err();
        assert_eq!(err.to_string(), "a model of kind `uno`, not `fno`");
    }
}
