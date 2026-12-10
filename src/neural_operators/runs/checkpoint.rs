//! `checkpoint.bin`: the state a training run resumes from (Phase 9 T1).
//!
//! One file, little-endian: the magic `SCIMLCK1`, then `next_epoch`, `resumes` (u64) and
//! `training_time_s` (f64), then three length-prefixed (u64) Burnpack blobs: the model
//! weights, the optimiser record and the scheduler record. Then an optional tail of up to
//! three length-prefixed blobs, [`CheckpointExtras`] in order: a Gauss–Newton run's state
//! (Phase 10 T3, [`GaussNewtonState::to_bytes`]), an L-BFGS run's record (optimisers CO2.1,
//! `LBFGS::to_record`'s Burnpack bytes), an incremental run's schedules (library CM1.7f,
//! [`IncrementalState::to_bytes`]). Trailing absent ones are left out and an earlier absent
//! one is written empty (none of the three is ever empty), so an Adam checkpoint has no tail
//! and files written before each section decode unchanged. The first two are one
//! [`SecondOrderState`] (optimisers CO2.5): a file never holds both. A short or overlong
//! file, or one with both, is an error, never a panic.

use super::{CHECKPOINT, CHECKPOINT_TMP, RunDir};
use burn::optim::{ModuleOptimizer, lr_scheduler::module_lr_scheduler::ModuleLrScheduler};
use std::error::Error;
use std::io;

use burn::{
    lr_scheduler::LrSchedulerRecord,
    module::Module,
    optim::OptimizerRecord,
    store::{BurnpackStore, ModuleSnapshot},
    tensor::{Bytes, Device},
};

use crate::neural_operators::{
    models::operator::Operator, optim::gauss_newton::GaussNewtonState,
    training::incremental::IncrementalState,
};

const MAGIC: &[u8; 8] = b"SCIMLCK1";

/// Where a run stands at a checkpoint: everything but the tensors.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CheckpointState {
    /// The first epoch still to train (zero-based): the epochs before it are done.
    pub next_epoch: usize,
    /// How many times the run has been resumed; 0 for a run trained in one session.
    pub resumes: usize,
    /// Wall-clock seconds of training up to the checkpoint, summed over sessions. Work
    /// done after a checkpoint and lost to an interruption is not counted.
    pub training_time_s: f64,
}

/// A checkpoint of a run of the operator `M`, read back by
/// [`RunDir::checkpoint_of`](super::RunDir::checkpoint_of): the state, the model, and the
/// optimiser and scheduler records to load into freshly built ones
/// (`ModuleOptimizer::load_record`, `ModuleLrScheduler::load_record`).
pub struct OperatorCheckpoint<M> {
    /// Where the run stands.
    pub state: CheckpointState,
    /// The model after epoch `state.next_epoch - 1`, on the device it was read onto.
    pub model: M,
    /// Adam's per-parameter moments and step counts, keyed by the model's `ParamId`s.
    pub optim: OptimizerRecord,
    /// The cosine schedule's position (`current_iter`).
    pub scheduler: LrSchedulerRecord,
    /// A Gauss–Newton or L-BFGS run's state (optimisers CO2.5: one of the two), else `None`.
    pub second_order: Option<SecondOrderState>,
    /// The schedules of an incremental run (library CM1.7f), else `None`.
    pub incremental: Option<IncrementalState>,
}

/// The state of a second-order run's optimiser (optimisers CO2.5): a run trains with at
/// most one, so a checkpoint holds at most one.
pub enum SecondOrderState {
    /// A Gauss–Newton run's state (Phase 10 T3), its section first in the tail.
    GaussNewton(GaussNewtonState),
    /// An L-BFGS run's record (optimisers CO2.1; `LBFGS::to_record`, which
    /// `LBFGS::load_record` takes), its section second in the tail.
    Lbfgs(OptimizerRecord),
}

impl SecondOrderState {
    /// The optimiser's name, for messages: `"Gauss-Newton"` or `"L-BFGS"`.
    pub fn name(&self) -> &'static str {
        match self {
            Self::GaussNewton(_) => "Gauss-Newton",
            Self::Lbfgs(_) => "L-BFGS",
        }
    }
}

/// The optional sections of a checkpoint, each `None` for a run without it.
#[derive(Default)]
pub struct CheckpointExtras<'a> {
    /// A second-order run's optimiser state.
    pub second_order: Option<SecondOrderState>,
    /// An incremental run's schedules (library CM1.7f).
    pub incremental: Option<&'a IncrementalState>,
}

/// Encodes a checkpoint as the bytes of `checkpoint.bin`.
pub(super) fn encode(
    state: &CheckpointState,
    model: &impl Module,
    optim: OptimizerRecord,
    scheduler: LrSchedulerRecord,
    extras: CheckpointExtras<'_>,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut store = BurnpackStore::from_bytes(None);
    model.save_into(&mut store)?;
    let blobs = [
        store.get_bytes()?,
        optim.into_bytes()?,
        scheduler.into_bytes()?,
    ];

    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&(state.next_epoch as u64).to_le_bytes());
    out.extend_from_slice(&(state.resumes as u64).to_le_bytes());
    out.extend_from_slice(&state.training_time_s.to_le_bytes());
    // the tail's positions: Gauss-Newton, L-BFGS, incremental
    let (mut gn, mut lbfgs) = (None, None);
    match extras.second_order {
        Some(SecondOrderState::GaussNewton(state)) => gn = Some(state.to_bytes()),
        Some(SecondOrderState::Lbfgs(record)) => lbfgs = Some(record.into_bytes()?.to_vec()),
        None => {}
    }
    let mut tail = vec![
        gn,
        lbfgs,
        extras.incremental.map(IncrementalState::to_bytes),
    ];
    // decode reads an empty blob as an absent section
    assert!(
        tail.iter().flatten().all(|b| !b.is_empty()),
        "a checkpoint section is never empty"
    );
    while tail.last().is_some_and(Option::is_none) {
        tail.pop();
    }
    let blobs = blobs
        .iter()
        .map(|b| &b[..])
        .chain(tail.iter().map(|b| b.as_deref().unwrap_or_default()));
    for blob in blobs {
        out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        out.extend_from_slice(blob);
    }
    Ok(out)
}

/// Decodes `checkpoint.bin`, building the model from `model_cfg` on `device` (`M::init`,
/// whose weights the checkpoint's then replace).
///
/// # Errors
/// [`io::ErrorKind::InvalidData`] for a wrong magic, a truncated file or trailing bytes;
/// Burn's errors for a blob that doesn't parse or doesn't fit the architecture.
pub(super) fn decode<M: Operator>(
    bytes: &[u8],
    model_cfg: &M::Config,
    device: &Device,
) -> Result<OperatorCheckpoint<M>, Box<dyn Error>> {
    let mut rest = bytes;
    if take(&mut rest, 8)? != MAGIC {
        return Err(invalid("not a checkpoint file").into());
    }
    let state = CheckpointState {
        next_epoch: read_u64(&mut rest)? as usize,
        resumes: read_u64(&mut rest)? as usize,
        training_time_s: f64::from_bits(read_u64(&mut rest)?),
    };
    let blob = |rest: &mut &[u8]| -> io::Result<Bytes> {
        let len = read_u64(rest)? as usize;
        Ok(Bytes::from_bytes_vec(take(rest, len)?.to_vec()))
    };
    let (weights, optim, scheduler) = (blob(&mut rest)?, blob(&mut rest)?, blob(&mut rest)?);
    // the optional tail: Gauss-Newton, L-BFGS, incremental; an empty blob is absent
    let mut tail = Vec::new();
    while !rest.is_empty() && tail.len() < 3 {
        let len = read_u64(&mut rest)? as usize;
        tail.push(Some(take(&mut rest, len)?).filter(|b| !b.is_empty()));
    }
    if !rest.is_empty() {
        return Err(invalid("trailing bytes after the checkpoint").into());
    }
    tail.resize(3, None);
    let second_order = match (tail[0], tail[1]) {
        (None, None) => None,
        (Some(b), None) => Some(SecondOrderState::GaussNewton(GaussNewtonState::from_bytes(
            b, device,
        )?)),
        (None, Some(b)) => Some(SecondOrderState::Lbfgs(OptimizerRecord::from_bytes(
            Bytes::from_bytes_vec(b.to_vec()),
        )?)),
        (Some(_), Some(_)) => {
            return Err(invalid("both Gauss-Newton and L-BFGS state in the checkpoint").into());
        }
    };
    let incremental = tail[2].map(IncrementalState::from_bytes).transpose()?;

    let mut model = M::init(model_cfg, device);
    model.load_from(&mut BurnpackStore::from_bytes(Some(weights)))?;
    Ok(OperatorCheckpoint {
        state,
        model,
        optim: OptimizerRecord::from_bytes(optim)?,
        scheduler: LrSchedulerRecord::from_bytes(scheduler)?,
        second_order,
        incremental,
    })
}

/// A run's optimiser or schedule state `run` and its checkpoint's `saved`, which a resume
/// needs both or neither of: both as a pair, neither as `None`.
///
/// # Panics
/// If exactly one is present, naming `what` (e.g. `"Gauss-Newton"`).
pub(crate) fn paired<A, B>(run: Option<A>, saved: Option<B>, what: &str) -> Option<(A, B)> {
    match (run, saved) {
        (None, None) => None,
        (Some(run), Some(saved)) => Some((run, saved)),
        (Some(_), None) => panic!("the run has {what} state but its checkpoint has none"),
        (None, Some(_)) => panic!("the checkpoint has {what} state the run does not"),
    }
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what)
}

/// The next `n` bytes of `rest`, advancing it.
fn take<'a>(rest: &mut &'a [u8], n: usize) -> io::Result<&'a [u8]> {
    if rest.len() < n {
        return Err(invalid("checkpoint is truncated"));
    }
    let (head, tail) = rest.split_at(n);
    *rest = tail;
    Ok(head)
}

fn read_u64(rest: &mut &[u8]) -> io::Result<u64> {
    let bytes = take(rest, 8)?;
    Ok(u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
}

impl RunDir {
    /// Writes `checkpoint.bin`: `state`, the model's weights and the optimiser's and
    /// scheduler's records, replacing any earlier checkpoint. Atomic: the file is written
    /// and synced under a temporary name, then renamed.
    ///
    /// # Errors
    /// If the model or a record can't be serialised, or the file can't be written.
    pub fn save_checkpoint(
        &self,
        state: &CheckpointState,
        model: &impl Module,
        optim: &ModuleOptimizer,
        scheduler: &ModuleLrScheduler,
    ) -> Result<(), Box<dyn Error>> {
        self.save_checkpoint_with(state, model, optim, scheduler, CheckpointExtras::default())
    }

    /// [`save_checkpoint`](Self::save_checkpoint) with a run's optional sections: the
    /// Gauss–Newton state (Phase 10 T3), the L-BFGS record (optimisers CO2.1), the
    /// incremental schedules (library CM1.7f).
    ///
    /// # Errors
    /// As [`save_checkpoint`](Self::save_checkpoint).
    pub fn save_checkpoint_with(
        &self,
        state: &CheckpointState,
        model: &impl Module,
        optim: &ModuleOptimizer,
        scheduler: &ModuleLrScheduler,
        extras: CheckpointExtras<'_>,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = encode(
            state,
            model,
            optim.to_record(),
            scheduler.to_record(),
            extras,
        )?;
        self.write_checkpoint(&bytes)
    }

    /// Writes `checkpoint.bin` atomically: under a temporary name, synced, then renamed.
    fn write_checkpoint(&self, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        let tmp = self.path.join(CHECKPOINT_TMP);
        let mut file = std::fs::File::create(&tmp)?;
        io::Write::write_all(&mut file, bytes)?;
        file.sync_all()?;
        std::fs::rename(&tmp, self.path.join(CHECKPOINT))?;
        Ok(())
    }

    /// The run's checkpoint, with the model, an `M`, built from `model_cfg.json` on
    /// `device`, or `None` for a run without `checkpoint.bin`. Pass the training
    /// (autodiff) device to resume.
    ///
    /// # Errors
    /// If `checkpoint.bin` exists but can't be read, is truncated or malformed, or
    /// doesn't fit the architecture in `model_cfg.json`, or that file is of another kind
    /// than `M`'s.
    pub fn checkpoint_of<M: Operator>(
        &self,
        device: &Device,
    ) -> Result<Option<OperatorCheckpoint<M>>, Box<dyn Error>> {
        let path = self.path.join(CHECKPOINT);
        if !path.exists() {
            return Ok(None);
        }
        let bytes = std::fs::read(&path)?;
        decode(&bytes, &self.model_config()?, device)
            .map(Some)
            .map_err(|e| format!("{}: {e}", path.display()).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_operators::{
        models::fno::{FNO, FNOConfig},
        training::incremental::{IncrementalAlgorithm, IncrementalModes, IncrementalResolution},
    };
    use burn::{
        lr_scheduler::cosine::CosineAnnealingLrSchedulerConfig,
        optim::{AdamConfig, LBFGSConfig, ModuleOptimizer},
    };

    /// CM1.9b1: a resume pairs a run's state with its checkpoint's, both or neither, and
    /// names the state when one is missing.
    #[test]
    fn paired_needs_both_or_neither() {
        assert_eq!(paired(Some(1), Some('a'), "x"), Some((1, 'a')));
        assert_eq!(paired::<i32, char>(None, None, "x"), None);
        let message = |run: Option<i32>, saved: Option<char>| {
            let err = std::panic::catch_unwind(|| paired(run, saved, "L-BFGS")).unwrap_err();
            err.downcast_ref::<String>().cloned().unwrap()
        };
        assert_eq!(
            message(Some(1), None),
            "the run has L-BFGS state but its checkpoint has none"
        );
        assert_eq!(
            message(None, Some('a')),
            "the checkpoint has L-BFGS state the run does not"
        );
    }

    /// Library CM1.7f: an incremental run's schedules round-trip, alone and after an
    /// L-BFGS record; a checkpoint without them reads `None`, and its bytes end where an
    /// Adam checkpoint's did (no tail).
    #[test]
    fn incremental_state_round_trips() {
        let device = Device::default();
        let cfg = FNOConfig::new(vec![3, 3], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1);
        let model: FNO<4> = cfg.init::<4>(&device);
        let optim: ModuleOptimizer = AdamConfig::new().init();
        let scheduler = CosineAnnealingLrSchedulerConfig::new(1e-3, 10)
            .init()
            .unwrap();
        let mut modes = IncrementalModes::new(IncrementalAlgorithm::loss_gap(), &[4, 4], &[6, 6]);
        modes.update_host(0.5, &[]);
        let mut resolution = IncrementalResolution::new(&[2, 1], 16, &[1, 2], 1);
        resolution.step(1);
        let mut incremental = IncrementalState::default();
        incremental.modes = Some(modes);
        incremental.resolution = Some(resolution);
        let lbfgs = LBFGSConfig::new().init();
        let bytes = |extras: CheckpointExtras<'_>| {
            encode(
                &CheckpointState::default(),
                &model,
                optim.to_record(),
                scheduler.to_record(),
                extras,
            )
            .unwrap()
        };
        let read = |b: &[u8]| decode::<FNO<4>>(b, &cfg, &device).unwrap();

        for with_lbfgs in [false, true] {
            let ck = read(&bytes(CheckpointExtras {
                second_order: with_lbfgs.then(|| SecondOrderState::Lbfgs(lbfgs.to_record())),
                incremental: Some(&incremental),
            }));
            assert_eq!(
                ck.second_order.as_ref().map(SecondOrderState::name),
                with_lbfgs.then_some("L-BFGS")
            );
            let state = ck.incremental.expect("the schedules");
            assert_eq!(state.to_bytes(), incremental.to_bytes());
        }
        let adam = bytes(CheckpointExtras::default());
        assert!(read(&adam).incremental.is_none());
        let with = bytes(CheckpointExtras {
            incremental: Some(&incremental),
            ..Default::default()
        });
        // two empty sections, then the schedules, after the same three records
        let tail = 8 + 8 + 8 + incremental.to_bytes().len();
        assert_eq!(with.len(), adam.len() + tail);
    }

    /// Optimisers CO2.5: the second-order state keeps `main`'s layout. After the three
    /// records, a Gauss–Newton checkpoint's tail is one blob, `GaussNewtonState::to_bytes`;
    /// an L-BFGS one is an empty blob, then `LBFGS::into_bytes` (what CO2.1 wrote); each
    /// decodes to its variant. A tail holding both is refused.
    #[test]
    fn second_order_state_keeps_its_tail_position() {
        use crate::neural_operators::optim::gauss_newton::{GaussNewton, GaussNewtonConfig};
        use burn::optim::LBFGSConfig;
        let device = Device::default();
        let cfg = FNOConfig::new(vec![3], 1, 1)
            .with_hidden_channels(4)
            .with_n_layers(1);
        let model: FNO<3> = cfg.init::<3>(&device);
        let optim: ModuleOptimizer = AdamConfig::new().init();
        let scheduler = CosineAnnealingLrSchedulerConfig::new(1e-3, 10)
            .init()
            .unwrap();
        let bytes = |second_order| {
            encode(
                &CheckpointState::default(),
                &model,
                optim.to_record(),
                scheduler.to_record(),
                CheckpointExtras {
                    second_order,
                    incremental: None,
                },
            )
            .unwrap()
        };
        let adam = bytes(None);
        let blob = |b: &[u8]| [&(b.len() as u64).to_le_bytes()[..], b].concat();

        let gn = GaussNewton::new(GaussNewtonConfig::new()).state().clone();
        let gn_bytes = gn.to_bytes();
        let with_gn = bytes(Some(SecondOrderState::GaussNewton(gn)));
        assert_eq!(with_gn[adam.len()..], blob(&gn_bytes)[..]);

        let lbfgs = LBFGSConfig::new().init();
        let lbfgs_bytes = lbfgs.into_bytes().unwrap().to_vec();
        let with_lbfgs = bytes(Some(SecondOrderState::Lbfgs(lbfgs.to_record())));
        assert_eq!(
            with_lbfgs[adam.len()..],
            [blob(&[]), blob(&lbfgs_bytes)].concat()[..]
        );

        let read = |b: &[u8]| decode::<FNO<3>>(b, &cfg, &device);
        let name = |b: &[u8]| read(b).unwrap().second_order.map(|s| s.name());
        assert_eq!(name(&adam), None);
        assert_eq!(name(&with_gn), Some("Gauss-Newton"));
        assert_eq!(name(&with_lbfgs), Some("L-BFGS"));
        let both = [&with_gn[..], &blob(&lbfgs_bytes)].concat();
        let err = read(&both).err().expect("both states refused").to_string();
        assert!(err.contains("both Gauss-Newton and L-BFGS"), "{err}");
    }
}
