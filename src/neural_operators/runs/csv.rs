//! `metrics.csv`: per-epoch training metrics, one row per epoch with a header row, and
//! [`read_columns`], the reader by column name of every other CSV in `runs/`. Since
//! Phase 5 T4 a sixth column, `epoch_time_s`, follows the original five; files written
//! before it have five columns and still read, with `epoch_time_s` = `None`. In a
//! Gauss–Newton run (Phase 10 T3) `current_lr` holds the damping λ, since Gauss–Newton
//! has no learning rate.

use super::EpochMetrics;
use super::{METRICS_CSV, RunDir};
use std::fmt::Display;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::str::FromStr;

/// Reads a metrics CSV written by [`append_metrics_row`] back into
/// `EpochMetrics`: rows of five fields (before Phase 5 T4) or six; a missing or empty sixth
/// field reads as `epoch_time_s` = `None`.
///
/// # Errors
/// I/O errors from opening or reading the file, and
/// [`io::ErrorKind::InvalidData`] naming the line for a row with missing or
/// unparsable fields.
pub(super) fn read_metrics_csv(path: impl AsRef<Path>) -> io::Result<Vec<EpochMetrics>> {
    let reader = BufReader::new(File::open(path)?);
    let mut metrics = Vec::new();

    for (i, line) in reader.lines().skip(1).enumerate() {
        let line = line?;
        let fields: Vec<&str> = line.split(',').collect();
        if !(5..=6).contains(&fields.len()) {
            return Err(bad_row(
                i,
                format!("expected 5 or 6 fields, got {}", fields.len()),
            ));
        }
        let bad = |name: &str| unparsed(i, name);
        metrics.push(EpochMetrics {
            epoch: fields[0].parse().map_err(|_| bad("epoch"))?,
            train_mse: fields[1].parse().map_err(|_| bad("train_mse"))?,
            train_l2: fields[2].parse().map_err(|_| bad("train_l2"))?,
            test_l2: fields[3].parse().map_err(|_| bad("test_l2"))?,
            current_lr: fields[4].parse().map_err(|_| bad("current_lr"))?,
            epoch_time_s: match fields.get(5) {
                Some(t) if !t.is_empty() => Some(t.parse().map_err(|_| bad("epoch_time_s"))?),
                _ => None,
            },
        });
    }
    Ok(metrics)
}

/// Appends one row to a metrics CSV, creating it with the header row if it is missing or
/// empty. The only writer of `metrics.csv` rows ([`truncate_metrics_csv`] only drops
/// them). A row without an epoch time leaves its
/// `epoch_time_s` field empty.
pub(super) fn append_metrics_row(path: impl AsRef<Path>, m: &EpochMetrics) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if file.metadata()?.len() == 0 {
        writeln!(
            file,
            "epoch,train_mse,train_l2,test_l2,current_lr,epoch_time_s"
        )?;
    }
    let epoch_time = m.epoch_time_s.map_or(String::new(), |t| t.to_string());
    writeln!(
        file,
        "{},{},{},{},{},{epoch_time}",
        m.epoch, m.train_mse, m.train_l2, m.test_l2, m.current_lr
    )
}

/// An [`io::ErrorKind::InvalidData`] error: the one spelling of it in `runs/`.
pub(super) fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// [`invalid_data`] naming data row `row` (zero-based, after the header) by its line in the
/// file: `line N: <what>`, the header being line 1.
pub(super) fn bad_row(row: usize, what: impl Display) -> io::Error {
    invalid_data(format!("line {}: {what}", row + 2))
}

/// [`bad_row`] for a field of column `name` that does not parse:
/// `line N: could not parse <name>`.
pub(super) fn unparsed(row: usize, name: &str) -> io::Error {
    bad_row(row, format!("could not parse {name}"))
}

/// Reads the columns `names` of a CSV with a header row (`steps.csv`, `gn_steps.csv`,
/// `lbfgs_steps.csv`, the shared layout's `metrics.csv`), one array per row in `names`'
/// order; an empty or missing field is `None` (replication CP1.5: the one reader by column;
/// arrays since CP2.6).
///
/// # Errors
/// I/O errors, and [`io::ErrorKind::InvalidData`] naming the line for a header without one
/// of `names` or a field that does not parse as `T`.
pub(super) fn read_columns<T: FromStr, const N: usize>(
    path: impl AsRef<Path>,
    names: [&str; N],
) -> io::Result<Vec<[Option<T>; N]>> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let header = lines.next().transpose()?.unwrap_or_default();
    let at = names
        .iter()
        .map(|n| {
            header
                .split(',')
                .position(|c| c == *n)
                .ok_or_else(|| invalid_data(format!("line 1: no {n} column")))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate() {
        let line = line?;
        let fields: Vec<&str> = line.split(',').collect();
        let mut row: [Option<T>; N] = std::array::from_fn(|_| None);
        for (slot, (&k, n)) in row.iter_mut().zip(at.iter().zip(names)) {
            *slot = match fields.get(k).copied().unwrap_or("") {
                "" => None,
                x => Some(x.parse().map_err(|_| unparsed(i, n))?),
            };
        }
        rows.push(row);
    }
    Ok(rows)
}

/// [`read_columns`] with every field required: an empty or missing one is the parse error.
///
/// # Errors
/// As [`read_columns`].
pub(super) fn read_required_columns<T: FromStr, const N: usize>(
    path: impl AsRef<Path>,
    names: [&str; N],
) -> io::Result<Vec<[T; N]>> {
    read_columns(path, names)?
        .into_iter()
        .enumerate()
        .map(|(i, row)| match row.iter().position(Option::is_none) {
            Some(k) => Err(unparsed(i, names[k])),
            None => Ok(row.map(|v| v.expect("checked above"))),
        })
        .collect()
}

/// The passes a step file records (`gn_steps.csv`, `lbfgs_steps.csv`), summed over its rows
/// ([`RunDir::gn_passes`], [`RunDir::lbfgs_passes`]); optimisers CO2.5 (was `GnPasses`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepFilePasses {
    /// Forward passes of the optimiser's steps (each finite-difference J v as two).
    pub forward: usize,
    /// Backward passes of the optimiser's steps.
    pub backward: usize,
    /// Steps, one per row.
    pub steps: usize,
}

impl StepFilePasses {
    /// The forward and backward passes of the run's training: the optimiser's, plus the
    /// one forward per step that both second-order epochs (`train_epoch_gn`,
    /// `train_epoch_lbfgs`) spend measuring the batch's metrics for `metrics.csv` (their
    /// shared `step::batch_metrics`, without autodiff, so no backward).
    pub fn with_metrics_forwards(&self) -> (usize, usize) {
        (self.forward + self.steps, self.backward)
    }
}

/// The rows' summed `forward_passes` and `backward_passes`, and the row count.
///
/// # Errors
/// I/O errors, and [`io::ErrorKind::InvalidData`] naming the line for a header without
/// those columns or a field that is empty or does not parse.
pub(super) fn sum_passes(path: impl AsRef<Path>) -> io::Result<StepFilePasses> {
    let rows = read_required_columns(path, ["forward_passes", "backward_passes"])?;
    Ok(StepFilePasses {
        forward: rows.iter().map(|[f, _]| f).sum(),
        backward: rows.iter().map(|[_, b]| b).sum(),
        steps: rows.len(),
    })
}

/// Rewrites a CSV whose first column is the epoch (`metrics.csv`, `gn_steps.csv`),
/// keeping the header and the rows whose epoch is below `next_epoch`, byte for byte.
pub(super) fn truncate_metrics_csv(path: impl AsRef<Path>, next_epoch: usize) -> io::Result<()> {
    let text = std::fs::read_to_string(&path)?;
    let mut kept = String::with_capacity(text.len());
    let mut lines = text.lines();
    // the header is always kept
    if let Some(line) = lines.next() {
        kept.push_str(line);
        kept.push('\n');
    }
    for (i, line) in lines.enumerate() {
        let epoch: usize = line
            .split(',')
            .next()
            .unwrap_or("")
            .parse()
            .map_err(|_| unparsed(i, "epoch"))?;
        if epoch < next_epoch {
            kept.push_str(line);
            kept.push('\n');
        }
    }
    std::fs::write(path, kept)
}

impl RunDir {
    /// Appends one epoch's row to `metrics.csv`, writing the header first if the file is
    /// new: the file's only writer. Training calls this after every epoch (`train`), so
    /// a run that stops early keeps the rows of its finished epochs.
    ///
    /// # Errors
    /// If the file can't be opened or written.
    pub fn append_metrics(&self, m: &EpochMetrics) -> io::Result<()> {
        append_metrics_row(self.path.join(METRICS_CSV), m)
    }

    /// Drops the rows of `metrics.csv` for epochs `next_epoch` and later, keeping the
    /// others byte for byte: a resumed run calls this before training on from its
    /// checkpoint, so the epochs after it are not listed twice.
    ///
    /// # Errors
    /// If the file can't be read or written, or a row's epoch doesn't parse
    /// ([`io::ErrorKind::InvalidData`]).
    pub fn truncate_metrics(&self, next_epoch: usize) -> io::Result<()> {
        truncate_metrics_csv(self.path.join(METRICS_CSV), next_epoch)
    }

    /// Reads `metrics.csv`, one [`EpochMetrics`] per row.
    ///
    /// # Errors
    /// I/O errors from opening or reading the file, and [`io::ErrorKind::InvalidData`]
    /// naming the line for a row with missing or unparsable fields.
    pub fn metrics(&self) -> io::Result<Vec<EpochMetrics>> {
        read_metrics_csv(self.path.join(METRICS_CSV))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_round_trips() {
        let metrics = vec![
            EpochMetrics {
                epoch: 0,
                train_mse: 0.5,
                train_l2: 0.3,
                test_l2: 0.4,
                current_lr: 1e-3,
                epoch_time_s: Some(1.5),
            },
            EpochMetrics {
                epoch: 1,
                train_mse: 0.25,
                train_l2: 0.15,
                test_l2: 0.2,
                current_lr: 5e-4,
                epoch_time_s: None,
            },
        ];

        let path = std::env::temp_dir().join("sciml_rs_metrics_round_trip.csv");
        std::fs::remove_file(&path).ok();
        for m in &metrics {
            append_metrics_row(&path, m).unwrap();
        }
        let read = read_metrics_csv(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!(read.len(), 2);
        assert_eq!(read[1].epoch, 1);
        assert!((read[0].train_mse - 0.5).abs() < 1e-9);
        assert!((read[1].current_lr - 5e-4).abs() < 1e-12);
        assert_eq!(read[0].epoch_time_s, Some(1.5));
        assert_eq!(read[1].epoch_time_s, None);
    }

    // phase 5 T4: runs written before the epoch_time_s column still read
    #[test]
    fn read_metrics_csv_reads_old_five_and_new_six_columns() {
        let path = std::env::temp_dir().join("sciml_rs_metrics_five_six.csv");
        std::fs::write(
            &path,
            "epoch,train_mse,train_l2,test_l2,current_lr\n0,0.5,0.3,0.4,0.001\n",
        )
        .unwrap();
        let old = read_metrics_csv(&path).unwrap();
        std::fs::write(
            &path,
            "epoch,train_mse,train_l2,test_l2,current_lr,epoch_time_s\n0,0.5,0.3,0.4,0.001,11.25\n",
        )
        .unwrap();
        let new = read_metrics_csv(&path).unwrap();
        std::fs::remove_file(&path).ok();

        assert_eq!((old[0].test_l2, old[0].epoch_time_s), (0.4, None));
        assert_eq!((new[0].test_l2, new[0].epoch_time_s), (0.4, Some(11.25)));
    }

    #[test]
    fn read_metrics_csv_reports_malformed_row_with_line_number() {
        let path = std::env::temp_dir().join("sciml_rs_metrics_malformed.csv");
        std::fs::write(
            &path,
            "epoch,train_mse,train_l2,test_l2,current_lr\n0,0.5,0.3,0.4,0.001\n1,0.25,oops,0.2,0.0005\n",
        )
        .unwrap();
        let err = read_metrics_csv(&path).unwrap_err();
        std::fs::remove_file(&path).ok();

        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(err.to_string(), "line 3: could not parse train_l2");
    }

    #[test]
    fn read_metrics_csv_reports_short_row() {
        let path = std::env::temp_dir().join("sciml_rs_metrics_short.csv");
        std::fs::write(
            &path,
            "epoch,train_mse,train_l2,test_l2,current_lr\n0,0.5\n",
        )
        .unwrap();
        let err = read_metrics_csv(&path).unwrap_err();
        std::fs::remove_file(&path).ok();

        assert_eq!(err.to_string(), "line 2: expected 5 or 6 fields, got 2");
    }

    // phase 9 T1: a resumed run drops the rows after its checkpoint
    #[test]
    fn truncate_keeps_the_header_and_earlier_rows_verbatim() {
        let path = std::env::temp_dir().join("sciml_rs_metrics_truncate.csv");
        let head = "epoch,train_mse,train_l2,test_l2,current_lr,epoch_time_s\n\
                    0,0.5,0.3,0.4,0.001,1.5\n1,0.25,0.15,0.2,0.0005,\n";
        std::fs::write(&path, format!("{head}2,0.125,0.1,0.1,0.0001,1.25\n")).unwrap();
        truncate_metrics_csv(&path, 2).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), head);
        std::fs::write(&path, format!("{head}x,1,1,1,1,1\n")).unwrap();
        let err = truncate_metrics_csv(&path, 2).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert_eq!(err.to_string(), "line 4: could not parse epoch");
    }

    // replication CP1.5: the one CSV-by-column reader
    #[test]
    fn read_columns_by_name_with_empty_and_missing_fields_none() {
        let path =
            std::env::temp_dir().join(format!("sciml_rs_read_columns_{}.csv", std::process::id()));
        std::fs::write(&path, "a,b,c\n1,,3\n4,5\n6,x,7\n").unwrap();
        let err = read_columns::<usize, 2>(&path, ["c", "b"]).unwrap_err();
        assert_eq!(err.to_string(), "line 4: could not parse b");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        std::fs::write(&path, "a,b,c\n1,,3\n4,5\n").unwrap();
        let rows = read_columns::<f64, 2>(&path, ["c", "b"]).unwrap();
        let none = read_columns::<f64, 1>(&path, ["d"]).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert_eq!(rows, vec![[Some(3.0), None], [None, Some(5.0)]]);
        assert_eq!(none.to_string(), "line 1: no d column");
    }

    // replication CP2.6: an empty or missing field is the parse error
    #[test]
    fn read_required_columns_refuses_empty_fields() {
        let path =
            std::env::temp_dir().join(format!("sciml_rs_required_{}.csv", std::process::id()));
        std::fs::write(&path, "a,b\n1,2\n3,4\n").unwrap();
        let rows = read_required_columns::<usize, 2>(&path, ["b", "a"]).unwrap();
        std::fs::write(&path, "a,b\n1,2\n3,\n").unwrap();
        let empty = read_required_columns::<usize, 2>(&path, ["a", "b"]).unwrap_err();
        std::fs::write(&path, "a,b\n1\n").unwrap();
        let missing = read_required_columns::<usize, 2>(&path, ["a", "b"]).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert_eq!(rows, vec![[2, 1], [4, 3]]);
        assert_eq!(empty.to_string(), "line 3: could not parse b");
        assert_eq!(missing.to_string(), "line 2: could not parse b");
        assert_eq!(empty.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn read_metrics_csv_missing_file_is_not_found() {
        let err = read_metrics_csv("/definitely/not/here/metrics.csv").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }
}
