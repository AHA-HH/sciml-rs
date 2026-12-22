//! The measurements' tables, in Markdown.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::linalg::{Approx, Arm, PerShift, affordable, tree};
use super::measure::{BATCH_COLUMNS, Kernels, OTHERS, Ranks, Spectrum, Store};
use super::{BUDGET, LAMBDAS, LEAF, SAMPLES, SWEEP, SWEEP_OVERSAMPLING, TOLERANCES};

/// Every kernel directory with its measurements.
type Measured = [(Kernels, Store)];

pub fn tables(out: &Path, dirs: &[PathBuf]) {
    let measured: Vec<(Kernels, Store)> = dirs
        .iter()
        .map(|d| {
            let kernels = Kernels::open(d);
            let store = kernels.measure();
            (kernels, store)
        })
        .collect();
    let mut md = [
        spectra(&measured),
        ranks(&measured),
        peel_errors(&measured),
        budget(&measured),
        between_samples(&measured),
    ]
    .concat();
    for (k, store) in &measured {
        md += &sample_arms(k, store);
    }
    md += &gate(&measured);
    md += &against_c1(&measured);
    for (k, store) in measured.iter().filter(|m| m.1.has("batch none")) {
        md += &batch_arms(k, store);
    }
    std::fs::write(out, md).expect("write the tables");
    println!("wrote {}", out.display());
}

pub fn sci(x: f64) -> String {
    format!("{x:.2e}")
}

pub fn count(x: f64) -> String {
    format!("{x:.0}")
}

fn geometric_mean(values: &[f64]) -> f64 {
    (values.iter().map(|v| v.ln()).sum::<f64>() / values.len() as f64).exp()
}

fn largest(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// The geometric mean of `values` and, if they differ, their range.
pub fn summary(values: impl IntoIterator<Item = f64>, show: impl Fn(f64) -> String) -> String {
    let values: Vec<f64> = values.into_iter().collect();
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = largest(values.iter().copied());
    if lo == hi {
        return show(lo);
    }
    format!(
        "{} [{}, {}]",
        show(geometric_mean(&values)),
        show(lo),
        show(hi)
    )
}

/// A Markdown table; `columns` and every row are cells already joined by " | ".
pub fn table(title: &str, text: &str, columns: &str, rows: Vec<String>) -> String {
    let rule = " --- |".repeat(columns.split(" | ").count());
    let mut md = format!("\n### {title}\n\n");
    if !text.is_empty() {
        write!(md, "{text}\n\n").unwrap();
    }
    write!(md, "| {columns} |\n|{rule}\n").unwrap();
    for row in rows {
        writeln!(md, "| {row} |").unwrap();
    }
    md
}

/// A row per kernel directory: its run and s, then `row`'s cells.
fn each(measured: &Measured, row: impl Fn(&Kernels, &Store) -> String) -> Vec<String> {
    measured
        .iter()
        .map(|(k, st)| format!("`{}` | {} | {}", k.run, k.s, row(k, st)))
        .collect()
}

/// Columns of one measure per λ.
pub fn per_lambda(what: &str) -> String {
    LAMBDAS.map(|l| format!("{what}, λ = {l:e}")).join(" | ")
}

/// The cells of `value(l)` over λ's index, joined by `between`.
pub fn over_lambdas(value: impl Fn(usize) -> String, between: &str) -> String {
    let cells: Vec<String> = (0..LAMBDAS.len()).map(value).collect();
    cells.join(between)
}

/// Cells of one measure per λ, `value(l)` its values over the samples.
fn lambda_cells(value: impl Fn(usize) -> Vec<f64>, show: impl Fn(f64) -> String) -> String {
    let cells: Vec<String> = (0..LAMBDAS.len())
        .map(|l| summary(value(l), &show))
        .collect();
    cells.join(" | ")
}

/// Cells of κ per λ, then of the CG iterations.
fn conditioning_cells(samples: &[&PerShift]) -> String {
    format!(
        "{} | {}",
        lambda_cells(|l| samples.iter().map(|p| p.kappa[l]).collect(), sci),
        lambda_cells(|l| samples.iter().map(|p| p.cg[l]).collect(), count)
    )
}

fn spectra(measured: &Measured) -> String {
    let rows = each(measured, |_, store| {
        let spectra: Vec<Spectrum> = store.all("spectrum");
        let decay =
            (1..5).map(|i| summary(spectra.iter().map(|x| x.top[i].max(0.0) / x.top[0]), sci));
        format!(
            "{} | {} | {}",
            summary(spectra.iter().map(|x| x.top[0]), sci),
            decay.collect::<Vec<_>>().join(" | "),
            lambda_cells(|l| spectra.iter().map(|x| x.above[l]).collect(), count)
        )
    });
    let columns = format!(
        "run | s | λ₁ | λ₁₀/λ₁ | λ₁₀₀/λ₁ | λ₁₀₀₀/λ₁ | λ_n/λ₁ | {}",
        per_lambda("eigenvalues above Bλ")
    );
    table("Spectra of Kᵢ", "", &columns, rows)
}

fn ranks(measured: &Measured) -> String {
    let mut rows = Vec::new();
    for (t, tol) in TOLERANCES.iter().enumerate() {
        rows.extend(each(measured, |k, store| {
            let ranks: Vec<Ranks> = store.all("ranks");
            let at = || ranks.iter().map(|r| &r.by_tol[t]);
            let by_level: Vec<f64> = (0..tree(k.s).levels())
                .map(|l| largest(at().map(|r| r.block[l])))
                .collect();
            let list: Vec<String> = by_level.iter().map(f64::to_string).collect();
            format!(
                "{tol:e} | {} | {} | {} | {}",
                largest(by_level.iter().copied()),
                list.join(", "),
                largest(at().flat_map(|r| r.norm.iter().copied())),
                summary(at().map(|r| r.error), sci)
            )
        }));
    }
    let text = format!(
        "Kᵢ on a cluster tree with leaves of {LEAF} points: the largest rank over blocks and \
         samples, each block's singular values cut at tol times its own largest, or at tol · \
         ‖K‖₂. The error is the first cut's, relative, in the Frobenius norm."
    );
    let columns =
        "run | s | tol | max rank | by level, coarsest first | max rank at tol · ‖K‖₂ | error";
    table("HODLR ranks", &text, columns, rows)
}

fn peel_errors(measured: &Measured) -> String {
    let rows = each(measured, |_, store| {
        let ranks: Vec<Ranks> = store.all("ranks");
        let mean = |error: &dyn Fn(&Ranks) -> f64| {
            sci(geometric_mean(&ranks.iter().map(error).collect::<Vec<_>>()))
        };
        let cell = |i: usize| {
            format!(
                "{} / {} / {}",
                mean(&|r| r.peel_fixed[i]),
                mean(&|r| r.peel_equal[i]),
                mean(&|r| r.from_dense[i])
            )
        };
        (0..SWEEP.len()).map(cell).collect::<Vec<_>>().join(" | ")
    });
    let text = format!(
        "Relative Frobenius errors of Kᵢ at rank k in every block: `peel` with p = \
         {SWEEP_OVERSAMPLING} / `peel` with p = k / `from_dense`; geometric means over the samples."
    );
    let columns = format!(
        "run | s | {}",
        SWEEP.map(|r| format!("k = {r}")).join(" | ")
    );
    table("`peel` against `from_dense`", &text, &columns, rows)
}

fn budget(measured: &Measured) -> String {
    let mut grids: Vec<usize> = measured.iter().map(|m| m.0.s).collect();
    grids.sort_unstable();
    grids.dedup();
    let rows = grids.iter().flat_map(|&s| {
        (1..SAMPLES).map(move |b| {
            let (k, p) = affordable(s, b);
            let used = b * (2 * (k + p) * tree(s).levels() + LEAF);
            format!("{s} | {b} | {} | {k} | {p} | {used}", BUDGET / b)
        })
    });
    let text = format!(
        "2(k + p)·levels + {LEAF} products with a mean of b samples cost b times as many \
         single-sample products; the largest k + p within {BUDGET} of those, halved."
    );
    let columns =
        "s | samples per probe b | products with the mean | k | p | single-sample products";
    table("What the budget buys", &text, columns, rows.collect())
}

fn between_samples(measured: &Measured) -> String {
    let rows = each(measured, |_, store| {
        let spread: Vec<[f64; 2]> = store.all("spread");
        let cross: Vec<[f64; 1]> = store.all("cross");
        format!(
            "{} | {} | {}",
            summary(spread.iter().map(|x| x[0]), sci),
            summary(spread.iter().map(|x| x[1]), |x| format!("{x:.4}")),
            summary(cross.iter().map(|x| x[0]), sci)
        )
    });
    let text = "i ≠ j, Frobenius norms; the cosine is ⟨Kᵢ, Kⱼ⟩ / (‖Kᵢ‖‖Kⱼ‖), 1 for kernels equal \
                up to scale; the last column is the size of the cross-sample block Kᵢⱼ.";
    let columns = "run | s | ‖Kᵢ − Kⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖) | cosine | ‖Kᵢⱼ‖ / √(‖Kᵢ‖‖Kⱼ‖)";
    table("Between samples", text, columns, rows)
}

/// Two rows per arm (label, key), one per shift of P, after `none`'s row.
fn arms_table(title: &str, none: String, store: &Store, arms: &[(String, String)]) -> String {
    let mut rows = vec![none];
    for (label, key) in arms {
        let samples: Vec<Arm> = store.all(key);
        for (shift, of) in SHIFTS {
            let cells = conditioning_cells(&samples.iter().map(of).collect::<Vec<_>>());
            rows.push(format!("{label} | {shift} | {cells}"));
        }
    }
    let columns = format!(
        "preconditioner | shift of P | {} | {}",
        per_lambda("κ"),
        per_lambda("CG")
    );
    table(title, "", &columns, rows)
}

/// The part of an [`Arm`] measured with one shift of P.
type AtShift = fn(&Arm) -> &PerShift;

/// P's two shifts, and the part of an [`Arm`] measured with each.
const SHIFTS: [(&str, AtShift); 2] = [("Bλ", |arm| &arm.plain), ("δ", |arm| &arm.floored)];

fn sample_arms(k: &Kernels, store: &Store) -> String {
    let ((k1, p1), (k3, p3)) = (affordable(k.s, 1), affordable(k.s, OTHERS));
    let columns = BUDGET / OTHERS;
    use Approx::{Exact, Nystrom, Peel, Truncated};
    let arms = [
        ("C1, sine diagonal".into(), "mean sine".into()),
        (
            format!("**C2**, `peel`, b = 1, k = {k1}, p = {p1}"),
            Peel.key("one"),
        ),
        (
            format!("C2, `from_dense`, b = 1, k = {k1}"),
            Truncated.key("one"),
        ),
        ("C2's limit, b = 1".into(), Exact.key("one")),
        (
            format!("C2, `peel`, b = {OTHERS}, k = {k3}, p = {p3}"),
            Peel.key("mean"),
        ),
        (
            format!("C2, `from_dense`, b = {OTHERS}, k = {k3}"),
            Truncated.key("mean"),
        ),
        (format!("C2's limit, b = {OTHERS}"), Exact.key("mean")),
        (
            format!("C2's limit, b = {OTHERS}, scaled to ‖Kᵢ‖"),
            "mean scaled".into(),
        ),
        (format!("C3, `peel`, k = {k1}, p = {p1}"), Peel.key("own")),
        (format!("C3, `from_dense`, k = {k1}"), Truncated.key("own")),
        (
            format!("Nyström, b = 1, {BUDGET} columns"),
            Nystrom.key("one"),
        ),
        (
            format!("Nyström, b = {OTHERS}, {columns} columns"),
            Nystrom.key("mean"),
        ),
        (
            format!("Nyström of Kᵢ, {BUDGET} columns"),
            Nystrom.key("own"),
        ),
    ];
    let spectra: Vec<Spectrum> = store.all("spectrum");
    let none = conditioning_cells(&spectra.iter().map(|x| &x.none).collect::<Vec<_>>());
    let title = format!("κ of Kᵢ + BλI: `{}`, s = {}", k.run, k.s);
    arms_table(&title, format!("C0d, none | | {none}"), store, &arms)
}

/// κ(C1) / κ(`key`) per λ, the two with the shifts of P that `c1` and `arm` take.
fn kappa_ratio(store: &Store, key: &str, c1: AtShift, arm: AtShift) -> String {
    let ratio = |l: usize| {
        let per_sample = (0..SAMPLES).map(|i| {
            let (top, bottom): (Arm, Arm) = (
                store.get(&format!("mean sine {i}")),
                store.get(&format!("{key} {i}")),
            );
            c1(&top).kappa[l] / arm(&bottom).kappa[l]
        });
        per_sample.collect()
    };
    lambda_cells(ratio, sci)
}

fn gate(measured: &Measured) -> String {
    let rows = SHIFTS.iter().flat_map(|&(shift, of)| {
        each(measured, |_, store| {
            format!(
                "{shift} | {}",
                kappa_ratio(store, &Approx::Peel.key("one"), of, of)
            )
        })
    });
    let text = "C2 by `peel` at b = 1, within the budget, both arms with the same rule for P's \
                shift. The gate asks for at least 10.";
    let columns = format!("run | s | shift of P | {}", per_lambda("κ(C1)/κ(C2)"));
    table("The gate's κ bar", text, &columns, rows.collect())
}

/// The other arms against C1, with the approximations' errors.
fn against_c1(measured: &Measured) -> String {
    use Approx::{Exact, Nystrom, Peel, Truncated};
    let [plain, floored] = SHIFTS;
    let arms = [
        ("C2, `peel`, b = 1".to_owned(), Peel.key("one"), plain),
        ("C2's limit, b = 1".into(), Exact.key("one"), plain),
        (
            format!("C2's limit, b = {OTHERS}"),
            Exact.key("mean"),
            plain,
        ),
        (
            format!("C2's limit, b = {OTHERS}, scaled"),
            "mean scaled".into(),
            plain,
        ),
        ("C3, `peel`".into(), Peel.key("own"), plain),
        ("C3, `peel`".into(), Peel.key("own"), floored),
        ("C3, `from_dense`".into(), Truncated.key("own"), floored),
        ("Nyström of Kᵢ".into(), Nystrom.key("own"), plain),
    ];
    let rows = arms.iter().flat_map(|(label, key, (shift, of))| {
        each(measured, |_, store| {
            let delta = (0..SAMPLES).map(|i| {
                let arm: Arm = store.get(&format!("{key} {i}"));
                let spectrum: Spectrum = store.get(&format!("spectrum {i}"));
                arm.delta / spectrum.top[0]
            });
            let ratio = kappa_ratio(store, key, plain.1, *of);
            format!("{label} | {shift} | {} | {ratio}", summary(delta, sci))
        })
    });
    let text = "C1 always with P's shift Bλ, its better one on average; the arm with the \
                shift given. δ = ‖Kᵢ − K̂‖₂ is the error of the arm's approximation.";
    let columns = format!(
        "run | s | arm | shift of P | δ/λ₁ | {}",
        per_lambda("κ(C1)/κ(arm)")
    );
    table("C1 against the other arms", text, &columns, rows.collect())
}

fn batch_arms(k: &Kernels, store: &Store) -> String {
    let arms = [
        ("C1", "batch sine"),
        ("C2, `peel` of K₀", "batch peel"),
        ("C2's limit, the mean kernel", "batch exact mean"),
        ("C3's limit, each Kᵢ", "batch exact own"),
    ];
    let nystrom = [
        (BUDGET, "batch nystrom"),
        (BATCH_COLUMNS, "batch nystrom-budget"),
    ];
    let arms: Vec<(String, String)> = arms
        .map(|(label, key)| (label.into(), key.into()))
        .into_iter()
        .chain(nystrom.map(|(columns, key)| {
            (
                format!(
                    "Nyström of the whole matrix, {columns} columns ({} products)",
                    columns * (1 + SAMPLES) / 2
                ),
                key.into(),
            )
        }))
        .collect();
    let none = conditioning_cells(&[&store.get("batch none")]);
    let title = format!("κ of the {SAMPLES}-sample matrix: `{}`, s = {}", k.run, k.s);
    arms_table(&title, format!("none | | {none}"), store, &arms)
}
