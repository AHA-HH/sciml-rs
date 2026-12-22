//! CK0.5 (docs/preconditioning/tasks/CK0.5.md): C5, a HODLR matrix of the whole B-sample matrix,
//! and C6, C4's low rank plus a HODLR matrix of what it leaves, against none, C1 and C4 by the
//! rule of K0's gate (D10).

use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, ArrayView2};

use super::batch_tree::{BatchTree, Order};
use super::columns::{self, CAP, worst};
use super::linalg::nystrom_factor;
use super::measure::{Kernels, Record, Store};
use super::rule::{
    ALLOWED, C1_PRODUCTS, COLUMNS, COST_BAR, Contender, FULL_BATCH, Judged, KAPPA_BAR, Point,
    REFRESH, STEP_CAP, c4_products, cheapest, needs_none,
};
use super::system::{Arithmetic, System, cg_under, kappa_under, norm};
use super::tables::{count, over_lambdas, per_lambda, sci, summary, table};
use super::{BATCHES, CG_TOL, LAMBDAS, LEAF, SEED};

/// The ranks k (= p) of `peel`, and larger ones with [`FEW_COLUMNS`] only; each by the worst of
/// [`DRAWS`] seeds.
const RANKS: [usize; 4] = [4, 8, 16, 24];
const LARGER: [usize; 3] = [32, 64, 128];
/// The ranks of the best case, the truncated SVD of every block; one seed.
const BEST: [usize; 8] = [8, 16, 24, 32, 48, 64, 96, 128];
/// The Nyström columns under a rank of [`LARGER`]; 0 is C5.
const FEW_COLUMNS: [usize; 2] = [0, ALLOWED];
const DRAWS: u64 = 3;
/// The λ of [`LAMBDAS`] the gate decides on, and those at which a setting that passes goes on to
/// the next B.
const DECIDING: usize = 1;
const CARRYING: [usize; 2] = [1, 2];
/// The half-decades of the shift that keeps K̂ definite, above the smallest c.
const HALF_DECADES: i32 = 40;
/// The cuts of the rank tables relative to ‖K‖₂, before Bλ for each λ.
const CUTS: [f64; 2] = [1e-2, 1e-4];

/// ℓ of C5, 0, and of C6, C4's allowed ones.
fn every_columns() -> Vec<usize> {
    let c4 = COLUMNS.into_iter().filter(|&l| l <= ALLOWED);
    [0].into_iter().chain(c4).collect()
}

/// How K̂ is made.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Setting {
    order: Order,
    rank: usize,
    /// ℓ, C4's columns; 0 is C5.
    columns: usize,
    /// By the blocks' SVDs in place of `peel`: what the format could do, not a construction.
    best: bool,
}

impl Setting {
    fn all() -> Vec<Self> {
        let every = every_columns();
        let groups: [(&[usize], &[usize], bool); 3] = [
            (&RANKS, &every, false),
            (&LARGER, &FEW_COLUMNS, false),
            (&BEST, &every, true),
        ];
        let mut all = Vec::new();
        for (ranks, columns, best) in groups {
            for &columns in columns {
                for order in Order::ALL {
                    all.extend(ranks.iter().map(|&rank| Self {
                        order,
                        rank,
                        columns,
                        best,
                    }));
                }
            }
        }
        all
    }

    fn draws(&self) -> u64 {
        if self.best { 1 } else { DRAWS }
    }

    /// Without the draw.
    fn key(&self) -> String {
        let how = if self.best { "best" } else { "peel" };
        let (order, k, l) = (self.order.name(), self.rank, self.columns);
        format!("{how}-{order}-{k}-{l}")
    }

    fn label(&self) -> String {
        let arm = match self.columns {
            0 => "C5".to_owned(),
            l => format!("C6, ℓ = {l}"),
        };
        let how = if self.best { ", best case" } else { "" };
        format!("{arm}, {}, k = {}{how}", self.order.name(), self.rank)
    }

    /// A, the construction's batch products at any `b`. For the best case the least the nested (HSS)
    /// construction of Levitt and Martinsson takes, 3k, its blocks being of rank k at most.
    fn products(&self, b: usize, s: usize) -> f64 {
        let hierarchical = match self.best {
            true => 3 * self.rank,
            false => self.order.products(b, s, 2 * self.rank),
        };
        c4_products(self.columns, b) + hierarchical as f64
    }

    /// K̂ of `k`, `b` samples on the s × s grid.
    fn approximate(&self, k: ArrayView2<f64>, b: usize, s: usize, draw: u64) -> Array2<f64> {
        let seed = SEED + draw;
        let tree = BatchTree::new(self.order, b, s);
        // C4's factor at the same draw; no columns for C5.
        let f = match self.columns {
            0 => Array2::zeros((k.nrows(), 0)),
            l => nystrom_factor(k, l, seed),
        };
        let mut approx = f.dot(&f.t());
        let h = if self.best {
            tree.best((&k - &approx).view(), self.rank)
        } else {
            let remainder = |x: Array2<f64>| k.dot(&x) - f.dot(&f.t().dot(&x));
            let (h, products) = tree.peel(self.rank, seed, remainder);
            assert_eq!(products, self.order.products(b, s, 2 * self.rank));
            h
        };
        tree.add_symmetric(&h, &mut approx);
        approx
    }
}

/// The [`Store`]'s first line.
fn settings() -> String {
    format!(
        "# CK0.5 batches={BATCHES:?} lambdas={LAMBDAS:?} leaf={LEAF} draws={DRAWS} cuts={CUTS:?} \
         cg_tol={CG_TOL} cg_cap={CAP} seed={SEED}\n"
    )
}

/// The [`Store`]'s keys: κ and the CG iterations on the residual, plain and without rounding,
fn own_key(b: usize, l: usize, setting: &Setting) -> String {
    format!("{b} {l} {}", setting.key())
}

/// the shift f that keeps K̂ definite,
fn floor_key(b: usize, setting: &Setting) -> String {
    format!("floor {b} {}", setting.key())
}

/// and [`RanksAt`] a level.
fn ranks_key(b: usize, order: Order, level: usize) -> String {
    format!("ranks {b} {} {level}", order.name())
}

/// The ranks at each cut, HODLR's then HSS's.
type RanksAt = [f64; 2 * (CUTS.len() + LAMBDAS.len())];

/// The smallest Bλ₀ 10^(j/2), λ₀ the least λ, that makes `p` positive definite when added.
fn floor(p: &mut System, b: usize) -> f64 {
    let least = LAMBDAS.into_iter().fold(f64::INFINITY, f64::min);
    let shift = |j: i32| b as f64 * least * 10f64.powf(f64::from(j) / 2.0);
    let (mut low, mut high) = (0, HALF_DECADES);
    while low < high {
        let middle = (low + high) / 2;
        if p.try_shift(shift(middle)) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    assert!(low < HALF_DECADES, "no shift makes K̂ definite");
    shift(low)
}

fn has_ranks(store: &Store, b: usize, s: usize) -> bool {
    let last = |order| ranks_key(b, order, BatchTree::new(order, b, s).levels() - 1);
    Order::ALL.iter().all(|&order| store.has(&last(order)))
}

fn measure_ranks(k: &mut System, store: &mut Store, b: usize, s: usize) {
    if has_ranks(store, b, s) {
        return;
    }
    let top = norm(k);
    let cuts: Vec<f64> = CUTS
        .iter()
        .map(|cut| cut * top)
        .chain(LAMBDAS.map(|l| b as f64 * l))
        .collect();
    for order in Order::ALL {
        let tree = BatchTree::new(order, b, s);
        let ranks = tree.ranks(k.matrix().view(), &cuts);
        for (level, at) in ranks.iter().enumerate() {
            store.measure(&ranks_key(b, order, level), || -> RanksAt {
                let all: Vec<f64> = at.iter().flatten().map(|&r| r as f64).collect();
                Record::from_values(&all)
            });
        }
    }
}

/// One draw of `setting` at every λ.
fn measure_draw(
    system: &mut System,
    residual: &Array1<f64>,
    store: &mut Store,
    setting: &Setting,
    (b, s): (usize, usize),
    draw: u64,
) {
    let own = |l| format!("{} {draw}", own_key(b, l, setting));
    if (0..LAMBDAS.len()).all(|l| store.has(&own(l))) {
        return;
    }
    let approx = setting.approximate(system.matrix().view(), b, s, draw);
    let mut p = System::new(approx);
    let floor_key = format!("{} {draw}", floor_key(b, setting));
    store.measure(&floor_key, || [floor(&mut p, b)]);
    let [f] = store.get(&floor_key);
    for (l, lambda) in LAMBDAS.into_iter().enumerate() {
        store.measure(&own(l), || {
            let c = b as f64 * lambda;
            system.shift(c);
            p.shift(f + c);
            let on = |arithmetic| {
                let inverse = |r: &Array1<f64>| p.solve(r.clone());
                cg_under(system, inverse, residual, CAP, arithmetic) as f64
            };
            [
                kappa_under(system, |side, x| p.half(side, x)),
                on(Arithmetic::Plain),
                on(Arithmetic::Reorthogonalised),
            ]
        });
    }
}

/// A run's kernels, CK0.4's measurements of them and this task's.
struct Run {
    kernels: Kernels,
    nystrom: Store,
    store: Store,
}

impl Run {
    fn open(out: &Path, dir: &Path) -> Self {
        assert!(
            dir.join("measurements.tsv").is_file(),
            "{}: run `nystrom` on it first",
            dir.display()
        );
        let own = out.join(dir.file_name().expect("a kernel directory"));
        std::fs::create_dir_all(&own).unwrap_or_else(|e| panic!("create {}: {e}", own.display()));
        let run = Self {
            kernels: Kernels::open(dir),
            nystrom: Store::open(dir, &columns::settings()),
            store: Store::open(&own, &settings()),
        };
        // Panics now, not after hours of measuring, if `nystrom` did not finish.
        for l in 0..LAMBDAS.len() {
            run.rivals(l, Arithmetic::Plain);
            run.rivals(l, Arithmetic::Reorthogonalised);
        }
        run
    }

    /// None, C1 and C4 at the allowed ℓ, with their labels.
    fn rivals(&self, l: usize, arithmetic: Arithmetic) -> (Vec<String>, Vec<Contender>) {
        let arm = |label: String, key: &str, products: &dyn Fn(usize) -> f64| {
            let points = worst(&self.nystrom, l, key, arithmetic);
            (label, Contender::new(points, products))
        };
        let c4 = COLUMNS.into_iter().filter(|&n| n <= ALLOWED).map(|n| {
            let products = move |b| c4_products(n, b);
            arm(format!("C4, ℓ = {n}"), &format!("c4-{n}"), &products)
        });
        [
            arm("none".into(), "none", &|_| 0.0),
            arm("C1".into(), "c1", &|_| C1_PRODUCTS),
        ]
        .into_iter()
        .chain(c4)
        .unzip()
    }

    /// `setting` by its worst draw, over the batches it was measured at.
    fn contender(&self, setting: &Setting, l: usize, arithmetic: Arithmetic) -> Contender {
        let measured = |b: &&usize| self.measured(**b, setting);
        let points = BATCHES.iter().take_while(measured).map(|&b| {
            let draws: Vec<[f64; 3]> = self.store.all(&own_key(b, l, setting));
            Point::worst(draws.iter().map(|&[kappa, plain, exact]| match arithmetic {
                Arithmetic::Plain => (kappa, plain),
                Arithmetic::Reorthogonalised => (kappa, exact),
            }))
        });
        Contender::new(points.collect(), |b| setting.products(b, self.kernels.s))
    }

    fn judge(&self, setting: &Setting, l: usize, arithmetic: Arithmetic) -> Judged {
        let (_, rivals) = self.rivals(l, arithmetic);
        self.contender(setting, l, arithmetic).judge(&rivals)
    }

    fn measured(&self, b: usize, setting: &Setting) -> bool {
        let last = own_key(b, LAMBDAS.len() - 1, setting);
        self.store.has(&format!("{last} {}", setting.draws() - 1))
    }

    /// Whether `setting` meets the conditions at each of the first `i` batches at a λ of
    /// [`CARRYING`]; what was measured beyond them does not enter.
    fn carried(&self, setting: &Setting, i: usize) -> bool {
        let passes = |&l: &usize| {
            let mut arm = self.contender(setting, l, Arithmetic::Plain);
            let measured = arm.points.len() >= i;
            arm.points.truncate(i);
            let judged = arm.judge(&self.rivals(l, Arithmetic::Plain).1);
            measured && !judged.failed.iter().any(|&condition| condition < 3)
        };
        !setting.best && CARRYING.iter().any(passes)
    }

    /// The settings to measure at the i-th batch: all at the first; then those carried, and the
    /// C5 and the C6 of least t at the first and the deciding λ among [`RANKS`].
    fn settings_at(&self, i: usize) -> Vec<Setting> {
        let all = Setting::all();
        if i == 0 {
            return all;
        }
        let first_cost = |x: &Setting| self.contender(x, DECIDING, Arithmetic::Plain).cost(0);
        let least = |c6: bool| {
            let of_kind = all
                .iter()
                .filter(|x| !x.best && RANKS.contains(&x.rank) && (x.columns > 0) == c6);
            *of_kind
                .min_by(|a, b| first_cost(a).total_cmp(&first_cost(b)))
                .expect("a setting")
        };
        let least = [least(false), least(true)];
        all.into_iter()
            .filter(|x| least.contains(x) || self.carried(x, i))
            .collect()
    }

    fn measure(&mut self) {
        let s = self.kernels.s;
        for (i, b) in BATCHES.into_iter().enumerate() {
            let settings = self.settings_at(i);
            if has_ranks(&self.store, b, s) && settings.iter().all(|x| self.measured(b, x)) {
                continue;
            }
            let mut system = System::new(self.kernels.batch_matrix(b));
            measure_ranks(&mut system, &mut self.store, b, s);
            let residual = self.kernels.residual(b);
            for setting in &settings {
                for draw in 0..setting.draws() {
                    let at = (b, s);
                    measure_draw(&mut system, &residual, &mut self.store, setting, at, draw);
                }
            }
        }
    }
}

/// Measures each kernel directory, one after the other, into `out/<its name>/`, and writes
/// `out/tables.md`.
pub fn hierarchical(out: &Path, dirs: &[PathBuf]) {
    let mut runs: Vec<Run> = dirs.iter().map(|dir| Run::open(out, dir)).collect();
    runs.iter_mut().for_each(Run::measure);
    let mut md = verdicts(&runs, Arithmetic::Plain);
    md += "\nThe same rule on the counts without rounding, which does not decide, on the settings the \
           plain counts carried to every B:\n";
    md += &verdicts(&runs, Arithmetic::Reorthogonalised);
    md += &rivals_table(&runs);
    md += &growth_table(&runs);
    md += &nested_table(&runs);
    md += &ranks_table(&runs);
    for run in &runs {
        md += &first_batch_table(run);
    }
    let path = out.join("tables.md");
    std::fs::write(&path, md).expect("write the tables");
    println!("wrote {}", path.display());
}

/// Per arm and λ, the runs that need a preconditioner and that some setting serves.
fn verdicts(runs: &[Run], arithmetic: Arithmetic) -> String {
    let mut md = String::new();
    for (arm, c6) in [("C5", false), ("C6", true)] {
        for (l, lambda) in LAMBDAS.into_iter().enumerate() {
            let needing: Vec<&Run> = runs
                .iter()
                .filter(|run| !needs_none(&run.rivals(l, arithmetic).1[0].points))
                .collect();
            let settings = Setting::all().into_iter().filter(|x| !x.best);
            let settings: Vec<Setting> = settings.filter(|x| (x.columns > 0) == c6).collect();
            let serves = |run: &&&Run| {
                let mut each = settings.iter().map(|x| run.judge(x, l, arithmetic));
                each.any(|judged| judged.serves())
            };
            let served = needing.iter().filter(serves).count();
            let n = needing.len();
            let gate = match l == DECIDING && n > 0 {
                true if served == n => ": **it joins D3's arms**",
                true => ": **it does not join D3's arms**",
                false => "",
            };
            md += &format!(
                "- {arm}, λ = {lambda:e}: serves {served} of the {n} runs that need a \
                 preconditioner{gate}.\n"
            );
        }
    }
    md
}

fn rivals_table(runs: &[Run]) -> String {
    let mut rows = Vec::new();
    for run in runs {
        for (l, lambda) in LAMBDAS.into_iter().enumerate() {
            let (labels, rivals) = run.rivals(l, Arithmetic::Plain);
            for (i, b) in BATCHES.into_iter().enumerate() {
                let best = cheapest(&rivals, i);
                let (rival, t) = (&rivals[best], rivals[best].cost(i));
                rows.push(format!(
                    "`{}` | {lambda:e} | {b} | {} | {} | {} | {t:.1} | {}",
                    run.kernels.run,
                    labels[best],
                    sci(rival.points[i].kappa),
                    count(rival.points[i].cg),
                    count(COST_BAR * t * REFRESH)
                ));
            }
        }
    }
    let text = format!(
        "From CK0.4's counts, by the worst draw: the cheapest of none, C1 and C4 at ℓ ≤ {ALLOWED}, t its \
         CG iterations plus a {REFRESH}th of its construction's products; and the products a \
         construction may take under condition 2 if CG then took no iteration."
    );
    let columns = "run | λ | B | rival | κ | CG | t | products left";
    table("The rivals", &text, columns, rows)
}

fn growth_table(runs: &[Run]) -> String {
    let mut rows = Vec::new();
    for run in runs {
        let all = Setting::all().into_iter();
        for setting in all.filter(|x| run.measured(BATCHES[1], x)) {
            for (l, lambda) in LAMBDAS.into_iter().enumerate() {
                let arm = run.contender(&setting, l, Arithmetic::Plain);
                let judged = run.judge(&setting, l, Arithmetic::Plain);
                let over_b = |show: &dyn Fn(usize) -> String| {
                    let cells: Vec<String> = (0..arm.points.len()).map(show).collect();
                    cells.join(" / ")
                };
                let shift = |i: usize| {
                    let b = BATCHES[i];
                    let draws: Vec<[f64; 1]> = run.store.all(&floor_key(b, &setting));
                    let largest = draws.iter().fold(0.0, |m, f| f64::max(m, f[0]));
                    sci(largest / (b as f64 * lambda))
                };
                let full = judged.full.map_or("– | –".to_owned(), |(n, ratio)| {
                    format!("{} | {ratio:.2}", count(n))
                });
                rows.push(format!(
                    "`{}` | {} | {lambda:e} | {} | {} | {} | {} | {} | {:.2} | {full} | {}",
                    run.kernels.run,
                    setting.label(),
                    over_b(&|i| count(arm.products[i])),
                    over_b(&shift),
                    over_b(&|i| sci(arm.points[i].kappa)),
                    over_b(&|i| count(arm.points[i].cg)),
                    sci(judged.kappa_ratio),
                    judged.cost_ratio,
                    judged.outcome()
                ));
            }
        }
    }
    let text = format!(
        "By the worst draw, over the measured B of {BATCHES:?}: on each run the C5 and the C6 of least t \
         among k ≤ 24 at λ = {:e} and B = {}, and every setting that passes 1 and 2 there at a λ below 1e-2, to the \
         last B it was carried to. f/(Bλ) above 1: K̂ + cI is indefinite. The conditions: \
         1, κ(arm)/κ(rival) ≤ {KAPPA_BAR} at every B; 2, t(arm)/t(rival) ≤ {COST_BAR} at every B; 3, at \
         B = {FULL_BATCH}, at most {STEP_CAP} iterations and 2.",
        LAMBDAS[DECIDING], BATCHES[0]
    );
    let columns = "run | arm | λ | products | f/(Bλ) | κ | CG | largest κ(arm)/κ(rival) | \
                   largest t(arm)/t(rival) | CG at B = 100 | t(arm)/t(rival) at B = 100 | outcome";
    table("C5 and C6 as B grows", &text, columns, rows)
}

/// Plan item 5: whether a nested construction could serve, by the best case at the first B.
fn nested_table(runs: &[Run]) -> String {
    let mut rows = Vec::new();
    for run in runs {
        for columns in every_columns() {
            for order in Order::ALL {
                let all = Setting::all().into_iter();
                let of_kind = all.filter(|x| x.best && x.columns == columns && x.order == order);
                let judged = of_kind.map(|x| (x, run.judge(&x, DECIDING, Arithmetic::Plain)));
                let least = judged
                    .filter(|(_, judged)| judged.kappa_ratio <= KAPPA_BAR)
                    .min_by(|a, b| a.1.cost_ratio.total_cmp(&b.1.cost_ratio));
                rows.push(match least {
                    None => format!(
                        "`{}` | {columns} | {} | none | | | |",
                        run.kernels.run,
                        order.name()
                    ),
                    Some((x, judged)) => {
                        let arm = run.contender(&x, DECIDING, Arithmetic::Plain);
                        format!(
                            "`{}` | {columns} | {} | {} | {} | {} | {} | {:.2}",
                            run.kernels.run,
                            order.name(),
                            x.rank,
                            count(arm.products[0]),
                            sci(judged.kappa_ratio),
                            count(arm.points[0].cg),
                            judged.cost_ratio
                        )
                    }
                });
            }
        }
    }
    let text = format!(
        "At B = {} and λ = {:e}, with every block's truncated SVD and 3k products beside C4's, the \
         least Levitt and Martinsson's nested construction takes: of k ∈ {BEST:?} meeting condition 1, \
         the one of least t; \"none\" if none of these k does. Above {COST_BAR} in the last column even \
         exact truncations fail condition 2 at this B: strong evidence against such a construction, \
         not a proof, since the best blocks need not give the fewest iterations. At or below, it is \
         not ruled out.",
        BATCHES[0], LAMBDAS[DECIDING]
    );
    let columns =
        "run | ℓ | tree | k | products | κ(best case)/κ(rival) | CG | t(best case)/t(rival)";
    table(
        "Whether a nested construction could serve",
        &text,
        columns,
        rows,
    )
}

fn ranks_table(runs: &[Run]) -> String {
    let relative = CUTS.map(|cut| format!("{cut:e}‖K‖"));
    let shifts = LAMBDAS.map(|l| format!("Bλ, λ = {l:e}"));
    let cuts = [&relative[..], &shifts].concat();
    let mut rows = Vec::new();
    for run in runs {
        for b in BATCHES {
            for order in Order::ALL {
                let levels = (0..).map(|level| ranks_key(b, order, level));
                let levels: Vec<RanksAt> = levels
                    .take_while(|key| run.store.has(key))
                    .map(|key| run.store.get(&key))
                    .collect();
                let cells = (0..cuts.len()).map(|cut| {
                    let ranks = |offset: usize| {
                        let each: Vec<String> =
                            levels.iter().map(|at| count(at[offset + cut])).collect();
                        each.join(" ")
                    };
                    format!("{}; {}", ranks(0), ranks(cuts.len()))
                });
                let cells: Vec<String> = cells.collect();
                rows.push(format!(
                    "`{}` | {b} | {} | {}",
                    run.kernels.run,
                    order.name(),
                    cells.join(" | ")
                ));
            }
        }
    }
    let text = "From dense: per level, coarsest first, the most singular values above the cut of an \
                off-diagonal block (HODLR); after the semicolon, of a child cluster's whole \
                off-diagonal row (HSS).";
    let columns = format!("run | B | tree | {}", cuts.join(" | "));
    table("Ranks of the batch matrix", text, &columns, rows)
}

fn first_batch_table(run: &Run) -> String {
    let b = BATCHES[0];
    let rows = Setting::all().into_iter().map(|setting| {
        let draws = |l| run.store.all::<[f64; 3]>(&own_key(b, l, &setting));
        let cells = |what: usize, show: fn(f64) -> String| {
            over_lambdas(|l| summary(draws(l).iter().map(|d| d[what]), show), " | ")
        };
        let floors: Vec<[f64; 1]> = run.store.all(&floor_key(b, &setting));
        let floors = floors.iter().map(|f| f[0] / (b as f64 * LAMBDAS[DECIDING]));
        let products = count(setting.products(b, run.kernels.s));
        format!(
            "{} | {products} | {} | {} | {} | {}",
            setting.label(),
            summary(floors, sci),
            cells(0, sci),
            cells(1, count),
            cells(2, count)
        )
    });
    let text = format!(
        "Every setting at B = {b}: the construction's batch products; f/(Bλ) at λ = {:e}, above 1 where \
         K̂ + cI is indefinite; κ; CG on the residual, plain and without rounding, {CAP} the cap. The \
         geometric mean and the range over {DRAWS} seeds. \"Best case\": the blocks' truncated SVDs in \
         place of `peel`, one seed, with 3k products, the least of the nested construction above.",
        LAMBDAS[DECIDING]
    );
    let columns = format!(
        "arm | products | f/(Bλ) | {} | {} | {}",
        per_lambda("κ"),
        per_lambda("CG"),
        per_lambda("CG without rounding")
    );
    let title = format!("C5 and C6 at B = {b}: `{}`", run.kernels.run);
    table(&title, &text, &columns, rows.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_floor_is_the_least_half_decade_that_makes_it_definite() {
        let w = Array1::from(vec![3.0, -2e-3, 1.0]);
        let mut p = System::new(Array2::from_diag(&w));
        // 4e-8 · 10^(j/2): 1.26e-3 at j = 9, 4e-3 at j = 10.
        assert!((floor(&mut p, 4) / 4e-3 - 1.0).abs() < 1e-12);
        let mut p = System::new(Array2::eye(3));
        assert!((floor(&mut p, 4) / 4e-8 - 1.0).abs() < 1e-12);
    }

    /// A run with made-up measurements: plain CG takes 200 iterations at every B, C1 and C4 no
    /// fewer; every setting of C5 and C6 takes `cg(setting, i)` at the i-th batch, NaN where it
    /// was not measured.
    fn made_up(name: &str, cg: impl Fn(&Setting, usize) -> f64) -> Run {
        made_up_with(name, |_| 1e2, cg)
    }

    /// The same with κ given per setting; none, C1 and C4 have 1e8.
    fn made_up_with(
        name: &str,
        kappa: impl Fn(&Setting) -> f64,
        cg: impl Fn(&Setting, usize) -> f64,
    ) -> Run {
        let dir = std::env::temp_dir().join(format!("ntk_{name}_{}_s32", std::process::id()));
        let own = dir.join("own");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&own).unwrap();
        let mut run = Run {
            kernels: Kernels::open(&dir),
            nystrom: Store::open(&dir, &columns::settings()),
            store: Store::open(&own, &settings()),
        };
        for (i, b) in BATCHES.into_iter().enumerate() {
            for l in 0..LAMBDAS.len() {
                for arm in ["none 0", "c1 0", "c4-50 0", "c4-100 0", "c4-200 0"] {
                    let key = format!("{b} {l} {arm}");
                    run.nystrom.measure(&key, || [1e8, 200.0, 0.0, 0.0]);
                }
                for setting in Setting::all() {
                    let n = cg(&setting, i);
                    for draw in (0..setting.draws()).filter(|_| !n.is_nan()) {
                        let key = format!("{} {draw}", own_key(b, l, &setting));
                        run.store.measure(&key, || [kappa(&setting), n, n]);
                        let key = format!("{} {draw}", floor_key(b, &setting));
                        run.store.measure(&key, || [1e-8]);
                    }
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        run
    }

    const FIRST: Setting = Setting {
        order: Order::Longest,
        rank: 4,
        columns: 0,
        best: false,
    };

    /// What a setting did at a later B neither takes it out of those carried there nor out of the
    /// table.
    #[test]
    fn a_setting_is_carried_by_the_smaller_batches_only() {
        // t is the count plus 16, 17.6 and 19.2 at k = 4: the last B fails condition 2.
        let run = made_up("carried", |x, i| match (*x == FIRST, i) {
            (true, 2) => 150.0,
            (true, _) => 5.0,
            (false, 0) => 190.0,
            _ => f64::NAN,
        });
        assert_eq!(
            [1, 2, 3].map(|i| run.carried(&FIRST, i)),
            [true, true, false]
        );
        assert!(run.settings_at(1).contains(&FIRST) && run.settings_at(2).contains(&FIRST));
        let md = growth_table(&[run]);
        assert_eq!(md.matches("C5, longest, k = 4 |").count(), LAMBDAS.len());
        assert!(md.contains("5 / 5 / 150") && md.contains("fails 2, 3"));
    }

    #[test]
    fn every_setting_that_can_serve_has_all_draws() {
        let all = Setting::all();
        assert!(all.iter().all(|x| x.best || x.draws() == DRAWS));
        let best = all.iter().find(|x| x.best).unwrap();
        let run = made_up("best", |_, _| 1.0);
        assert!(!run.carried(best, 1) && run.carried(&FIRST, 3));
    }

    /// The least t among the best cases that meet condition 1, at 3k products.
    #[test]
    fn the_nested_bound_asks_for_condition_one() {
        // C5 meets condition 1 from k = 64 on, C6 nowhere.
        let kappa = |x: &Setting| match (x.columns, x.rank >= 64) {
            (0, true) => 1e2,
            _ => 1e8,
        };
        let run = made_up_with("nested", kappa, |_, _| 10.0);
        let md = nested_table(&[run]);
        let of = |cells: &str| md.lines().filter(|l| l.contains(cells)).count();
        // (10 + 192/10)/200.
        assert_eq!(of("| 64 | 192 | 1.00e-6 | 10 | 0.15 |"), 2);
        assert_eq!(of("| none |"), 6);
    }

    /// An arm joins only if some setting serves every run.
    #[test]
    fn the_verdict_asks_for_every_run() {
        let only_c5 = |x: &Setting, _| if x.columns == 0 { 5.0 } else { 190.0 };
        let good = || made_up("verdict", only_c5);
        let md = verdicts(&[good()], Arithmetic::Plain);
        assert!(md.contains("C5, λ = 1e-5: serves 1 of the 1 runs"));
        assert_eq!(md.matches("**it joins D3's arms**").count(), 1);
        assert_eq!(md.matches("**it does not join D3's arms**").count(), 1);
        let bad = made_up("verdict", |_, _| 190.0);
        let md = verdicts(&[good(), bad], Arithmetic::Plain);
        assert!(md.contains("C5, λ = 1e-5: serves 1 of the 2 runs"));
        assert_eq!(md.matches("**it does not join D3's arms**").count(), 2);
    }

    #[test]
    fn settings_have_keys_of_their_own() {
        let all = Setting::all();
        let mut keys: Vec<String> = all.iter().map(Setting::key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), all.len());
        assert_eq!(all.len(), 2 * (4 * 4 + 3 * 2 + 8 * 4));
    }
}
