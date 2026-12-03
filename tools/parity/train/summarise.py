"""The table of CM1.8's report from scored run directories (library CM1.8).

Crate runs are `train_poisson` directories (`_neuralop` in the name is arm b; the seed
from `_seed<k>`, else 42), 2.0.0 runs are `train_poisson.py` directories (`config.json`);
each needs its `errors.json` (`predict_poisson` or `poisson_parity score`). Per arm and
library, mean [min–max] over seeds: errors 2, 3 and 4, the final test L², seconds per
epoch (median over epochs 2 to the last), peak memory (`nvidia-smi dmon -o DT -s um`'s
framebuffer, max over the run's time window on its GPU; and torch's own figure), the time
to a test L² ≤ 2e-2 (cumulative `epoch_time_s`), and error 4 per seed. The parity verdict
per arm: the crate's seed-mean error 4 within 10 % of 2.0.0's (decision 2).

    python summarise.py --dmon dmon.log --gpu0 <dirs on GPU 0> --gpu1 <dirs on GPU 1>
"""

import argparse
import csv
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

TARGET = 2e-2
TOLERANCE = 0.10


def metrics(run):
    with (run / "metrics.csv").open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def describe(run):
    """(library, arm, seed, start unix, end unix, torch peak bytes or None)."""
    if (run / "config.json").exists():
        config = json.loads((run / "config.json").read_text())
        costs = json.loads((run / "costs.json").read_text())
        start = config["started_unix"]
        return "2.0.0", config["arm"], config["seed"], start, start + costs["training_time_s"], costs["max_memory_allocated_bytes"]
    # `train_poisson -- 0 129 64 <seed>`: arm a plain, arm b with both tags; nothing else
    name = re.fullmatch(r"poisson_fno_n129_s64_p0(?:_seed(\d+))?(_neuralop_nadamw)?_(\d+)", run.name)
    if name is None:
        raise SystemExit(f"{run}: not a CM1.8 crate run (arm a or b at n 129, s 64, p 0)")
    costs = json.loads((run / "costs.json").read_text())
    start = int(name.group(3))
    end = start + costs["load_time_s"] + costs["training_time_s"]
    arm = "b" if name.group(2) else "a"
    return "crate", arm, int(name.group(1) or 42), start, end, None


def dmon_fb(path):
    """{gpu: [(unix time, framebuffer MiB)]} from `nvidia-smi dmon -o DT -s um`."""
    series, columns = {}, None
    for line in Path(path).read_text().splitlines():
        fields = line.lstrip("#").split()
        if line.startswith("#") and "gpu" in fields:
            columns = fields
            continue
        if line.startswith("#") or columns is None or len(fields) != len(columns):
            continue
        row = dict(zip(columns, fields))
        t = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y%m%d %H:%M:%S").timestamp()
        series.setdefault(int(row["gpu"]), []).append((t, float(row["fb"])))
    return series


def spread(values, fmt="{:.3e}"):
    if any(v is None for v in values) or not values:
        return "–"
    return f"{fmt.format(statistics.mean(values))} [{fmt.format(min(values))}–{fmt.format(max(values))}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmon", type=Path)
    ap.add_argument("--gpu0", type=Path, nargs="*", default=[])
    ap.add_argument("--gpu1", type=Path, nargs="*", default=[])
    args = ap.parse_args()
    fb = dmon_fb(args.dmon) if args.dmon else {}

    rows = {}
    for gpu, runs in ((0, args.gpu0), (1, args.gpu1)):
        for run in runs:
            library, arm, seed, start, end, torch_peak = describe(run)
            m = metrics(run)
            errors = json.loads((run / "errors.json").read_text())
            elapsed, to_target = 0.0, None
            for row in m:
                elapsed += row["epoch_time_s"]
                if row["test_l2"] <= TARGET:
                    to_target = elapsed
                    break
            window = [mib for t, mib in fb.get(gpu, []) if start <= t <= end]
            rows.setdefault((arm, library), []).append({
                "seed": seed,
                "error2": errors["error2"]["mean"],
                "error3": errors["error3"]["mean"],
                "error4": errors["error4"]["mean"],
                "test_l2": m[-1]["test_l2"],
                "s_per_epoch": statistics.median(r["epoch_time_s"] for r in m[1:]) if len(m) > 1 else m[0]["epoch_time_s"],
                "dmon_mib": max(window) if window else None,
                "torch_mib": torch_peak / 2**20 if torch_peak is not None else None,
                "to_target_s": to_target,
            })

    print("| Arm | Library | Seeds | Error 2 | Error 3 | Error 4 | Final test L² | s/epoch | Peak fb (MiB, dmon) | Peak (MiB, torch) | Time to test L² ≤ 2e-2 (s) | Error 4 per seed |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (arm, library), runs in sorted(rows.items()):
        runs.sort(key=lambda r: r["seed"])
        col = lambda k: [r[k] for r in runs]  # noqa: E731
        per_seed = ", ".join(f"{r['seed']}: {r['error4']:.3e}" for r in runs)
        print(
            f"| {arm} | {library} | {len(runs)} | {spread(col('error2'))} | {spread(col('error3'))} | "
            f"{spread(col('error4'))} | {spread(col('test_l2'))} | {spread(col('s_per_epoch'), '{:.2f}')} | "
            f"{spread(col('dmon_mib'), '{:.0f}')} | {spread(col('torch_mib'), '{:.0f}')} | "
            f"{spread(col('to_target_s'), '{:.0f}')} | {per_seed} |"
        )
    print()
    for arm in sorted({a for a, _ in rows}):
        crate, ref = rows.get((arm, "crate")), rows.get((arm, "2.0.0"))
        if not (crate and ref):
            continue
        c = statistics.mean(r["error4"] for r in crate)
        r = statistics.mean(r["error4"] for r in ref)
        verdict = "met" if abs(c - r) <= TOLERANCE * r else "missed"
        print(f"Arm {arm}: crate {c:.4e}, 2.0.0 {r:.4e}, relative difference {(c - r) / r:+.1%}: parity {verdict} (within {TOLERANCE:.0%}).")


if __name__ == "__main__":
    main()
