"""Run matched-budget DSDE variant comparisons on benchmark CSV instances.

Example:
    python experiments/run_comparison.py --smoke
    python experiments/run_comparison.py --instances Ca1-2,3,15 --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
_cache_root = Path(tempfile.gettempdir()) / "reference_repo_plot_cache"
_cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.dsde import run_dsde
from problem import load_instance


VARIANTS = (
    ("DSDE", False, False),
    ("DSDE + EGECS", True, False),
    ("DSDE + EGECS + ES", True, True),
)
DEFAULT_INSTANCE = ROOT / "PlatEMO-2EVRPLDTW" / "Instance" / "Ca1-2,3,15.csv"


def _instance_path(value: str) -> Path:
    candidate = Path(value)
    if candidate.is_file(): return candidate.resolve()
    if candidate.suffix.lower() != ".csv": candidate = candidate.with_suffix(".csv")
    candidate = ROOT / "PlatEMO-2EVRPLDTW" / "Instance" / candidate.name
    if not candidate.is_file(): raise FileNotFoundError(f"Benchmark CSV not found: {value}")
    return candidate


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    grouped = runs.groupby(["instance", "variant"], sort=False)
    summary = grouped.agg(
        runs=("seed", "count"),
        hv_mean=("hv", "mean"), hv_std=("hv", "std"),
        fe_mean=("fe_used", "mean"), fe_min=("fe_used", "min"),
        runtime_mean_sec=("runtime_sec", "mean"),
        cv0_pareto_mean=("cv0_pareto_count", "mean"),
        early_stop_runs=("stopped_early", "sum"),
    ).reset_index()
    summary["hv_std"] = summary["hv_std"].fillna(0.0)
    return summary


def _write_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    summary.to_csv(output_dir / "comparison_summary.csv", index=False)
    lines = ["| Instance | Variant | Runs | HV mean ± std | FE mean (min) | Runtime mean (s) | CV=0 Pareto mean | Early stops |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.instance} | {row.variant} | {row.runs} | "
            f"{row.hv_mean:.6g} ± {row.hv_std:.3g} | {row.fe_mean:.1f} ({row.fe_min}) | "
            f"{row.runtime_mean_sec:.3f} | {row.cv0_pareto_mean:.2f} | {row.early_stop_runs} |"
        )
    (output_dir / "comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_comparison(instance_name, histories, run_rows, output_dir):
    fig, (ax_hv, ax_time) = plt.subplots(1, 2, figsize=(12, 4.6))
    palette = {"DSDE": "#386cb0", "DSDE + EGECS": "#f28e2b",
               "DSDE + EGECS + ES": "#2a9d68"}
    for variant, series in histories.items():
        max_fe = max((int(x[-1]) for x, _ in series if len(x)), default=0)
        if not max_fe: continue
        grid = np.arange(max_fe + 1)
        values = np.full((len(series), len(grid)), np.nan)
        for i, (x, y) in enumerate(series):
            # Curves use recorded FE points, interpolated to an integer FE grid
            # so early-stopped runs contribute their last attained HV onward.
            values[i] = np.interp(grid, x, y, left=y[0], right=y[-1])
        mean = np.nanmean(values, axis=0)
        ax_hv.plot(grid, mean, label=variant, color=palette[variant], linewidth=2)
    ax_hv.set(title=f"{instance_name}: HV vs FE", xlabel="Function evaluations (FE)",
              ylabel="Hypervolume")
    ax_hv.set_xlim(left=0)
    ax_hv.grid(alpha=0.25); ax_hv.legend(frameon=False)

    frame = pd.DataFrame(run_rows)
    stats = frame.groupby("variant", sort=False)["runtime_sec"].agg(["mean", "std"])
    xs = np.arange(len(stats))
    labels = list(stats.index)
    ax_time.bar(xs, stats["mean"], color=[palette[v] for v in labels], alpha=0.9)
    ax_time.errorbar(xs, stats["mean"], yerr=stats["std"].fillna(0), fmt="none",
                     ecolor="#333333", capsize=4)
    ax_time.set_xticks(xs, labels, rotation=15, ha="right")
    ax_time.set(title="Mean runtime", ylabel="Seconds")
    ax_time.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / f"{_safe_name(instance_name)}_hv_fe_runtime.png", dpi=170)
    plt.close(fig)


def _plot_pareto(instance_name, pareto_by_variant, output_dir):
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    palette = {"DSDE": "#386cb0", "DSDE + EGECS": "#f28e2b",
               "DSDE + EGECS + ES": "#2a9d68"}
    for variant, points in pareto_by_variant.items():
        if points:
            arr = np.unique(np.round(np.asarray(points, dtype=float).reshape(-1, 2), 10), axis=0)
            keep = np.ones(len(arr), dtype=bool)
            for i, point in enumerate(arr):
                if np.any(np.all(arr <= point, axis=1) & np.any(arr < point, axis=1)):
                    keep[i] = False
            arr = arr[keep]
            ax.scatter(arr[:, 0], arr[:, 1], label=variant, s=30,
                       alpha=0.72, color=palette[variant])
    ax.set(title=f"{instance_name}: feasible Pareto fronts", xlabel="$f_1$", ylabel="$f_2$")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{_safe_name(instance_name)}_pareto.png", dpi=170)
    plt.close(fig)


def run_comparison(instances, seeds, population_size=24, generations=20,
                   max_fe=None, output_dir=ROOT / "outputs"):
    """Run all three variants with identical seeds and per-run FE budgets."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [_instance_path(str(item)) for item in instances]
    budget = int(max_fe if max_fe is not None else population_size * (generations + 1))
    if budget < population_size: raise ValueError("FE budget must cover initial population")
    run_rows, histories_by_instance, pareto_by_instance = [], {}, {}

    for path in paths:
        instance = load_instance(path)
        name = path.stem
        histories_by_instance[name] = {variant: [] for variant, _, _ in VARIANTS}
        pareto_by_instance[name] = {variant: [] for variant, _, _ in VARIANTS}
        # The algorithm's maturity and generation count correspond to the same
        # configured budget for all variants, including runs ending early.
        gen_budget = max(generations, int(np.ceil(budget / population_size)) - 1)
        for variant, use_egecs, use_es in VARIANTS:
            for seed in seeds:
                result = run_dsde(
                    instance, population_size=population_size, generations=gen_budget,
                    seed=int(seed), use_egecs=use_egecs, use_es=use_es, max_fe=budget,
                )
                archive = [entry for entry in result["archive"] if entry["CV"] == 0.0]
                cv0_count = len(archive)
                run_rows.append({
                    "instance": name, "variant": variant, "seed": int(seed),
                    "hv": result["hv"], "fe_used": result["FE"],
                    "stopped_early": bool(result["stopped_early"]),
                    "runtime_sec": result["runtime_seconds"],
                    "cv0_pareto_count": cv0_count,
                })
                histories_by_instance[name][variant].append(
                    (result["fe_history"], result["hv_history"]))
                pareto_by_instance[name][variant].extend(
                    [[entry["f1"], entry["f2"]] for entry in archive]
                )
                print(f"{name} | {variant} | seed={seed} | FE={result['FE']}/{budget} "
                      f"HV={result['hv']:.6g} | CV=0 Pareto={cv0_count} "
                      f"| {result['runtime_seconds']:.3f}s")

    runs = pd.DataFrame(run_rows, columns=[
        "instance", "variant", "seed", "hv", "fe_used", "stopped_early",
        "runtime_sec", "cv0_pareto_count",
    ])
    runs.to_csv(output_dir / "comparison_runs.csv", index=False)
    summary = _summary_table(runs)
    _write_summary(summary, output_dir)
    for name in histories_by_instance:
        _plot_comparison(name, histories_by_instance[name],
                         [r for r in run_rows if r["instance"] == name], output_dir)
        _plot_pareto(name, pareto_by_instance[name], output_dir)
    print("\n" + summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(f"\nSaved comparison outputs to: {output_dir.resolve()}")
    return runs, summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", nargs="+", default=[str(DEFAULT_INSTANCE)],
                        help="CSV path(s) or benchmark filename(s)/stem(s)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--population-size", type=int, default=24)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--max-fe", type=int, default=None,
                        help="Shared FE budget per instance/seed/variant")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--smoke", action="store_true",
                        help="Quick 15-customer smoke run, one seed and 32 FE")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if args.smoke:
        args.instances = [str(DEFAULT_INSTANCE)]
        args.seeds = [19]
        args.population_size = 8
        args.generations = 3
        args.max_fe = 32
    return run_comparison(args.instances, args.seeds, args.population_size,
                          args.generations, args.max_fe, args.output_dir)


if __name__ == "__main__":
    main()
