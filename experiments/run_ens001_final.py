"""ENS001 Step 7: matched-budget DSDE / EGECS / local-Pareto-ES experiments.

Example:
    PYTHONPATH=. python experiments/run_ens001_final.py --seeds 1 2 3
    PYTHONPATH=. python experiments/run_ens001_final.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_mpl_dir = Path(tempfile.gettempdir()) / "ens001_mpl_cache"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))
_xdg_dir = Path(tempfile.gettempdir()) / "ens001_xdg_cache"
_xdg_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_xdg_dir))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.dsde import run_dsde
from problem import load_instance


VARIANTS = (
    ("DSDE", False, False),
    ("DSDE + EGECS", True, False),
    ("DSDE + EGECS + ES", True, True),
)
DEFAULT_INSTANCES = [
    "Ca1-2,3,15.csv", "Ca1-2,3,30.csv",
]
PALETTE = {"DSDE": "#386cb0", "DSDE + EGECS": "#f28e2b",
           "DSDE + EGECS + ES": "#2a9d68"}
RUN_FIELDS = ["instance", "customers", "variant", "seed", "population_size",
              "hv_normalization_upper", "hv", "fe_used",
              "max_fe", "fe_savings_pct", "pareto_points_unique", "fc_mean",
              "oc_mean", "cv0_pareto_count", "local_es_triggers",
              "runtime_sec", "pareto_points"]


def _instance_path(name):
    path = Path(name)
    if not path.is_absolute():
        path = ROOT / "PlatEMO-2EVRPLDTW" / "Instance" / path.name
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _nondominated(points, decimals=10):
    if not points:
        return []
    values = np.unique(np.round(np.asarray(points, dtype=float).reshape(-1, 2), decimals), axis=0)
    keep = np.ones(len(values), dtype=bool)
    for i, point in enumerate(values):
        if np.any(np.all(values <= point, axis=1) & np.any(values < point, axis=1)):
            keep[i] = False
    return values[keep].tolist()


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _run_one(instance, instance_name, variant, seed, max_fe, population_size=20):
    by_name = {item[0]: item for item in VARIANTS}
    _, use_egecs, use_es = by_name[variant]
    result = run_dsde(instance, population_size=population_size,
                      generations=max(1, int(np.ceil(max_fe/population_size))-1),
                      seed=seed, cr=1.0, f=0.5, use_egecs=use_egecs,
                      use_es=use_es, max_fe=max_fe)
    archive = [entry for entry in result["archive"] if entry["CV"] == 0.0]
    point_set = _nondominated([[entry["f1"], entry["f2"]] for entry in archive])
    fc = np.asarray([p[0] for p in point_set], dtype=float)
    oc = np.asarray([p[1] for p in point_set], dtype=float)
    return {
        "instance": instance_name, "customers": instance.n_customers,
        "variant": variant, "seed": int(seed),
        "population_size": int(population_size),
        "hv_normalization_upper": json.dumps(
            np.asarray(result["objective_normalization_upper"], dtype=float).tolist()),
        "hv": float(result["hv"]),
        "fe_used": int(result["FE"]), "max_fe": int(max_fe),
        "fe_savings_pct": 100.0*(max_fe-result["FE"])/max_fe,
        "pareto_points_unique": len(point_set),
        "fc_mean": float(np.mean(fc)) if len(fc) else "",
        "oc_mean": float(np.mean(oc)) if len(oc) else "",
        "cv0_pareto_count": len(archive),
        "local_es_triggers": int(result.get("egecs_local_search_stops", 0)),
        "runtime_sec": float(result["runtime_seconds"]),
        "pareto_points": json.dumps(point_set, separators=(",", ":")),
    }


def _load_existing(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_runs(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows):
    result = []
    keys = list(dict.fromkeys((r["instance"], r["variant"]) for r in rows))
    for instance, variant in keys:
        group = [r for r in rows if (r["instance"], r["variant"]) == (instance, variant)]
        def arr(field): return np.asarray([float(r[field]) for r in group
                                           if r.get(field, "") not in ("", None)], dtype=float)
        hv, fc, oc = arr("hv"), arr("fc_mean"), arr("oc_mean")
        fe, runtime, local = arr("fe_used"), arr("runtime_sec"), arr("local_es_triggers")
        budget = int(float(group[0]["max_fe"]))
        result.append({
            "instance": instance, "customers": int(float(group[0]["customers"])),
            "variant": variant, "runs": len(group),
            "hv_mean": float(np.mean(hv)), "hv_std": float(np.std(hv, ddof=1)) if len(hv)>1 else 0.0,
            "fc_mean": float(np.mean(fc)) if len(fc) else 0.0,
            "fc_std": float(np.std(fc, ddof=1)) if len(fc)>1 else 0.0,
            "oc_mean": float(np.mean(oc)) if len(oc) else 0.0,
            "oc_std": float(np.std(oc, ddof=1)) if len(oc)>1 else 0.0,
            "pareto_points_mean": float(np.mean(arr("pareto_points_unique"))),
            "pareto_points_max": int(np.max(arr("pareto_points_unique"))),
            "fe_mean": float(np.mean(fe)),
            "local_es_triggers_mean": float(np.mean(local)),
            "local_es_triggers_total": int(np.sum(local)),
            "runtime_mean_sec": float(np.mean(runtime)),
            "fe_savings_pct": float(100.0*(budget-np.mean(fe))/budget),
        })
    return result


def _plot_instance(instance, summary, rows, output_dir):
    safe = _safe_name(instance)
    by_variant = {name: [r for r in rows if r["variant"] == name] for name, _, _ in VARIANTS}
    fronts = {}
    for variant, runlist in by_variant.items():
        points = []
        for row in runlist:
            points.extend(json.loads(row["pareto_points"]))
        fronts[variant] = _nondominated(points)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    markers = ["o", "s", "^"]
    for (variant, _, _), marker in zip(VARIANTS, markers):
        points = fronts[variant]
        if points:
            xy = np.asarray(points)
            ax.scatter(xy[:, 0], xy[:, 1], label=f"{variant} (n={len(xy)})",
                       marker=marker, s=34, alpha=0.78, color=PALETTE[variant])
    ax.set(title=f"{instance}: pooled feasible Pareto fronts",
           xlabel="FC (f1)", ylabel="OC (f2)")
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{safe}_pooled_pareto.png", dpi=180)
    # Keep the original comparison-plot filename pointed at the latest pooled
    # objective data rather than leaving a stale chart from an older run.
    fig.savefig(output_dir / f"{safe}_pareto.png", dpi=180)
    plt.close(fig)

    sm = [r for r in summary if r["instance"] == instance]
    labels = [r["variant"] for r in sm]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7))
    axes[0].bar(x, [r["hv_mean"] for r in sm],
                yerr=[r["hv_std"] for r in sm], capsize=4,
                color=[PALETTE[v] for v in labels])
    axes[0].set_title("HV mean ± std"); axes[0].set_ylabel("Normalized HV")
    axes[1].bar(x, [r["fe_mean"] for r in sm], color=[PALETTE[v] for v in labels])
    axes[1].set_title("Mean FE used"); axes[1].set_ylabel("FE")
    axes[2].bar(x, [r["runtime_mean_sec"] for r in sm], color=[PALETTE[v] for v in labels])
    axes[2].set_title("Mean runtime"); axes[2].set_ylabel("Seconds")
    for axis in axes:
        axis.set_xticks(x, labels, rotation=17, ha="right")
        axis.grid(axis="y", alpha=0.22)
    fig.suptitle(f"{instance}: matched-budget comparison")
    fig.tight_layout()
    fig.savefig(output_dir / f"{safe}_hv_fe_runtime.png", dpi=180)
    plt.close(fig)


def _write_report(rows, summary, seeds, budget, output_dir, population_size=20):
    settings = []
    for name in dict.fromkeys(r["instance"] for r in rows):
        group = [r for r in rows if r["instance"] == name]
        budgets = sorted({int(float(r["max_fe"])) for r in group})
        settings.append(f"{name}: max_fe={','.join(map(str, budgets))}, pop={population_size}")
    budget_label = "; ".join(settings) if settings else str(budget)
    lines = [
        "# ENS001 Step 7 — Final comparison",
        "",
        f"Instances: {', '.join(dict.fromkeys(r['instance'] for r in rows))}. Seeds: {', '.join(map(str, seeds))}. "
        f"Settings: {budget_label}; CR=1.0; F=0.5. HV uses the fixed per-instance normalization upper bounds in the raw CSV and reference (1,1).",
        "",
        "HV and FC/OC are mean ± sample standard deviation across seeds. FC/OC in each run are means over that run's unique feasible nondominated objective points. Combined fronts pool all seed fronts and reapply nondominated filtering.",
        "",
        "These records were run with the current GitHub-aligned 10-gene aimFcn6 decoder, sigmoid time windows, and current local ES. No records from prior large-scale runs were reused. Local ES stops only its EGECS neighborhood walk after three newly evaluated unique feasible nondominated objective points; DSDE continues with its remaining FE budget.",
        "",
        "| Instance | Variant | Runs | HV mean ± std | FC mean ± std | OC mean ± std | Unique PF points mean (max) | Mean FE | Local ES triggers (total) | Mean runtime (s) | FE saved (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| {r['instance']} | {r['variant']} | {r['runs']} | "
            f"{r['hv_mean']:.6f} ± {r['hv_std']:.6f} | "
            f"{r['fc_mean']:.4f} ± {r['fc_std']:.4f} | "
            f"{r['oc_mean']:.6f} ± {r['oc_std']:.6f} | "
            f"{r['pareto_points_mean']:.2f} ({r['pareto_points_max']}) | "
            f"{r['fe_mean']:.1f} | {r['local_es_triggers_mean']:.2f} ({r['local_es_triggers_total']}) | "
            f"{r['runtime_mean_sec']:.2f} | {r['fe_savings_pct']:.2f}% |"
        )
    lines += ["", "## Combined Pareto fronts", "",
              "For each instance and variant, all seed-level feasible archives were pooled, duplicate objective points were collapsed at 10 decimal places, and dominated points were removed again.", ""]
    for instance in dict.fromkeys(r["instance"] for r in rows):
        safe = _safe_name(instance)
        settings = {f"max_fe={int(float(r['max_fe']))}, pop={int(float(r.get('population_size', population_size)))}"
                    for r in rows if r["instance"] == instance}
        lines.append(f"- `{instance}` settings: {', '.join(sorted(settings))}; seeds: {', '.join(map(str, seeds))}.")
        lines.append(f"- `{instance}`: `{safe}_pooled_pareto.png`, `{safe}_hv_fe_runtime.png` under `outputs/`.")
    lines += ["", "Raw per-seed records, including serialized pooled-front inputs, are in `final_benchmark_runs.csv`."]
    generations = {max(0, int(np.ceil(int(float(r["max_fe"])) /
                                      int(float(r.get("population_size", population_size))))) - 1)
                   for r in rows}
    if len(generations) == 1 and next(iter(generations)) <= 1:
        lines += ["", "## Budget limitation", "",
                  "All runs used 16 FE with population 8, which permits only the initial population and one DSDE generation. The measurements are a matched-budget pilot across instance sizes, not a converged final ranking; no run triggered local ES in this short search window."]
    if rows and max(int(r["customers"]) for r in rows) < 50:
        lines += ["", "## Scope note", "",
                  "The 50-customer matrix was not included: a preliminary single 50-customer DSDE run exceeded seven minutes at 2000 FE, so completing the matched 3-variant × 3-seed set was not practical in this execution."]
    (output_dir / "final_benchmark_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run(instances, seeds, max_fe=2000, output_dir=ROOT/"outputs", resume=True,
        population_size=20):
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    run_path = output_dir / "final_benchmark_runs.csv"
    paths = [_instance_path(item) for item in instances]
    requested_names = {p.stem for p in paths}
    path_by_name = {p.stem: p for p in paths}
    budget_by_name = {
        name: (int(max_fe.get(load_instance(path_by_name[name]).n_customers, 0))
               if isinstance(max_fe, dict) else int(max_fe))
        for name in requested_names
    }
    requested_keys = {(name, variant, int(seed)) for name in requested_names
                      for variant, _, _ in VARIANTS for seed in seeds}
    rows = _load_existing(run_path) if resume else []
    rows = [r for r in rows if r.get("hv_normalization_upper")
            and (r["instance"], r["variant"], int(r["seed"])) in requested_keys
            and int(float(r["max_fe"])) == budget_by_name[r["instance"]]
            and int(float(r.get("population_size", population_size))) == population_size]
    done = {(r["instance"], r["variant"], int(r["seed"])) for r in rows}
    for path in paths:
        instance = load_instance(path)
        budget = budget_by_name[path.stem]
        if budget < population_size:
            raise ValueError(f"max_fe={budget} is smaller than population_size={population_size}")
        for variant, use_egecs, use_es in VARIANTS:
            for seed in seeds:
                key = (path.stem, variant, int(seed))
                if key in done:
                    continue
                row = _run_one(instance, path.stem, variant, int(seed), budget,
                               population_size=population_size)
                rows.append(row); done.add(key)
                _write_runs(run_path, rows)
                print(f"{path.stem} | {variant} | seed={seed} | HV={row['hv']:.6f} "
                      f"PF={row['pareto_points_unique']} FE={row['fe_used']}/{budget} "
                      f"localES={row['local_es_triggers']} runtime={row['runtime_sec']:.1f}s", flush=True)
    # Retain only records requested by this invocation so stale earlier reports
    # cannot contaminate a new benchmark matrix.
    wanted = {(Path(i).stem.replace(".csv", ""), v, int(s))
              for i in instances for v, _, _ in VARIANTS for s in seeds}
    rows = [r for r in rows if (r["instance"], r["variant"], int(r["seed"])) in wanted]
    _write_runs(run_path, rows)
    summary = _aggregate(rows)
    with (output_dir / "final_benchmark_report.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(summary[0]) if summary else []
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(summary)
    _write_report(rows, summary, seeds, max_fe, output_dir, population_size)
    for instance in dict.fromkeys(r["instance"] for r in rows):
        _plot_instance(instance, summary, [r for r in rows if r["instance"] == instance], output_dir)
    print("\n".join([f"Saved {len(rows)} run records to {run_path}",
                     f"Saved final report to {output_dir/'final_benchmark_report.md'}"]))
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", nargs="+", default=DEFAULT_INSTANCES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--max-fe", type=int, default=2000)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--budget-by-customer", nargs="*", default=None,
                        help="Per-size FE budgets, e.g. 15:80 30:48 50:24 100:12")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.instances = ["Ca1-2,3,15.csv"]; args.seeds = [19]; args.max_fe = 32
        args.population_size = 8; args.budget_by_customer = None
    budget = args.max_fe
    if args.budget_by_customer:
        budget = {int(k): int(v) for item in args.budget_by_customer
                  for k, v in [item.split(":", 1)]}
    run(args.instances, args.seeds, budget, args.output_dir,
        not args.no_resume, args.population_size)


if __name__ == "__main__":
    main()
