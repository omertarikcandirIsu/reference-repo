# ENS001 Step 7 — Final comparison

Instances: Ca1-2,3,15, Ca1-2,3,30. Seeds: 1, 2, 3, 4, 5, 6, 7, 8. Settings: Ca1-2,3,15: max_fe=2000, pop=20; Ca1-2,3,30: max_fe=2000, pop=20; CR=1.0; F=0.5. HV uses the fixed per-instance normalization upper bounds in the raw CSV and reference (1,1).

HV and FC/OC are mean ± sample standard deviation across seeds. FC/OC in each run are means over that run's unique feasible nondominated objective points. Combined fronts pool all seed fronts and reapply nondominated filtering.

These records were run with the current GitHub-aligned 10-gene aimFcn6 decoder, sigmoid time windows, and current local ES. No records from prior large-scale runs were reused. Local ES stops only its EGECS neighborhood walk after three newly evaluated unique feasible nondominated objective points; DSDE continues with its remaining FE budget.

| Instance | Variant | Runs | HV mean ± std | FC mean ± std | OC mean ± std | Unique PF points mean (max) | Mean FE | Local ES triggers (total) | Mean runtime (s) | FE saved (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15 | DSDE | 8 | 0.764667 ± 0.000000 | 25.9400 ± 0.0000 | 1.611483 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 56.06 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS | 8 | 0.764667 ± 0.000000 | 25.9400 ± 0.0000 | 1.611483 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 169.66 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS + ES | 8 | 0.764667 ± 0.000000 | 25.9400 ± 0.0000 | 1.611483 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 169.09 | 0.00% |
| Ca1-2,3,30 | DSDE | 8 | 0.809397 ± 0.005641 | 40.4300 ± 1.7819 | 3.080464 ± 0.251836 | 2.25 (3) | 2000.0 | 0.00 (0) | 271.42 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS | 8 | 0.810957 ± 0.007472 | 40.0100 ± 2.6846 | 3.004812 ± 0.099689 | 2.38 (3) | 2000.0 | 0.00 (0) | 389.56 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS + ES | 8 | 0.810957 ± 0.007472 | 40.0100 ± 2.6846 | 3.004812 ± 0.099689 | 2.38 (3) | 2000.0 | 0.00 (0) | 395.75 | 0.00% |

## Combined Pareto fronts

For each instance and variant, all seed-level feasible archives were pooled, duplicate objective points were collapsed at 10 decimal places, and dominated points were removed again.

- `Ca1-2,3,15` settings: max_fe=2000, pop=20; seeds: 1, 2, 3, 4, 5, 6, 7, 8.
- `Ca1-2,3,15`: `Ca1-2_3_15_pooled_pareto.png`, `Ca1-2_3_15_hv_fe_runtime.png` under `outputs/`.
- `Ca1-2,3,30` settings: max_fe=2000, pop=20; seeds: 1, 2, 3, 4, 5, 6, 7, 8.
- `Ca1-2,3,30`: `Ca1-2_3_30_pooled_pareto.png`, `Ca1-2_3_30_hv_fe_runtime.png` under `outputs/`.

Raw per-seed records, including serialized pooled-front inputs, are in `final_benchmark_runs.csv`.

## Scope note

The 50-customer matrix was not included: a preliminary single 50-customer DSDE run exceeded seven minutes at 2000 FE, so completing the matched 3-variant × 3-seed set was not practical in this execution.
