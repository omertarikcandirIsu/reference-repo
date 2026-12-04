# ENS001 Step 7 — Final comparison

Instances: Ca1-2,3,15, Ca1-2,3,30. Seeds: 1, 2, 3. Budget: 2000 FE/run; population 20; CR=1.0; F=0.5. HV uses normalized objectives and reference (1,1).

HV and FC/OC are mean ± sample standard deviation across seeds. FC/OC in each run are means over that run's unique feasible nondominated objective points. Combined fronts pool all seed fronts and reapply nondominated filtering.

Local ES stops only its EGECS neighborhood walk after three unique feasible nondominated objective points. DSDE continues with its remaining FE budget, so total-budget FE savings are expected to be 0% unless the run ends early for another reason.

| Instance | Variant | Runs | HV mean ± std | FC mean ± std | OC mean ± std | Unique PF points mean (max) | Mean FE | Local ES triggers (total) | Mean runtime (s) | FE saved (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15 | DSDE | 3 | 0.121594 ± 0.023533 | 25.9400 ± 0.0000 | 0.161148 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 36.06 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS | 3 | 0.107192 ± 0.000697 | 25.9400 ± 0.0000 | 0.161148 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 37.38 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS + ES | 3 | 0.107192 ± 0.000697 | 25.9400 ± 0.0000 | 0.161148 ± 0.000000 | 1.00 (1) | 2000.0 | 0.00 (0) | 36.73 | 0.00% |
| Ca1-2,3,30 | DSDE | 3 | 0.150139 ± 0.011244 | 35.4600 ± 0.9699 | 0.272179 ± 0.007649 | 2.67 (3) | 2000.0 | 0.00 (0) | 187.21 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS | 3 | 0.151306 ± 0.013658 | 35.4600 ± 0.9699 | 0.261564 ± 0.006836 | 2.67 (3) | 2000.0 | 0.00 (0) | 171.68 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS + ES | 3 | 0.154252 ± 0.010975 | 34.3400 ± 0.0000 | 0.263607 ± 0.004954 | 2.00 (2) | 2000.0 | 8.00 (24) | 171.29 | 0.00% |

## Combined Pareto fronts

For each instance and variant, all seed-level feasible archives were pooled, duplicate objective points were collapsed at 10 decimal places, and dominated points were removed again.

- `Ca1-2,3,15`: `Ca1-2_3_15_pooled_pareto.png`, `Ca1-2_3_15_hv_fe_runtime.png` under `outputs/`.
- `Ca1-2,3,30`: `Ca1-2_3_30_pooled_pareto.png`, `Ca1-2_3_30_hv_fe_runtime.png` under `outputs/`.

Raw per-seed records, including serialized pooled-front inputs, are in `final_benchmark_runs.csv`.

## Scope note

The 50-customer matrix was not included: a preliminary single 50-customer DSDE run exceeded seven minutes at 2000 FE, so completing the matched 3-variant × 3-seed set was not practical in this execution.
