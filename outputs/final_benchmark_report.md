# ENS001 Step 7 — Final comparison

Instances: Ca1-2,3,15, Ca1-2,3,30, Ca1-2,3,50, Ca1-2,3,100. Seeds: 1, 2. Settings: Ca1-2,3,15: max_fe=16, pop=8; Ca1-2,3,30: max_fe=16, pop=8; Ca1-2,3,50: max_fe=16, pop=8; Ca1-2,3,100: max_fe=16, pop=8; CR=1.0; F=0.5. HV uses the fixed per-instance normalization upper bounds in the raw CSV and reference (1,1).

HV and FC/OC are mean ± sample standard deviation across seeds. FC/OC in each run are means over that run's unique feasible nondominated objective points. Combined fronts pool all seed fronts and reapply nondominated filtering.

These records were run with the current GitHub-aligned 10-gene aimFcn6 decoder, sigmoid time windows, and current local ES. No records from prior large-scale runs were reused. Local ES stops only its EGECS neighborhood walk after three newly evaluated unique feasible nondominated objective points; DSDE continues with its remaining FE budget.

| Instance | Variant | Runs | HV mean ± std | FC mean ± std | OC mean ± std | Unique PF points mean (max) | Mean FE | Local ES triggers (total) | Mean runtime (s) | FE saved (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15 | DSDE | 2 | 0.799462 ± 0.015402 | 21.7400 ± 1.1879 | 1.528972 ± 0.001548 | 1.50 (2) | 16.0 | 0.00 (0) | 0.42 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS | 2 | 0.799462 ± 0.015402 | 21.7400 ± 1.1879 | 1.528972 ± 0.001548 | 1.50 (2) | 16.0 | 0.00 (0) | 0.63 | 0.00% |
| Ca1-2,3,15 | DSDE + EGECS + ES | 2 | 0.799462 ± 0.015402 | 21.7400 ± 1.1879 | 1.528972 ± 0.001548 | 1.50 (2) | 16.0 | 0.00 (0) | 0.63 | 0.00% |
| Ca1-2,3,30 | DSDE | 2 | 0.865888 ± 0.000722 | 25.9400 ± 0.0000 | 2.103226 ± 0.034410 | 1.00 (1) | 16.0 | 0.00 (0) | 2.14 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS | 2 | 0.865888 ± 0.000722 | 25.9400 ± 0.0000 | 2.103226 ± 0.034410 | 1.00 (1) | 16.0 | 0.00 (0) | 2.48 | 0.00% |
| Ca1-2,3,30 | DSDE + EGECS + ES | 2 | 0.865888 ± 0.000722 | 25.9400 ± 0.0000 | 2.103226 ± 0.034410 | 1.00 (1) | 16.0 | 0.00 (0) | 2.53 | 0.00% |
| Ca1-2,3,50 | DSDE | 2 | 0.859335 ± 0.005000 | 39.3800 ± 0.0000 | 4.727534 ± 0.402613 | 1.00 (1) | 16.0 | 0.00 (0) | 7.32 | 0.00% |
| Ca1-2,3,50 | DSDE + EGECS | 2 | 0.859335 ± 0.005000 | 39.3800 ± 0.0000 | 4.727534 ± 0.402613 | 1.00 (1) | 16.0 | 0.00 (0) | 9.20 | 0.00% |
| Ca1-2,3,50 | DSDE + EGECS + ES | 2 | 0.859335 ± 0.005000 | 39.3800 ± 0.0000 | 4.727534 ± 0.402613 | 1.00 (1) | 16.0 | 0.00 (0) | 9.27 | 0.00% |
| Ca1-2,3,100 | DSDE | 2 | 0.850387 ± 0.016778 | 74.6600 ± 11.8794 | 9.601275 ± 0.717937 | 1.00 (1) | 16.0 | 0.00 (0) | 40.05 | 0.00% |
| Ca1-2,3,100 | DSDE + EGECS | 2 | 0.850387 ± 0.016778 | 74.6600 ± 11.8794 | 9.601275 ± 0.717937 | 1.00 (1) | 16.0 | 0.00 (0) | 45.17 | 0.00% |
| Ca1-2,3,100 | DSDE + EGECS + ES | 2 | 0.850387 ± 0.016778 | 74.6600 ± 11.8794 | 9.601275 ± 0.717937 | 1.00 (1) | 16.0 | 0.00 (0) | 45.25 | 0.00% |

## Combined Pareto fronts

For each instance and variant, all seed-level feasible archives were pooled, duplicate objective points were collapsed at 10 decimal places, and dominated points were removed again.

- `Ca1-2,3,15` settings: max_fe=16, pop=8; seeds: 1, 2.
- `Ca1-2,3,15`: `Ca1-2_3_15_pooled_pareto.png`, `Ca1-2_3_15_hv_fe_runtime.png` under `outputs/`.
- `Ca1-2,3,30` settings: max_fe=16, pop=8; seeds: 1, 2.
- `Ca1-2,3,30`: `Ca1-2_3_30_pooled_pareto.png`, `Ca1-2_3_30_hv_fe_runtime.png` under `outputs/`.
- `Ca1-2,3,50` settings: max_fe=16, pop=8; seeds: 1, 2.
- `Ca1-2,3,50`: `Ca1-2_3_50_pooled_pareto.png`, `Ca1-2_3_50_hv_fe_runtime.png` under `outputs/`.
- `Ca1-2,3,100` settings: max_fe=16, pop=8; seeds: 1, 2.
- `Ca1-2,3,100`: `Ca1-2_3_100_pooled_pareto.png`, `Ca1-2_3_100_hv_fe_runtime.png` under `outputs/`.

Raw per-seed records, including serialized pooled-front inputs, are in `final_benchmark_runs.csv`.

## Budget limitation

All runs used 16 FE with population 8, which permits only the initial population and one DSDE generation. The measurements are a matched-budget pilot across instance sizes, not a converged final ranking; no run triggered local ES in this short search window.
