# Final Benchmark Report

Runs use seeds 1–5. The 15/30-customer examples use a 1,000-FE budget; 50/100-customer examples use 2,000 FE. FE savings are computed as `(budget − mean FE) / budget × 100`. HV standard deviation is the sample standard deviation.

Total: **105 runs** across **7 instances** and 3 variants. Overall early-stop rate: **20/105 (19.0%)**. Among ES runs: **20/35 (57.1%)**.

| Instance | Variant | Runs | Mean HV ± std | Mean FE | FE saved (%) | Early stops | Early-stop rate | Mean runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15 | DSDE | 5 | 8.4583 ± 0.1776 | 1000.0 | 0.0% | 0/5 | 0% | 0.668 |
| Ca1-2,3,15 | DSDE + EGECS | 5 | 8.4931 ± 0.1463 | 1000.0 | 0.0% | 0/5 | 0% | 0.564 |
| Ca1-2,3,15 | DSDE + EGECS + ES | 5 | 8.4931 ± 0.1463 | 652.8 | 34.7% | 5/5 | 100% | 0.301 |
| Cc1-2,3,15 | DSDE | 5 | 9.1400 ± 0.8797 | 1000.0 | 0.0% | 0/5 | 0% | 0.474 |
| Cc1-2,3,15 | DSDE + EGECS | 5 | 9.4752 ± 0.7328 | 1000.0 | 0.0% | 0/5 | 0% | 0.464 |
| Cc1-2,3,15 | DSDE + EGECS + ES | 5 | 9.2687 ± 0.7197 | 667.2 | 33.3% | 5/5 | 100% | 0.289 |
| Ca1-2,3,30 | DSDE | 5 | 9.7003 ± 0.5040 | 1000.0 | 0.0% | 0/5 | 0% | 0.577 |
| Ca1-2,3,30 | DSDE + EGECS | 5 | 9.8187 ± 0.5125 | 1000.0 | 0.0% | 0/5 | 0% | 0.592 |
| Ca1-2,3,30 | DSDE + EGECS + ES | 5 | 9.8144 ± 0.5142 | 950.4 | 5.0% | 2/5 | 40% | 0.559 |
| Ca1-2,3,50 | DSDE | 5 | 22.5813 ± 0.7904 | 2000.0 | 0.0% | 0/5 | 0% | 1.579 |
| Ca1-2,3,50 | DSDE + EGECS | 5 | 22.7202 ± 0.8474 | 2000.0 | 0.0% | 0/5 | 0% | 1.815 |
| Ca1-2,3,50 | DSDE + EGECS + ES | 5 | 22.6545 ± 0.8173 | 1267.2 | 36.6% | 5/5 | 100% | 0.994 |
| Cc1-2,3,50 | DSDE | 5 | 49.7800 ± 0.8925 | 2000.0 | 0.0% | 0/5 | 0% | 1.597 |
| Cc1-2,3,50 | DSDE + EGECS | 5 | 52.9000 ± 1.6693 | 2000.0 | 0.0% | 0/5 | 0% | 1.523 |
| Cc1-2,3,50 | DSDE + EGECS + ES | 5 | 52.6614 ± 1.8035 | 1910.4 | 4.5% | 2/5 | 40% | 1.464 |
| Ca1-2,3,100 | DSDE | 5 | 70.0176 ± 2.3579 | 2000.0 | 0.0% | 0/5 | 0% | 2.346 |
| Ca1-2,3,100 | DSDE + EGECS | 5 | 73.0754 ± 2.0448 | 2000.0 | 0.0% | 0/5 | 0% | 2.467 |
| Ca1-2,3,100 | DSDE + EGECS + ES | 5 | 73.0754 ± 2.0448 | 1988.8 | 0.6% | 1/5 | 20% | 2.503 |
| Cc1-2,3,100 | DSDE | 5 | 124.1606 ± 1.3498 | 2000.0 | 0.0% | 0/5 | 0% | 2.289 |
| Cc1-2,3,100 | DSDE + EGECS | 5 | 132.7053 ± 2.4994 | 2000.0 | 0.0% | 0/5 | 0% | 2.364 |
| Cc1-2,3,100 | DSDE + EGECS + ES | 5 | 132.7053 ± 2.4994 | 2000.0 | 0.0% | 0/5 | 0% | 2.347 |

## Large-scale comparison plots

Each selected 50/100-customer instance has an HV-versus-FE and mean-runtime figure, plus an `f1–f2` Pareto comparison figure. Files are saved under `outputs/large_scale/`.
