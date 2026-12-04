# ENS001 DSDE Baseline

Pure DSDE; `use_egecs=False`, `use_es=False`; population 20; FE budget 2000; CR=1.0; F=0.5; seeds 1, 2, 3. HV uses normalized objectives and reference (1,1).

| Instance | Seed | HV | Unique Pareto | Mean FC | Mean OC | Feasible archive | Min population CV | Mean population CV | FE | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15.csv | 1 | 0.105709 | 1 | 25.94 | 0.1611482937 | 240 | 0 | 0 | 2000 | 34.54 |
| Ca1-2,3,15.csv | 2 | 0.106492 | 1 | 25.94 | 0.1611482937 | 161 | 0 | 0 | 2000 | 34.96 |
| Ca1-2,3,15.csv | 3 | 0.108586 | 1 | 25.94 | 0.1611482937 | 117 | 0 | 0 | 2000 | 34.61 |
| Ca1-2,3,30.csv | 1 | 0.142493 | 3 | 36.02 | 0.27726044236666664 | 3 | 0 | 0 | 2000 | 180.75 |
| Ca1-2,3,30.csv | 2 | 0.176659 | 3 | 36.02 | 0.25742725763333335 | 3 | 0 | 0 | 2000 | 184.98 |
| Ca1-2,3,30.csv | 3 | 0.140694 | 2 | 34.34 | 0.27936443685 | 2 | 0 | 0 | 2000 | 200.97 |

FC/OC, her koşunun benzersiz feasible Pareto objective çiftlerinin ortalamasıdır. `CV` sütunları son popülasyondaki minimum/ortalama toplam ihlali gösterir.

## Seed summary (mean ± sample standard deviation)

| Instance | HV | Unique Pareto | Mean FC | Mean OC | Min population CV | Mean runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Ca1-2,3,15.csv | 0.106929 ± 0.001488 | 1.00 ± 0.00 | 25.940000 ± 0.000000 | 0.161148 ± 0.000000 | 0 | 34.703387 ± 0.228854 |
| Ca1-2,3,30.csv | 0.153282 ± 0.020265 | 2.67 ± 0.58 | 35.460000 ± 0.969948 | 0.271351 ± 0.012104 | 0 | 188.900875 ± 10.663825 |
