# ENS001 — problem decoder and objective validation

## Reference coefficients

The paper's Table 2 and Eqs. (1)–(2) specify truck distance cost `c_v = 0.01286 $/km`, drone energy cost `c_u = 0.0001 $/Wh`, fixed truck trip cost `h1 = $12.5`, and fixed drone sortie cost `h2 = $3.36`. These values are used in `problem/instance.py`; `f1` sums fixed trip costs and `f2` sums distance and energy costs.

The MATLAB benchmark implementation differs: `mfirst.m` multiplies its scaled truck-distance matrix by `0.1286`, and `msecond.m` multiplies drone energy by `0.001`. Both are 10 times the paper coefficients. The instance coordinates/distances are scaled by 10 in the MATLAB data path, so the Python implementation follows the paper's stated coefficients and its `/10` distance matrix convention. `time_violate.m` also hardcodes `tau_load = 5` min per parcel, while Article 2 uses `theta = 0` as the standard benchmark setting; Python defaults to 0 and exposes `satellite_load_time` for sensitivity runs.

## Model checks

`tests/test_problem_model.py` uses fixed route plans to check multi-stop sorties and explicit satellite returns; truck arrival plus satellite service `sigma`; customer time-window waiting; delivery-only first-echelon loading and drone delivery/pickup load transitions; 100 kg truck capacity trip splitting and non-nearest depot assignment; 550 Wh battery violations; and the stated `f1`/`f2` equations.
