# Synthetic PLS-SEM Data Generator

**All output is SYNTHETIC. Never present it as responses from real participants or as evidence for a hypothesis.**

## Run
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                     # asks for sample size and Likert points
python main.py -n 300 -k 11 --seed 7 --max-iter 8000 --bootstrap 1000
python -m unittest -v
```
Outputs go to `output/`. Settings (targets, high/low loading pattern, correlations, limits) are in `config.py`.

## Method
- **Generator:** construct scores with a chosen correlation matrix → indicators = loading x score + error
  (errors do not change the block composite) → fixed thresholds → Likert categories.
  Structural relations are imposed through that correlation matrix. Random noise is whitened.
- **Estimator:** PLS-PM, Mode A, path weighting, standardized indicators (`pls.py`). No consistent-PLS correction.
- **Significance:** bootstrap, percentile intervals and t/p values.
- **Optimizer:** corrects loadings and correlations by (target - estimate), then tries small random moves.
  Objective = 10000 x squared range violations + small distance to range midpoints.

## Critical statistical limitations
1. With five predictors and every path between 0.66 and 0.85, R2 would exceed 1 unless the predictors are
   **negatively** correlated (about -0.16 to -0.25). This is implausible for related HRM practices.
2. The implied 8x8 correlation matrix is nearly singular (smallest eigenvalue about 0.03).
3. All targets are reachable with continuous data (see unit test). With Likert rounding, the default
   5-point run does **not** reach most of them. The program reports the misses.
4. The model diagram was not available; the structure follows the written path table.

5. Bootstrap estimates are unstable for the exogenous paths. Judge significance by the percentile
   interval, not by the t/p values.

## Optional cross-check with `plspm`
`test_app.py` compares loadings and paths with the `plspm` package if it is installed. Use a separate
environment with `pandas<3`. `plspm` does not standardize each indicator itself, so the test does it first.
