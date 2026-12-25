"""Synthetic data generator and feasibility checks."""
import numpy as np
from scipy.stats import norm
import config as cfg

NAMES = list(cfg.CONSTRUCTS)
ITEMS = list(cfg.LOADING_TARGETS)
PATHS = list(cfg.PATH_TARGETS)
BLOCKS, _start = {}, 0
for _c, _n in cfg.CONSTRUCTS.items():
    BLOCKS[_c] = list(range(_start, _start + _n))
    _start += _n


class Infeasible(ValueError):
    pass


def target_correlations():
    """8x8 construct correlation matrix that implies the range-midpoint paths."""
    k = len(cfg.EXOGENOUS)
    R = np.full((k, k), cfg.EXO_CORRELATION)
    np.fill_diagonal(R, 1)
    B = np.zeros((8, 8))  # B[target, source]
    for (s, t), r in cfg.PATH_TARGETS.items():
        B[NAMES.index(t), NAMES.index(s)] = np.mean(r)
    C = np.eye(8)
    C[:k, :k] = R
    o, e, y = (NAMES.index(c) for c in ("EPO", "EPE", "OS"))
    for t in (o, e):
        C[t, :k] = C[:k, t] = R @ B[t, :k]
    C[o, e] = C[e, o] = cfg.EPO_EPE_CORRELATION
    C[y, :y] = C[:y, y] = B[y, :y] @ C[:y, :y]
    if np.linalg.eigvalsh(C).min() <= 0:
        raise Infeasible("target construct correlation matrix is not positive definite; "
                         "adjust EXO_CORRELATION / EPO_EPE_CORRELATION in config.py")
    return C


def nearest_correlation(C, floor=1e-4):
    vals, vecs = np.linalg.eigh(C)
    if vals.min() >= floor:
        return C
    C = (vecs * np.maximum(vals, floor)) @ vecs.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def error_factor(lam):
    """A with AA' = error covariance: diagonal 1-lam^2 and orthogonal to the block composite."""
    P = np.eye(len(lam)) - np.outer(lam, lam) / (lam @ lam)
    S = np.diag(1 - lam**2)
    for _ in range(100):
        S = P @ S @ P
        np.fill_diagonal(S, 1 - lam**2)
        vals, vecs = np.linalg.eigh(S)
        S = (vecs * np.maximum(vals, 0)) @ vecs.T
    vals, vecs = np.linalg.eigh(P @ S @ P)
    return vecs * np.sqrt(np.maximum(vals, 0))


def base_noise(n, seed):
    """Fixed random draws, whitened (when n allows) so sampling noise does not move estimates."""
    k = len(NAMES) + len(ITEMS)
    A = np.random.default_rng(seed).standard_normal((n, k))
    if n > k + 1:
        A -= A.mean(0)
        L = np.linalg.cholesky(np.cov(A, rowvar=False))
        A = np.linalg.solve(L, A.T).T
    return A


def generate(noise, loadings, corr, likert):
    """Correlated construct scores -> indicators (loading + error) -> Likert categories."""
    scores = noise[:, :8] @ np.linalg.cholesky(nearest_correlation(corr)).T
    cont = np.empty((len(noise), len(ITEMS)))
    for j, c in enumerate(NAMES):
        idx = BLOCKS[c]
        lam = loadings[idx]
        errors = noise[:, [8 + i for i in idx]] @ error_factor(lam).T
        cont[:, idx] = np.outer(scores[:, j], lam) + errors
    half = min(0.25 * likert + 0.25, 2.5)  # thresholds: +/-1.5 for 5 points
    cuts = np.linspace(-half, half, likert - 1) if likert > 2 else np.array([0.0])
    return np.searchsorted(cuts, cont) + 1


def feasibility():
    """Analytic checks on the requested path targets (lower bounds of each range)."""
    lines = []
    bounds = []
    for t in ("EPO", "EPE"):
        b = np.array([cfg.PATH_TARGETS[(s, t)][0] for s in cfg.EXOGENOUS])
        sq, total = np.sum(b**2), b.sum()
        limit = (1 - sq) / (total**2 - sq)
        bounds.append(limit)
        lines.append(f"{t}: with uncorrelated predictors R2 would be {sq:.2f} (>1 is impossible). "
                     f"With equal predictor correlations r, R2<=1 needs r <= {limit:.3f}.")
    b4, b5 = cfg.PATH_TARGETS[("EPO", "OS")][0], cfg.PATH_TARGETS[("EPE", "OS")][0]
    rho = (1 - b4**2 - b5**2) / (2 * b4 * b5)
    lines.append(f"OS: R2<=1 needs corr(EPO,EPE) <= {rho:.3f}.")
    lines.append(f"Positive definiteness needs r > -0.250, so r must be in (-0.250, {min(bounds):.3f}].")
    low = np.linalg.eigvalsh(target_correlations()).min()
    lines.append(f"Smallest eigenvalue of the implied 8x8 construct correlation matrix: {low:.3f} "
                 "(nearly singular). Continuous data can reach all targets; Likert rounding adds "
                 "noise that may make them unreachable.")
    lines.append("CONCLUSION: the path targets are IMPOSSIBLE with non-negative predictor correlations. "
                 "They are reachable only with negatively correlated predictors (suppression).")
    return lines
