"""Synthetic data generator and feasibility checks."""
import numpy as np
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


def target_correlations() -> np.ndarray:
    """8x8 construct correlation matrix that implies the range-midpoint paths."""
    k = len(cfg.EXOGENOUS)
    exo = np.full((k, k), cfg.EXO_CORRELATION)
    np.fill_diagonal(exo, 1)
    betas = np.zeros((8, 8))  # betas[target, source]
    for (s, t), limits in cfg.PATH_TARGETS.items():
        betas[NAMES.index(t), NAMES.index(s)] = np.mean(limits)
    matrix = np.eye(8)
    matrix[:k, :k] = exo
    o, e, y = (NAMES.index(c) for c in ("EPO", "EPE", "OS"))
    for t in (o, e):
        matrix[t, :k] = matrix[:k, t] = exo @ betas[t, :k]
    matrix[o, e] = matrix[e, o] = cfg.EPO_EPE_CORRELATION
    matrix[y, :y] = matrix[:y, y] = betas[y, :y] @ matrix[:y, :y]
    if np.linalg.eigvalsh(matrix).min() <= 0:
        raise Infeasible("target construct correlation matrix is not positive definite; "
                         "adjust EXO_CORRELATION / EPO_EPE_CORRELATION in config.py")
    return matrix


def nearest_correlation(matrix: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    vals, vecs = np.linalg.eigh(matrix)
    if vals.min() >= floor:
        return matrix
    repaired = (vecs * np.maximum(vals, floor)) @ vecs.T
    d = np.sqrt(np.diag(repaired))
    return repaired / np.outer(d, d)


def error_factor(lam: np.ndarray) -> np.ndarray:
    """F with FF' = error covariance: diagonal 1-lam^2 and orthogonal to the block composite."""
    projector = np.eye(len(lam)) - np.outer(lam, lam) / (lam @ lam)
    cov = np.diag(1 - lam**2)
    for _ in range(100):
        cov = projector @ cov @ projector
        np.fill_diagonal(cov, 1 - lam**2)
        vals, vecs = np.linalg.eigh(cov)
        cov = (vecs * np.maximum(vals, 0)) @ vecs.T
    vals, vecs = np.linalg.eigh(projector @ cov @ projector)
    return vecs * np.sqrt(np.maximum(vals, 0))


def base_noise(n: int, seed: int) -> np.ndarray:
    """Fixed random draws, whitened (when n allows) so sampling noise does not move estimates."""
    k = len(NAMES) + len(ITEMS)
    noise = np.random.default_rng(seed).standard_normal((n, k))
    if n > k + 1:
        noise -= noise.mean(0)
        lower = np.linalg.cholesky(np.cov(noise, rowvar=False))
        noise = np.linalg.solve(lower, noise.T).T
    return noise


def generate(noise: np.ndarray, loadings: np.ndarray, corr: np.ndarray,
             likert: int) -> np.ndarray:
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
        lines.append(f"{t}: with uncorrelated predictors R2 would be {float(sq):.2f} (>1 is impossible). "
                     f"With equal predictor correlations r, R2<=1 needs r <= {float(limit):.3f}.")
    b4, b5 = cfg.PATH_TARGETS[("EPO", "OS")][0], cfg.PATH_TARGETS[("EPE", "OS")][0]
    rho = (1 - b4**2 - b5**2) / (2 * b4 * b5)
    lines.append(f"OS: R2<=1 needs corr(EPO,EPE) <= {float(rho):.3f}.")
    lines.append(f"Positive definiteness needs r > -0.250, so r must be in (-0.250, {float(min(bounds)):.3f}].")
    low = np.linalg.eigvalsh(target_correlations()).min()
    lines.append(f"Smallest eigenvalue of the implied 8x8 construct correlation matrix: {float(low):.3f} "
                 "(nearly singular). Continuous data can reach all targets; Likert rounding adds "
                 "noise that may make them unreachable.")
    lines.append("CONCLUSION: the path targets are IMPOSSIBLE with non-negative predictor correlations. "
                 "They are reachable only with negatively correlated predictors (suppression).")
    return lines
