"""PLS-PM: reflective (Mode A) outer model, path-weighting inner scheme, standardized data."""
from typing import Any

import numpy as np
from scipy import stats


def standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean(0)) / values.std(0, ddof=1)


def fit(data: np.ndarray, blocks: dict, paths: list, tol: float = 1e-7,
        max_iter: int = 300) -> dict[str, Any]:
    """data: (n, p) array; blocks: {name: column indices}; paths: [(source, target)]."""
    items = standardize(np.asarray(data, float))
    n = len(items)
    names = list(blocks)
    pred = {c: [names.index(s) for s, t in paths if t == c] for c in names}
    succ = {c: [names.index(t) for s, t in paths if s == c] for c in names}

    def score(raw_weights: list) -> tuple[np.ndarray, list]:
        columns, scaled = [], []
        for name, weight in zip(names, raw_weights):
            column = items[:, blocks[name]] @ weight
            sd = column.std(ddof=1)
            columns.append(column / sd)
            scaled.append(weight / sd)
        return np.column_stack(columns), scaled

    scores, weights = score([np.ones(len(blocks[c])) for c in names])
    for iteration in range(1, max_iter + 1):
        score_corr = scores.T @ scores / (n - 1)
        inner = np.zeros_like(score_corr)  # [i, j]: weight of score i in the inner proxy of j
        for j, c in enumerate(names):
            if pred[c]:
                p = pred[c]
                inner[p, j] = np.linalg.solve(score_corr[np.ix_(p, p)], score_corr[p, j])
            inner[succ[c], j] = score_corr[succ[c], j]
        proxies = standardize(scores @ inner)
        scores, new_weights = score([items[:, blocks[c]].T @ proxies[:, j] / (n - 1)
                                     for j, c in enumerate(names)])
        change = max(np.abs(a - b).max() for a, b in zip(new_weights, weights))
        weights = new_weights
        if change < tol:
            break
    else:
        raise RuntimeError("PLS algorithm did not converge")

    loadings = np.empty(items.shape[1])
    for j, c in enumerate(names):
        lam = items[:, blocks[c]].T @ scores[:, j] / (n - 1)
        if lam.sum() < 0:  # sign indeterminacy
            lam, scores[:, j] = -lam, -scores[:, j]
        loadings[blocks[c]] = lam
    correlations = np.corrcoef(scores, rowvar=False)
    coef, r2, vif = {}, {}, {}
    for j, c in enumerate(names):
        p = pred[c]
        if not p:
            continue
        inverse = np.linalg.inv(correlations[np.ix_(p, p)])
        beta = inverse @ correlations[p, j]
        r2[c] = float(beta @ correlations[p, j])
        for k, i in enumerate(p):
            coef[(names[i], c)] = float(beta[k])
            vif[(names[i], c)] = float(inverse[k, k])
    return {"loadings": loadings, "paths": coef, "r2": r2, "vif": vif,
            "correlations": correlations, "scores": scores, "iterations": iteration}


def reliability(data: np.ndarray, blocks: dict, loadings: np.ndarray) -> dict:
    out = {}
    for c, idx in blocks.items():
        lam, items = loadings[idx], data[:, idx]
        k = len(idx)
        cov = np.cov(items, rowvar=False)
        s2 = lam.sum() ** 2
        out[c] = {"AVE": float(np.mean(lam ** 2)),
                  "CR": float(s2 / (s2 + np.sum(1 - lam ** 2))),
                  "Alpha": float(k / (k - 1) * (1 - np.trace(cov) / cov.sum()))}
    return out


def htmt(data: np.ndarray, blocks: dict) -> np.ndarray:
    corr = np.abs(np.corrcoef(data, rowvar=False))
    names = list(blocks)
    mono = {c: corr[np.ix_(i, i)][np.triu_indices(len(i), 1)].mean() for c, i in blocks.items()}
    ratios = np.full((len(names), len(names)), np.nan)
    for a, ca in enumerate(names):
        for b in range(a):
            cb = names[b]
            ratios[a, b] = corr[np.ix_(blocks[ca], blocks[cb])].mean() / np.sqrt(mono[ca] * mono[cb])
    return ratios


def bootstrap(data: np.ndarray, blocks: dict, paths: list, samples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = fit(data, blocks, paths)
    draws: list = []
    failed = 0
    while len(draws) < samples:
        resample = data[rng.integers(0, len(data), len(data))]
        if (resample.std(0) == 0).any():
            continue
        try:
            result = fit(resample, blocks, paths, max_iter=1000)
        except (RuntimeError, np.linalg.LinAlgError):
            failed += 1
            if failed > samples:
                raise RuntimeError("most bootstrap resamples failed to converge")
            continue
        draws.append([result["paths"][p] for p in paths])
    matrix = np.array(draws)
    out = {}
    for k, p in enumerate(paths):
        se = matrix[:, k].std(ddof=1)
        t = base["paths"][p] / se
        out[p] = {"SE": float(se), "t": float(t),
                  "p": float(2 * stats.t.sf(abs(t), samples - 1)),
                  "CI_low": float(np.percentile(matrix[:, k], 2.5)),
                  "CI_high": float(np.percentile(matrix[:, k], 97.5)),
                  "Failed_resamples": failed}
    return out
