"""PLS-PM: reflective (Mode A) outer model, path-weighting inner scheme, standardized data."""
import numpy as np
from scipy import stats


def standardize(a):
    return (a - a.mean(0)) / a.std(0, ddof=1)


def fit(data, blocks, paths, tol=1e-7, max_iter=300):
    """data: (n, p) array; blocks: {name: column indices}; paths: [(source, target)]."""
    X = standardize(np.asarray(data, float))
    n = len(X)
    names = list(blocks)
    pred = {c: [names.index(s) for s, t in paths if t == c] for c in names}
    succ = {c: [names.index(t) for s, t in paths if s == c] for c in names}
    W = [np.ones(len(blocks[c])) for c in names]

    def score(W):
        out, scaled = [], []
        for c, w in zip(names, W):
            y = X[:, blocks[c]] @ w
            sd = y.std(ddof=1)
            out.append(y / sd)
            scaled.append(w / sd)
        return np.column_stack(out), scaled

    Y, W = score(W)
    for iteration in range(1, max_iter + 1):
        R = Y.T @ Y / (n - 1)
        E = np.zeros_like(R)  # E[i, j]: weight of score i in the inner proxy of j
        for j, c in enumerate(names):
            if pred[c]:
                p = pred[c]
                E[p, j] = np.linalg.solve(R[np.ix_(p, p)], R[p, j])
            E[succ[c], j] = R[succ[c], j]
        Z = standardize(Y @ E)
        new = [X[:, blocks[c]].T @ Z[:, j] / (n - 1) for j, c in enumerate(names)]
        Y, new = score(new)
        change = max(np.abs(a - b).max() for a, b in zip(new, W))
        W = new
        if change < tol:
            break
    else:
        raise RuntimeError("PLS algorithm did not converge")

    loadings = np.empty(X.shape[1])
    for j, c in enumerate(names):
        lam = X[:, blocks[c]].T @ Y[:, j] / (n - 1)
        if lam.sum() < 0:  # sign indeterminacy
            lam, Y[:, j] = -lam, -Y[:, j]
        loadings[blocks[c]] = lam
    R = np.corrcoef(Y, rowvar=False)
    coef, r2, vif = {}, {}, {}
    for j, c in enumerate(names):
        p = pred[c]
        if not p:
            continue
        inv = np.linalg.inv(R[np.ix_(p, p)])
        beta = inv @ R[p, j]
        r2[c] = float(beta @ R[p, j])
        for k, i in enumerate(p):
            coef[(names[i], c)] = float(beta[k])
            vif[(names[i], c)] = float(inv[k, k])
    return {"loadings": loadings, "paths": coef, "r2": r2, "vif": vif,
            "correlations": R, "scores": Y, "iterations": iteration}


def reliability(data, blocks, loadings):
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


def htmt(data, blocks):
    R = np.abs(np.corrcoef(data, rowvar=False))
    names = list(blocks)
    mono = {c: R[np.ix_(i, i)][np.triu_indices(len(i), 1)].mean() for c, i in blocks.items()}
    H = np.full((len(names), len(names)), np.nan)
    for a, ca in enumerate(names):
        for b in range(a):
            cb = names[b]
            H[a, b] = R[np.ix_(blocks[ca], blocks[cb])].mean() / np.sqrt(mono[ca] * mono[cb])
    return H


def bootstrap(data, blocks, paths, samples, seed):
    rng = np.random.default_rng(seed)
    base = fit(data, blocks, paths)
    draws, failed = [], 0
    while len(draws) < samples:
        d = data[rng.integers(0, len(data), len(data))]
        if (d.std(0) == 0).any():
            continue
        try:
            r = fit(d, blocks, paths, max_iter=1000)
        except (RuntimeError, np.linalg.LinAlgError):
            failed += 1
            if failed > samples:
                raise RuntimeError("most bootstrap resamples failed to converge")
            continue
        draws.append([r["paths"][p] for p in paths])
    draws = np.array(draws)
    out = {}
    for k, p in enumerate(paths):
        se = draws[:, k].std(ddof=1)
        t = base["paths"][p] / se
        out[p] = {"SE": float(se), "t": float(t),
                  "p": float(2 * stats.t.sf(abs(t), samples - 1)),
                  "CI_low": float(np.percentile(draws[:, k], 2.5)),
                  "CI_high": float(np.percentile(draws[:, k], 97.5)),
                  "Failed_resamples": failed}
    return out
