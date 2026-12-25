# noinspection Spell Checking Inspection
"""Synthetic PLS-SEM data generator and analyser. ALL DATA PRODUCED HERE ARE SYNTHETIC."""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill

import config as cfg
import pls
import simulate as sim

LABEL = "SYNTHETIC DATA - computer generated, not real survey responses"


@dataclass
class Candidate:
    """One analysed dataset and the simulation parameters that produced it."""
    data: np.ndarray
    loadings: np.ndarray
    paths: dict
    r2: dict
    vif: dict
    correlations: np.ndarray
    rel: dict
    missed: int
    objective: float
    load: np.ndarray  # simulation parameter, not a result
    corr: np.ndarray  # simulation parameter, not a result
    found: int = 0
    total_iterations: int = 0


def distance(value: float, limits: tuple) -> float:
    return float(max(limits[0] - value, value - limits[1], 0.0))


def evaluate(data: np.ndarray, load: np.ndarray, corr: np.ndarray) -> Candidate:
    res: dict[str, Any] = pls.fit(data, sim.BLOCKS, sim.PATHS)
    loadings: np.ndarray = res["loadings"]
    paths: dict = res["paths"]
    rel = pls.reliability(data, sim.BLOCKS, loadings)

    load_d = [distance(v, cfg.LOADING_TARGETS[i]) for i, v in zip(sim.ITEMS, loadings)]
    path_d = [distance(paths[p], cfg.PATH_TARGETS[p]) for p in sim.PATHS]
    penalty = 0.0
    for r in rel.values():
        penalty += float(max(0.50 - r["AVE"], 0) + max(0.70 - r["CR"], 0)
                         + max(0.70 - r["Alpha"], 0) + max(r["AVE"] - r["CR"], 0))
    # squared range violations (scaled) plus a small pull toward range midpoints
    violation = sum(float(d) ** 2 for d in load_d + path_d) + penalty ** 2
    mid = [float(v) - sum(cfg.LOADING_TARGETS[i]) / 2 for i, v in zip(sim.ITEMS, loadings)]
    mid += [float(paths[p]) - sum(cfg.PATH_TARGETS[p]) / 2 for p in sim.PATHS]
    objective = 1e4 * violation + sum(m ** 2 for m in mid)

    return Candidate(data=data, loadings=loadings, paths=paths, r2=res["r2"], vif=res["vif"],
                     correlations=res["correlations"], rel=rel,
                     missed=sum(d > 0 for d in load_d + path_d), objective=objective,
                     load=load.copy(), corr=corr.copy())


def optimize(n: int, likert: int, seed: int, max_iter: int) -> Candidate:
    """Phase 1: proportional correction. Phase 2 (when stalled): small random moves from best."""
    noise = sim.base_noise(n, seed)
    rng = np.random.default_rng(seed + 1)
    goal_c = sim.target_correlations()
    goal_l = np.array([sum(cfg.LOADING_TARGETS[i]) / 2 for i in sim.ITEMS])

    def attempt(load_par: np.ndarray, corr_par: np.ndarray) -> Candidate:
        data = sim.generate(noise, load_par, corr_par, likert)
        if (data.std(0) == 0).any():
            raise sim.Infeasible("an indicator has no variance; increase the sample size")
        return evaluate(data, load_par, corr_par)

    load, corr = goal_l.copy(), goal_c.copy()
    try:
        best = attempt(load, corr)
    except (np.linalg.LinAlgError, RuntimeError) as err:
        raise sim.Infeasible(f"initial parameters are invalid: {err}")
    best.found = 1
    res = best
    latest_ok = True
    step, stall, it = 0.6, 0, 1

    while best.missed > 0 and it < max_iter:
        # choose the next parameters from the latest valid result
        if latest_ok and stall < 30:
            load = np.clip(load + step * (goal_l - res.loadings), 0.3, 0.995)
            delta = goal_c - res.correlations
            np.fill_diagonal(delta, 0)
            corr = sim.nearest_correlation(corr + step * delta)
            step = max(step * 0.99, 0.2)
        else:
            load, corr = best.load.copy(), best.corr.copy()
            il = rng.choice(len(load), 2, replace=False)
            load[il] = np.clip(load[il] + rng.normal(0, 0.01, 2), 0.3, 0.995)
            i, j = rng.choice(8, 2, replace=False)
            corr[i, j] = corr[j, i] = corr[i, j] + rng.normal(0, 0.004)
            corr = sim.nearest_correlation(corr)

        it += 1
        try:
            res = attempt(load, corr)
            latest_ok = True
        except (np.linalg.LinAlgError, RuntimeError):
            latest_ok = False
            load, corr = best.load.copy(), best.corr.copy()
            step, stall = step * 0.7, stall + 1
            continue
        if res.objective < best.objective:
            res.found = it
            best, stall = res, 0
        else:
            stall += 1

    best.total_iterations = it
    return best


def frames(best: Candidate, boot: dict) -> dict:
    names = sim.NAMES
    owner = [c for c in names for _ in sim.BLOCKS[c]]
    status = lambda ok: "PASS" if ok else "FAIL"
    loads = pd.DataFrame([{
        "Construct": c, "Indicator": i, "Estimated loading": v,
        "Target min": cfg.LOADING_TARGETS[i][0], "Target max": cfg.LOADING_TARGETS[i][1],
        "Distance": distance(v, cfg.LOADING_TARGETS[i]),
        "Status": status(distance(v, cfg.LOADING_TARGETS[i]) == 0)}
        for c, i, v in zip(owner, sim.ITEMS, best.loadings)])
    rel = pd.DataFrame([{
        "Construct": c, **r, "AVE>0.50": status(r["AVE"] > .5), "CR>0.70": status(r["CR"] > .7),
        "Alpha>0.70": status(r["Alpha"] > .7), "CR>AVE": status(r["CR"] > r["AVE"])}
        for c, r in best.rel.items()])
    paths = pd.DataFrame([{
        "Path": f"{s} -> {t}", "Estimated": best.paths[(s, t)],
        "Target min": cfg.PATH_TARGETS[(s, t)][0], "Target max": cfg.PATH_TARGETS[(s, t)][1],
        "Distance": distance(best.paths[(s, t)], cfg.PATH_TARGETS[(s, t)]),
        "Status": status(distance(best.paths[(s, t)], cfg.PATH_TARGETS[(s, t)]) == 0),
        "VIF": best.vif[(s, t)],
        **{f"Bootstrap {k}": v for k, v in boot.get((s, t), {}).items()}}
        for s, t in sim.PATHS])
    if boot:
        paths["Significant (95% CI excludes 0)"] = np.where(
            (paths["Bootstrap CI_low"] > 0) | (paths["Bootstrap CI_high"] < 0), "YES", "NO")
    r2 = pd.DataFrame([{"Construct": c, "R2": v} for c, v in best.r2.items()])
    matrix = best.correlations
    corr = pd.DataFrame(matrix, index=names, columns=names)
    fl = corr.where(np.tril(np.ones_like(matrix, bool)))
    for c in names:
        fl.loc[c, c] = np.sqrt(best.rel[c]["AVE"])
    fl_ok = pd.DataFrame([{
        "Construct": c, "sqrt(AVE)": fl.loc[c, c],
        "Max |correlation|": corr[c].drop(c).abs().max(),
        "Fornell-Larcker": status(fl.loc[c, c] > corr[c].drop(c).abs().max())} for c in names])
    htmt = pd.DataFrame(pls.htmt(best.data, sim.BLOCKS), index=names, columns=names)
    sim_par = pd.DataFrame(
        [{"Simulation parameter (NOT a result)": f"loading {i}", "Value": v}
         for i, v in zip(sim.ITEMS, best.load)] +
        [{"Simulation parameter (NOT a result)": f"input correlation {names[i]}~{names[j]}",
          "Value": best.corr[i, j]} for i in range(8) for j in range(i)])
    return {"Outer_Loadings": loads, "Reliability_AVE": rel, "Path_Coefficients": paths,
            "R_Squared": r2, "Correlations": corr, "Fornell_Larcker": fl,
            "Fornell_Larcker_Check": fl_ok, "HTMT": htmt, "Simulation_Parameters": sim_par}


def write_excel(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            indexed = name in ("Correlations", "Fornell_Larcker", "HTMT")
            df.to_excel(xw, sheet_name=name, index=indexed)
            ws = xw.sheets[name]
            for row in ws.iter_rows():
                for cell in row:
                    cell.font = Font(name="Arial", bold=cell.row == 1)
                    if isinstance(cell.value, float):
                        cell.number_format = "0.0000"
                    if cell.value == "FAIL":
                        cell.fill = PatternFill("solid", fgColor="FFC7CE")
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 100)
            ws.freeze_panes = "B2"


def summary(best: Candidate, tables: dict, n: int, likert: int, seed: int) -> str:
    loads, paths, rel = (tables[k] for k in ("Outer_Loadings", "Path_Coefficients", "Reliability_AVE"))
    ok = int((loads.Status == "PASS").sum()), int((paths.Status == "PASS").sum())
    rel_fail = int((rel.filter(regex=">") == "FAIL").sum().sum())
    lines = [LABEL, "",
             f"Sample size: {n} | Likert points: {likert} | Seed: {seed}",
             f"Iterations run: {best.total_iterations} | Best found at: {best.found}",
             f"Best objective score: {best.objective:.6f}",
             f"Loadings in range: {ok[0]}/38 | Paths in range: {ok[1]}/12 | "
             f"Failed reliability criteria: {rel_fail}",
             "", "MISSED TARGETS (distance from range):"]
    missed = [f"  loading {r.Indicator}: {r['Estimated loading']:.4f} ({r.Distance:.4f})"
              for _, r in loads[loads.Status == "FAIL"].iterrows()]
    missed += [f"  path {r.Path}: {r.Estimated:.4f} ({r.Distance:.4f})"
               for _, r in paths[paths.Status == "FAIL"].iterrows()]
    lines += missed or ["  none"]
    if missed:
        lines += ["  Possible causes: Likert discretization, small sample, too few iterations,",
                  "  or incompatible ranges."]
    col = "Significant (95% CI excludes 0)"
    if col in paths:
        weak = paths.loc[paths[col] == "NO", "Path"].tolist()
        lines += ["", "PATHS WHOSE BOOTSTRAP 95% INTERVAL INCLUDES ZERO (trust this over t/p):",
                  "  " + (", ".join(weak) or "none")]
    lines += ["", "FEASIBILITY:"] + [f"  {s}" for s in sim.feasibility()]
    lines += ["", "LIMITATIONS:",
              "  - Parameters were tuned until the estimates matched chosen targets. The results",
              "    are evidence of nothing about any organisation, person or theory.",
              "  - Bootstrap p-values describe this constructed file only; they are not inference.",
              "  - Noise is whitened, so the data are not a random sample from a population.",
              "  - Negative predictor correlations are forced by the targets.",
              "  - PLS (Mode A) estimates are composite based; no consistent-PLS correction."]
    return "\n".join(lines) + "\n"


def ask(prompt, value, default):
    if value is not None:
        return value
    if not sys.stdin.isatty():
        return default
    text = input(f"{prompt} [{default}]: ").strip()
    return int(text) if text else default


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-n", "--sample-size", type=int)
    ap.add_argument("-k", "--likert", type=int)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--max-iter", type=int, default=cfg.MAX_ITERATIONS)
    ap.add_argument("--bootstrap", type=int, default=cfg.BOOTSTRAP_SAMPLES, help="0 disables")
    ap.add_argument("--out", default=cfg.OUTPUT_DIR)
    a = ap.parse_args()
    try:
        n = ask("Sample size", a.sample_size, cfg.SAMPLE_SIZE)
        likert = ask("Likert points", a.likert, cfg.LIKERT_POINTS)
        if n < 50:
            raise ValueError("sample size must be at least 50")
        if not 2 <= likert <= 11:
            raise ValueError("Likert points must be between 2 and 11")
        if a.max_iter < 1 or a.bootstrap < 0 or a.bootstrap == 1:
            raise ValueError("max-iter must be >= 1; bootstrap must be 0 or >= 2")
        print(LABEL, *sim.feasibility(), "Optimizing...", sep="\n")
        best = optimize(n, likert, a.seed, a.max_iter)
    except ValueError as err:
        sys.exit(f"Error: {err}")

    boot = pls.bootstrap(best.data, sim.BLOCKS, sim.PATHS, a.bootstrap, a.seed) if a.bootstrap else {}
    tables = frames(best, boot)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(best.data, columns=sim.ITEMS)
    data.insert(0, "Respondent_ID", [f"SYN-{i:04d}" for i in range(1, n + 1)])
    data.assign(Data_Type="SYNTHETIC").to_csv(out / "synthetic_responses.csv", index=False)
    note = pd.DataFrame({"Notice": [LABEL]})
    write_excel(out / "synthetic_responses.xlsx",
                {"SYNTHETIC_DATA": data.assign(Data_Type="SYNTHETIC"), "Notice": note})
    notes = pd.DataFrame({"Notice and feasibility": [LABEL] + sim.feasibility()})
    write_excel(out / "analysis_report.xlsx", {"Notice": notes, **tables})
    text = summary(best, tables, n, likert, a.seed)
    (out / "optimization_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
