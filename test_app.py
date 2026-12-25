"""Run with: python -m unittest -v"""
import importlib
import importlib.util
import unittest

import numpy as np
import pandas as pd

import config as cfg
import main
import pls
import simulate as sim


class Tests(unittest.TestCase):
    def setUp(self):
        self.noise = sim.base_noise(200, 1)
        self.load = np.array([np.mean(cfg.LOADING_TARGETS[i]) for i in sim.ITEMS])
        self.data = sim.generate(self.noise, self.load, sim.target_correlations(), 5)
        self.res = pls.fit(self.data, sim.BLOCKS, sim.PATHS)

    def test_model_size_and_reproducibility(self):
        self.assertEqual((len(sim.ITEMS), len(sim.PATHS)), (38, 12))
        again = sim.generate(sim.base_noise(200, 1), self.load, sim.target_correlations(), 5)
        np.testing.assert_array_equal(self.data, again)
        self.assertTrue(set(np.unique(self.data)) <= {1, 2, 3, 4, 5})

    def test_loadings_and_paths_against_direct_calculation(self):
        items, scores = pls.standardize(self.data), self.res["scores"]
        for j, c in enumerate(sim.NAMES):
            for i in sim.BLOCKS[c]:
                expected = np.corrcoef(items[:, i], scores[:, j])[0, 1]
                self.assertAlmostEqual(self.res["loadings"][i], expected)
        ols = np.linalg.lstsq(scores[:, [5, 6]], scores[:, 7], rcond=None)[0]
        np.testing.assert_allclose(ols, [self.res["paths"][("EPO", "OS")],
                                         self.res["paths"][("EPE", "OS")]])

    def test_alpha(self):
        items = self.data[:, sim.BLOCKS["GRC"]]
        k, total = 3, items.sum(1).var(ddof=1)
        expected = k / (k - 1) * (1 - items.var(0, ddof=1).sum() / total)
        rel = pls.reliability(self.data, sim.BLOCKS, self.res["loadings"])
        self.assertAlmostEqual(rel["GRC"]["Alpha"], expected)

    def test_continuous_construction_reaches_every_target(self):
        """Without Likert rounding, the targets are mathematically reachable."""
        scores = self.noise[:, :8] @ np.linalg.cholesky(sim.target_correlations()).T
        data = np.empty((200, 38))
        for j, c in enumerate(sim.NAMES):
            idx = sim.BLOCKS[c]
            lam = self.load[idx]
            errors = self.noise[:, [8 + i for i in idx]] @ sim.error_factor(lam).T
            data[:, idx] = np.outer(scores[:, j], lam) + errors
        res = main.evaluate(data, self.load, sim.target_correlations())
        self.assertEqual(res.missed, 0)

    def test_cross_check_with_plspm(self):
        if importlib.util.find_spec("plspm") is None:
            self.skipTest("plspm not installed (optional)")
        # loaded by name because plspm is optional and not in requirements.txt
        config = importlib.import_module("plspm.config")
        mode = importlib.import_module("plspm.mode").Mode
        scheme = importlib.import_module("plspm.scheme").Scheme
        estimator = importlib.import_module("plspm.plspm").Plspm

        structure = config.Structure()
        for target in ("EPO", "EPE"):
            structure.add_path(cfg.EXOGENOUS, [target])
        structure.add_path(["EPO", "EPE"], ["OS"])
        model = config.Config(structure.path(), scaled=True)
        for c, idx in sim.BLOCKS.items():
            model.add_lv(c, mode.A, *[config.MV(sim.ITEMS[i]) for i in idx])

        frame = pd.DataFrame(pls.standardize(self.data.astype(float)), columns=sim.ITEMS)
        other = estimator(frame, model, scheme.PATH, iterations=300, tolerance=1e-9)
        loads = other.outer_model().loc[sim.ITEMS, "loading"].to_numpy()
        # construct signs are arbitrary in PLS; plspm may flip a whole block, so compare magnitudes
        np.testing.assert_allclose(np.abs(loads), np.abs(self.res["loadings"]), atol=1e-3)
        paths = other.path_coefficients()
        for s, t in sim.PATHS:
            self.assertAlmostEqual(abs(paths.loc[t, s]), abs(self.res["paths"][(s, t)]), places=3)


if __name__ == "__main__":
    unittest.main()
