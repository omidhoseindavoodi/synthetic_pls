"""Run with: python -m unittest -v"""
import unittest

import numpy as np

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
        X, Y = pls.standardize(self.data), self.res["scores"]
        for j, c in enumerate(sim.NAMES):
            for i in sim.BLOCKS[c]:
                self.assertAlmostEqual(self.res["loadings"][i], np.corrcoef(X[:, i], Y[:, j])[0, 1])
        ols = np.linalg.lstsq(Y[:, [5, 6]], Y[:, 7], rcond=None)[0]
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
        S = self.noise[:, :8] @ np.linalg.cholesky(sim.target_correlations()).T
        X = np.empty((200, 38))
        for j, c in enumerate(sim.NAMES):
            idx = sim.BLOCKS[c]
            lam = self.load[idx]
            X[:, idx] = np.outer(S[:, j], lam) + \
                self.noise[:, [8 + i for i in idx]] @ sim.error_factor(lam).T
        res = main.evaluate(X)
        self.assertEqual(res["missed"], 0)

    def test_cross_check_with_plspm(self):
        try:
            import pandas as pd
            from plspm.config import Config, Structure
            from plspm.mode import Mode
            from plspm.plspm import Plspm
            from plspm.scheme import Scheme
        except ImportError:
            self.skipTest("plspm not installed (optional)")
        st = Structure()
        for t in ("EPO", "EPE"):
            st.add_path(cfg.EXOGENOUS, [t])
        st.add_path(["EPO", "EPE"], ["OS"])
        conf = Config(st.path(), scaled=True)
        for c, idx in sim.BLOCKS.items():
            from plspm.config import MV
            conf.add_lv(c, Mode.A, *[MV(sim.ITEMS[i]) for i in idx])
        other = Plspm(pd.DataFrame(pls.standardize(self.data.astype(float)), columns=sim.ITEMS), conf, Scheme.PATH,
                      iterations=300, tolerance=1e-9)
        loads = other.outer_model().loc[sim.ITEMS, "loading"].to_numpy()
        # construct signs are arbitrary in PLS; plspm may flip a whole block, so compare magnitudes
        np.testing.assert_allclose(np.abs(loads), np.abs(self.res["loadings"]), atol=1e-3)
        paths = other.path_coefficients()
        for s, t in sim.PATHS:
            self.assertAlmostEqual(abs(paths.loc[t, s]), abs(self.res["paths"][(s, t)]), places=3)


if __name__ == "__main__":
    unittest.main()
