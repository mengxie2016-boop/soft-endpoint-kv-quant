"""Check that the standalone fitting reproduces the Run 2 procedure.

The Run 2 calibration samples were not saved, so the Run 2 script's own function
definitions are executed on synthetic calibration samples and compared with
src/codebooks.py.  The saved Run 2 routing statistics (per-layer terms) are used to
check the C7 routing decisions, and the fitted Run 2 soft-endpoint levels are checked
for consistency with the saved objective values.
"""
import ast
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from src.codebooks import (fit_soft_endpoint, fit_ep2_mse, fit_aep2, fit_lloyd_max_asym,  # noqa: E402
                           make_histogram, LayerRouter, nn_thresholds, apply_codebook)

RUN2_SCRIPT = os.path.abspath(os.path.join(
    ROOT, "..", "kaggle_runs", "v2-run2-soft-endpoint-qwen7b-instruct",
    "v2_run2_soft_endpoint_qwen7b_instruct.py"))
RUN2_JSON = os.path.abspath(os.path.join(
    ROOT, "..", "kaggle_runs", "outputs", "v2-run2-soft-endpoint-qwen7b-instruct",
    "v2_run2_results.json"))


def load_run2_defs():
    """Execute only the top-level imports, assignments and function defs of the Run 2 script."""
    with open(RUN2_SCRIPT) as f:
        tree = ast.parse(f.read())
    def optional_import(n):
        # torch / transformers are only needed by the evaluation code, not by the fitting functions
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
        return not any(m.split(".")[0] in ("torch", "transformers", "datasets") for m in mods)
    keep = [n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.Assign, ast.AnnAssign))
            or (isinstance(n, (ast.Import, ast.ImportFrom)) and optional_import(n))]
    ns = {"__name__": "run2_defs"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), RUN2_SCRIPT, "exec"), ns)
    return ns


def synth(n, seed, kind):
    rng = np.random.default_rng(seed)
    if kind == "K":   # heavy-tailed, channel-like
        z = rng.standard_t(2.5, size=n) * 0.3
    else:             # lighter tails
        z = rng.standard_normal(n) * 0.35 + 0.02 * rng.standard_normal(n) ** 3
    return np.clip(z, -1, 1)


class TestRun2Equivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.have_script = os.path.exists(RUN2_SCRIPT)
        cls.ns = load_run2_defs() if cls.have_script else None

    def test_soft_endpoint_matches_run2_script(self):
        if not self.have_script:
            self.skipTest("Run 2 script not available")
        for kind, seed in (("K", 1), ("V", 2), ("K", 3)):
            u = synth(250_000, seed, kind)
            for e in (0.76, 0.82, 0.88, 0.92):
                ref = self.ns["fit_soft_endpoint"](u, e)
                got = fit_soft_endpoint(u, e)
                self.assertAlmostEqual(ref["c"], got.meta["c"], places=12, msg=f"{kind} e={e}")
                np.testing.assert_array_equal(ref["levels"], got.levels)
                np.testing.assert_allclose(ref["thr"], got.thr, atol=1e-12)
                self.assertAlmostEqual(ref["J"], got.meta["J"], places=12)

    def test_soft_endpoint_is_grid_minimum(self):
        u = synth(100_000, 7, "V")
        for e in (0.76, 0.82, 0.88, 0.92):
            cb = fit_soft_endpoint(u, e)
            c = cb.meta["c"]
            w = 1.0 + 3.0 * u ** 2
            def J(cc):
                lv = np.array([-e, -cc, cc, e])
                return float(np.mean(w * (u - apply_codebook(u, lv, nn_thresholds(lv))) ** 2))
            base = J(c)
            for cc in np.round(np.arange(0.02, e - 0.02 + 1e-9, 0.001), 6):
                self.assertLessEqual(base, J(cc) + 1e-15)
            np.testing.assert_allclose(cb.levels, [-e, -c, c, e])

    def test_routing_decisions_reproduce_run2(self):
        if not os.path.exists(RUN2_JSON):
            self.skipTest("Run 2 results not available")
        with open(RUN2_JSON) as f:
            rt = json.load(f)["routing"]
        counts = {"K": 0, "V": 0}
        for li, d in rt["layers"].items():
            for role in ("K", "V"):
                x = d[role]
                if role == "K":
                    attn = {b: (x["E_logit"][b], 0.0) for b in ("EP2", "AEP2")}
                    elem = {b: (x["E_tail"][b], 0.0) for b in ("EP2", "AEP2")}
                else:
                    attn = {b: (0.0, x["E_out"][b]) for b in ("EP2", "AEP2")}
                    elem = {b: (0.0, x["E_recon"][b]) for b in ("EP2", "AEP2")}
                dec = LayerRouter.decide(role, attn, elem)
                self.assertEqual(dec["choice"], x["choice"], msg=f"layer {li} {role}")
                for b in ("EP2", "AEP2"):
                    self.assertAlmostEqual(dec["J"][b], x["J"][b], places=10)
                counts[role] += dec["choice"] == "AEP2"
        self.assertEqual(counts["K"], rt["n_AEP2"]["K"])
        self.assertEqual(counts["V"], rt["n_AEP2"]["V"])
        self.assertEqual(rt["table"]["K"].count("AEP2"), 0)
        self.assertEqual(rt["table"]["V"].count("AEP2"), 24)

    def test_saved_soft_codebooks_consistent(self):
        if not os.path.exists(RUN2_JSON):
            self.skipTest("Run 2 results not available")
        with open(RUN2_JSON) as f:
            cb = json.load(f)["codebooks"]
        for name, e in (("Soft76", 0.76), ("Soft82", 0.82), ("Soft88", 0.88), ("Soft92", 0.92)):
            for role in ("K", "V"):
                x = cb[name][role]
                self.assertAlmostEqual(x["e"], e)
                lv = x["levels"]
                np.testing.assert_allclose(lv, [-e, -x["c"], x["c"], e], atol=1e-9)
                # refinement moved c by at most one coarse step from the coarse optimum
                self.assertLessEqual(abs(x["c"] - x["grid_best_c"]), 0.005 + 1e-9)
                self.assertFalse(x["c_at_boundary"])


class TestCLIPresets(unittest.TestCase):
    def test_run2_preset(self):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_eval
        self.assertEqual(run_eval.expand_methods("run2"),
                         ["FP16", "C0_EP2", "C1_AEP2", "C2_AEP2K_EP2V", "C3_EP2K_AEP2V",
                          "C4_Soft82", "C5_Soft88", "C6_K76_V92", "C7_LayerRouted"])
        self.assertEqual(run_eval.expand_methods("run2-candidates")[0], "C0_EP2")
        self.assertEqual(run_eval.expand_methods("FP16,C4_Soft82,C4_Soft82"), ["FP16", "C4_Soft82"])
        for m in run_eval.RUN2_CANDIDATES:
            self.assertIn(m, run_eval.METHODS)


if __name__ == "__main__":
    unittest.main()
