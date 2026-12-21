"""Check the confirmation-run (Run 3) additions against the saved Run 3 results.

* saved 7B codebooks (EP2, AEP2, Soft72..Soft96) are reproduced in structure and are fixed points
  of the soft-endpoint fitting where the calibration samples allow a check;
* the 3B soft-endpoint codebooks are consistent with their outer levels;
* the theoretical KV-cache storage matches the saved memory accounting;
* CLI presets and options for the confirmation run exist and the configs file is consistent;
* LongBench splits (previous 40, new 60, full 100) and pooled bootstrap entries are consistent.
"""
import json
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from src.kv_quant import kv_cache_storage, quantized_token_count  # noqa: E402

RUN3 = os.path.join(ROOT, "results_reference", "v2_run3_results.json")
CFG = os.path.join(ROOT, "configs", "run3_confirmation.json")


def load(p):
    with open(p) as f:
        return json.load(f)


@unittest.skipUnless(os.path.exists(RUN3), "Run 3 reference results not available")
class TestRun3Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load(RUN3)

    def test_parity_with_previous_runs(self):
        p = self.d["parity"]
        self.assertTrue(all(p["7B_calibration_codebooks_vs_run2"].values()))
        for k in ("7B_fp16_ppl_vs_run1", "7B_ppl_R128_C6_K76_V92_vs_run2", "7B_ppl_R0_C6_K76_V92_vs_run2"):
            self.assertTrue(p[k]["identical"], k)
        self.assertEqual(self.d["errors"], [])

    def test_soft_codebooks_structure(self):
        for key in ("codebooks_7b", "codebooks_3b"):
            cb = self.d[key]
            for name, roles in cb.items():
                if not name.startswith("Soft"):
                    continue
                e = int(name[4:]) / 100.0
                for role in ("K", "V"):
                    x = roles[role]
                    self.assertAlmostEqual(x["e"], e)
                    np.testing.assert_allclose(x["levels"], [-e, -x["c"], x["c"], e], atol=1e-9)
                    self.assertLessEqual(abs(x["c"] - x["grid_best_c"]), 0.005 + 1e-9)
                    self.assertFalse(x["c_at_boundary"])
        for name in ("Soft72", "Soft80", "Soft96"):
            self.assertIn(name, self.d["codebooks_7b"])

    def test_neighborhood_of_c6(self):
        rows = {(r["R"], r["method"]): r for r in self.d["part1"]["nb_rows"]}
        c6_128 = rows[(128, "C6_K76_V92")]
        self.assertAlmostEqual(c6_128["ppl"], 8.042110703239228, places=12)
        k80 = rows[(128, "R3_K80_V92")]["boot_vs_C6"]
        self.assertLess(k80["ci_high"], 0.0)          # K80/V92 significantly better at R=128
        k88 = rows[(0, "R3_K76_V88")]["boot_vs_C6"]
        self.assertLess(k88["ci_high"], 0.0)          # K76/V88 significantly better at R=0

    def test_residual_window_chunk32(self):
        p1 = self.d["part1"]
        self.assertEqual(p1["rw_chunk"], 32)
        tab = p1["rw_table"]
        for m in ("KIVI-INT", "EP2-MSE", "AEP2-Both", "C4_Soft82", "C5_Soft88", "C6_K76_V92"):
            vals = [tab[m][str(R)] for R in (0, 32, 64, 128)]
            self.assertTrue(all(a > b for a, b in zip(vals, vals[1:])), m)   # monotone in R
        # 32-token chunks change the R=0 values strongly relative to the 128-token-chunk protocol
        ref = p1["rw_table_chunk128_reference"]
        self.assertLess(tab["KIVI-INT"]["0"], ref["KIVI-INT"]["0"] - 3.0)

    def test_longbench_splits(self):
        p2 = self.d["part2"]
        sc = p2["scores"]
        for m in p2["methods"]:
            for t in p2["tasks"]:
                a, b, c = (sc[k][t][m] for k in ("prev_0_39", "held_out_40_99", "full_0_99"))
                self.assertAlmostEqual((40 * a + 60 * b) / 100.0, c, places=1, msg=f"{m} {t}")
        full = {(b["method"], b["ref"]): b for b in p2["bootstrap"]["full_0_99"] if b["task"] == "ALL(pooled)"}
        self.assertGreater(full[("C6_K76_V92", "KIVI-INT")]["ci_low"], 0.0)
        e = full[("C6_K76_V92", "EP2-MSE")]
        self.assertLess(e["ci_low"], 0.0)
        self.assertGreater(e["ci_high"], 0.0)
        new = {(b["method"], b["ref"]): b for b in p2["bootstrap"]["held_out_40_99"] if b["task"] == "ALL(pooled)"}
        self.assertLess(new[("C6_K76_V92", "EP2-MSE")]["diff"], 0.0)

    def test_storage_accounting(self):
        rows = {r["method"]: r for r in self.d["part4"]["rows"]}
        fp = kv_cache_storage(2176, 28, 4, 128, quantized=False)
        q = kv_cache_storage(2176, 28, 4, 128, R=128)
        self.assertAlmostEqual(fp["kv_total_MB"], rows["FP16"]["kv_total_MB"], places=9)
        for m in ("KIVI-INT", "C5_Soft88", "C6_K76_V92"):
            for k in ("kv_quant_MB", "kv_scales_MB", "kv_residual_fp16_MB", "kv_total_MB",
                      "compression_vs_fp16", "quantized_tokens", "codebook_metadata_bytes"):
                self.assertAlmostEqual(q[k], rows[m][k], places=9, msg=f"{m} {k}")
        # fake quantization: measured peak memory identical for all methods
        self.assertEqual(len({r["peak_alloc_GB"] for r in rows.values()}), 1)

    def test_3b_soft_endpoints(self):
        rows = {(r["R"], r["method"]): r["ppl"] for r in self.d["part3"]["ppl"]}
        for R in (128, 0):
            for soft in ("C4_Soft82", "C5_Soft88", "C6_K76_V92"):
                for ref in ("KIVI-INT", "EP2-MSE", "LloydMax-Asym", "AEP2-Both"):
                    self.assertLess(rows[(R, soft)], rows[(R, ref)], f"R={R} {soft} {ref}")
            self.assertEqual(min(("C4_Soft82", "C5_Soft88", "C6_K76_V92"), key=lambda m: rows[(R, m)]), "C4_Soft82")
        boots = {(b["R"], b["method"], b["ref"]): b for b in self.d["part3"]["bootstrap"]}
        for R in (128, 0):
            for soft in ("C4_Soft82", "C5_Soft88", "C6_K76_V92"):
                for ref in ("KIVI-INT", "EP2-MSE", "LloydMax-Asym", "AEP2-Both"):
                    if (R, soft, ref) == (0, "C5_Soft88", "AEP2-Both"):
                        continue   # lower perplexity, but the paired interval includes zero
                    self.assertLess(boots[(R, soft, ref)]["ci_high"], 0.0, f"R={R} {soft} {ref}")
        b = boots[(0, "C5_Soft88", "AEP2-Both")]
        self.assertLess(b["diff"], 0.0)
        self.assertGreater(b["ci_high"], 0.0)


class TestRun3CLI(unittest.TestCase):
    def test_presets_and_configs(self):
        import run_eval
        self.assertEqual(run_eval.expand_methods("run3-neighborhood"),
                         ["C6_K76_V92", "R3_K72_V92", "R3_K80_V92", "R3_K76_V88", "R3_K76_V96"])
        self.assertEqual(run_eval.expand_methods("run3-longbench"),
                         ["FP16", "KIVI-INT", "EP2-MSE", "C5_Soft88", "C6_K76_V92"])
        for preset in ("run3-neighborhood", "run3-residual", "run3-longbench", "run3-3b"):
            for m in run_eval.METHOD_PRESETS[preset]:
                self.assertTrue(m == "FP16" or m in run_eval.METHODS, m)
        for m in run_eval.METHOD_PRESETS["run3-neighborhood"]:
            for cb in run_eval.METHODS[m]:
                self.assertIn(cb, run_eval.SOFT_E)
        self.assertEqual(run_eval.SOFT_E["Soft72"], 0.72)
        self.assertEqual(run_eval.SOFT_E["Soft80"], 0.80)
        self.assertEqual(run_eval.SOFT_E["Soft96"], 0.96)
        cfg = load(CFG)
        for name, c in cfg.items():
            if name.startswith("_"):
                continue
            for m in run_eval.expand_methods(c["methods"]):
                self.assertTrue(m == "FP16" or m in run_eval.METHODS, f"{name}: {m}")

    def test_new_options_defaults(self):
        import run_eval
        argv = sys.argv
        try:
            sys.argv = ["run_eval.py"]
            a = run_eval.parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(a.ppl_chunk, 128)
        self.assertEqual(a.lb_offset, 0)

    def test_chunk_granularity_argument(self):
        # with 128-token chunks, R=32 gives the same quantized-token count as R=128
        for T in range(128, 2049, 128):
            self.assertEqual(quantized_token_count(T, 32), quantized_token_count(T, 128))
        # with decisions every 32 tokens the counts can differ; emulate by checking the rule directly
        def nq_with_step(T_end, R, step):
            nq, T = 0, 0
            while T < T_end:
                T += step
                while (T - nq) - R >= 128:
                    nq += 128
            return nq
        diffs = [T for T in range(32, 2049, 32)
                 if nq_with_step(T, 32, 32) != nq_with_step(T, 128, 32)]
        self.assertTrue(diffs)
        same = [T for T in range(32, 2049, 32)
                if nq_with_step(T, 32, 128) != nq_with_step(T, 128, 128)]
        self.assertFalse(same)


if __name__ == "__main__":
    unittest.main()
