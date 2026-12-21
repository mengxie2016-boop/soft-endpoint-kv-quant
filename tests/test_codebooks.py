import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.codebooks import (kivi_int, fit_ep2_mse, fit_lloyd_max_asym, fit_aep2, fit_soft_endpoint,  # noqa: E402
                           fit_soft_endpoint_asym, LayerRouter, Codebook, make_histogram)
from src.kv_quant import GroupQuantizer, bits_per_element, quantized_token_count, affine_norm  # noqa: E402


def synth(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.standard_t(3, size=n) * 0.25, -1, 1)


class TestCodebooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = synth()
        cls.h = make_histogram(cls.z)

    def check_valid(self, cb):
        lv, th = cb.levels, cb.thr
        self.assertEqual(len(lv), 4)
        self.assertTrue(np.all(np.diff(lv) > 0), f"not strictly monotone: {lv}")
        self.assertGreaterEqual(lv[0], -1.0 - 1e-12)
        self.assertLessEqual(lv[-1], 1.0 + 1e-12)
        self.assertEqual(len(th), 3)
        for i in range(3):
            self.assertTrue(lv[i] < th[i] < lv[i + 1])
        q = cb(np.linspace(-1, 1, 1001))
        self.assertTrue(set(np.unique(q)).issubset(set(lv)))

    def test_kivi(self):
        cb = kivi_int()
        self.check_valid(cb)
        np.testing.assert_allclose(cb.levels, [-1, -1 / 3, 1 / 3, 1], atol=1e-12)
        np.testing.assert_allclose(cb.thr, [-2 / 3, 0, 2 / 3], atol=1e-12)

    def test_ep2(self):
        cb = fit_ep2_mse(self.z)
        self.check_valid(cb)
        self.assertEqual(cb.outer, (-1.0, 1.0))
        self.assertLess(cb.mse(self.z), kivi_int().mse(self.z))

    def test_lloyd(self):
        cb = fit_lloyd_max_asym(self.z, hist=self.h)
        self.check_valid(cb)
        self.assertGreater(cb.levels[0], -1.0)
        self.assertLess(cb.levels[-1], 1.0)
        self.assertLess(cb.mse(self.z), fit_ep2_mse(self.z).mse(self.z))

    def test_aep2(self):
        a = fit_aep2(self.z, hist=self.h)
        lm = fit_lloyd_max_asym(self.z, hist=self.h)
        self.check_valid(a)
        # tail weighting pushes outer levels outward relative to unweighted Lloyd-Max
        self.assertGreater(a.levels[-1], lm.levels[-1])
        self.assertLess(a.levels[0], lm.levels[0])
        self.assertLessEqual(a.mse(self.z, 3.0), lm.mse(self.z, 3.0) + 1e-9)

    def test_soft(self):
        for e in (0.76, 0.82, 0.88, 0.92):
            cb = fit_soft_endpoint(self.z, e)
            self.check_valid(cb)
            self.assertAlmostEqual(cb.levels[0], -e)
            self.assertAlmostEqual(cb.levels[-1], e)
            self.assertAlmostEqual(-cb.levels[1], cb.levels[2])
        s = fit_soft_endpoint(self.z, 0.82)
        self.assertLess(s.levels[2], 0.82)

    def test_soft_asym(self):
        cb = fit_soft_endpoint_asym(self.z, 0.8, 0.9)
        self.check_valid(cb)
        self.assertAlmostEqual(cb.levels[0], -0.8)
        self.assertAlmostEqual(cb.levels[-1], 0.9)

    def test_router(self):
        cbs = {b: {r: Codebook(b, [-1, -0.3, 0.3, 1]) for r in ("K", "V")} for b in ("EP2", "AEP2")}
        router = LayerRouter(cbs, 4)

        def stats(li, role, idx):
            good = li < 2  # layers 0, 1 prefer AEP2; layers 2, 3 prefer EP2
            a = 0.5 if good else 1.5
            e = 0.6 if good else 1.2
            return {"EP2": (1.0, 1.0), "AEP2": (a, a)}, {"EP2": (1.0, 1.0), "AEP2": (e, e)}

        info = router.fit(stats, 4)
        self.assertEqual(info["table"]["K"], ["AEP2", "AEP2", "EP2", "EP2"])
        self.assertEqual(info["table"]["V"], ["AEP2", "AEP2", "EP2", "EP2"])
        self.assertEqual(info["routing_bits"], 8)
        for v in info["stability"].values():
            self.assertEqual(v, 100.0)
        self.assertEqual(len(router.layer_codebooks()["V"]), 4)


class TestQuantizer(unittest.TestCase):
    def test_bits(self):
        self.assertAlmostEqual(bits_per_element(2, 128), 2.25)
        self.assertEqual(quantized_token_count(2048, 128), 1920)
        self.assertEqual(quantized_token_count(2048, 0), 2048)
        self.assertEqual(quantized_token_count(200, 128), 0)

    def test_norm_bounds(self):
        g = np.random.default_rng(1).normal(size=(16, 128))
        z, c, r = affine_norm(g)
        self.assertGreaterEqual(z.min(), -1.0)
        self.assertLessEqual(z.max(), 1.0)
        np.testing.assert_allclose(c + r * z, g, atol=1e-6)

    def test_roundtrip_k_v(self):
        rng = np.random.default_rng(2)
        k = rng.normal(size=(1, 2, 2048, 128)).astype(np.float32)
        v = rng.normal(size=(1, 2, 2048, 128)).astype(np.float32)
        for cb in (kivi_int(), fit_ep2_mse(synth(10000)), fit_aep2(synth(10000))):
            gq = GroupQuantizer(cb, cb, G=128)
            for R in (128, 0):
                kh, nq = gq.simulate(k, "K", R=R)
                vh, nv = gq.simulate(v, "V", R=R)
                self.assertEqual(nq, quantized_token_count(2048, R))
                self.assertEqual(nv, nq)
                np.testing.assert_array_equal(kh[:, :, nq:, :], k[:, :, nq:, :])
                np.testing.assert_array_equal(vh[:, :, nv:, :], v[:, :, nv:, :])
                self.assertTrue(np.isfinite(kh).all() and np.isfinite(vh).all())
                self.assertGreater(np.mean((kh - k) ** 2), 0)

    def test_endpoint_preserved_by_hard_codebooks(self):
        rng = np.random.default_rng(3)
        k = rng.normal(size=(1, 1, 256, 128)).astype(np.float32)
        cb = fit_ep2_mse(synth(10000))
        kh, nq = GroupQuantizer(cb, cb).simulate(k, "K", R=0)
        # per-channel groups: group min / max are reproduced by the +-1 levels
        for d in range(128):
            for s in range(0, nq, 128):
                g = k[0, 0, s:s + 128, d]
                gh = kh[0, 0, s:s + 128, d]
                self.assertAlmostEqual(gh.max(), g.max(), places=4)
                self.assertAlmostEqual(gh.min(), g.min(), places=4)

    def test_per_layer_codebooks(self):
        rng = np.random.default_rng(4)
        k = rng.normal(size=(1, 1, 512, 128)).astype(np.float32)
        ep2, aep2 = fit_ep2_mse(synth(10000)), fit_aep2(synth(10000))
        a, _ = GroupQuantizer([ep2, aep2], [ep2, aep2]).simulate(k, "K", 0, layer_idx=0)
        b, _ = GroupQuantizer([ep2, aep2], [ep2, aep2]).simulate(k, "K", 0, layer_idx=1)
        c, _ = GroupQuantizer(aep2, aep2).simulate(k, "K", 0)
        np.testing.assert_allclose(b, c)
        self.assertFalse(np.allclose(a, b))


if __name__ == "__main__":
    unittest.main()
