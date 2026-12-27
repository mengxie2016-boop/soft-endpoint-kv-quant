#!/usr/bin/env python3
"""Standalone Kaggle T4 x2 experiment. Enable Internet and select GPU T4 x2.
Run: python exp1_ablation_recal_bench.py
Results are saved incrementally under /kaggle/working/.
Quantization code is embedded verbatim from mengxie2016-boop/soft-endpoint-kv-quant.
"""
SOURCE_COMMIT = '1019543f559a29246ecb7f5128f41a44da911a27'
REVISIONS = {'unsloth/Llama-3.2-3B-Instruct': '006f5dcd1393c3add266de40994ba96225e9689d', 'Qwen/Qwen2.5-3B-Instruct': 'aa8e72537993ba99e69dfaafa59ed015b17504d1', 'Qwen/Qwen2.5-7B-Instruct': 'a09a35458c702b33eeacc393d103063234e8bc28'}
BENCH_BOOKS = {'KIVI': {'K': [-1.0, -0.333333, 0.333333, 1.0], 'V': [-1.0, -0.333333, 0.333333, 1.0]}, 'Soft82': {'K': [-0.82, -0.272, 0.272, 0.82], 'V': [-0.82, -0.26, 0.26, 0.82]}}
ORIGINAL_SOURCES = {}
ORIGINAL_SOURCES['codebooks'] = '"""Scalar 2-bit codebook family on the per-group normalized interval [-1, 1].\n\nEvery codebook is a 4-level nearest-neighbour quantizer defined by sorted reconstruction\nlevels and three decision thresholds placed at the midpoints between adjacent levels.\nAll codebooks operate on the *same* per-group min-max normalization used by KIVI\n(z = clip((g - c) / r, -1, 1)), so they share one storage layout and bit budget.\n\nMembers\n-------\nKIVI-INT        uniform levels {-1, -1/3, 1/3, 1}\nEP2-MSE         hard-endpoint-preserving {-1, -c, c, 1}, c chosen by unweighted z-MSE\nLloydMax-Asym   unconstrained 4-level Lloyd-Max (unweighted z-MSE), asymmetric\nAEP2            tail-weighted Lloyd-Max, weight w(u) = 1 + alpha |u|^2 (alpha = 3)\nSoftEndpoint    fixed outer levels {-e, e} (or {-e-, e+}), inner levels fitted with\n                the tail-weighted objective; C(e, alpha)\nLayerRouter     per layer and per role (K or V) selects EP2 or AEP2 (1 bit each)\n"""\nfrom __future__ import annotations\n\nfrom dataclasses import dataclass, field\nfrom typing import Dict, List, Optional, Sequence, Tuple\n\nimport numpy as np\n\nAEP2_ALPHA = 3.0\nAEP2_ITERS = 30\nAEP2_INIT = np.array([-0.95, -0.26, 0.26, 0.95], dtype=np.float64)\nEP2_C_GRID = np.round(np.linspace(0.05, 0.95, 91), 4)\n\n\n# ---------------------------------------------------------------------------\n# Basic utilities\n# ---------------------------------------------------------------------------\ndef nn_thresholds(levels: Sequence[float]) -> np.ndarray:\n    levels = np.sort(np.asarray(levels, dtype=np.float64))\n    return 0.5 * (levels[1:] + levels[:-1])\n\n\ndef make_histogram(s, nb: int = 4096) -> Tuple[np.ndarray, np.ndarray]:\n    s = np.clip(np.asarray(s).ravel(), -1.0, 1.0).astype(np.float64)\n    h, edges = np.histogram(s, bins=nb, range=(-1.0, 1.0))\n    ctr = 0.5 * (edges[1:] + edges[:-1])\n    return ctr, h.astype(np.float64)\n\n\ndef apply_codebook(z, levels, thr) -> np.ndarray:\n    z = np.asarray(z, dtype=np.float64)\n    return np.asarray(levels, dtype=np.float64)[np.searchsorted(np.asarray(thr), z, side="left")]\n\n\ndef weighted_mse(z, levels, thr, alpha: float = 0.0) -> float:\n    """mean(w (z - Q(z))^2) / mean(w) with w = 1 + alpha z^2 (alpha = 0: plain MSE)."""\n    z = np.asarray(z, dtype=np.float64)\n    q = apply_codebook(z, levels, thr)\n    w = 1.0 + alpha * z ** 2 if alpha > 0 else np.ones_like(z)\n    return float(np.sum(w * (q - z) ** 2) / np.sum(w))\n\n\n@dataclass\nclass Codebook:\n    name: str\n    levels: np.ndarray\n    thr: np.ndarray = field(default=None)\n    meta: dict = field(default_factory=dict)\n\n    def __post_init__(self):\n        self.levels = np.sort(np.asarray(self.levels, dtype=np.float64))\n        if self.thr is None:\n            self.thr = nn_thresholds(self.levels)\n        else:\n            self.thr = np.asarray(self.thr, dtype=np.float64)\n\n    def __call__(self, z):\n        return apply_codebook(z, self.levels, self.thr)\n\n    def mse(self, z, alpha: float = 0.0) -> float:\n        return weighted_mse(z, self.levels, self.thr, alpha)\n\n    @property\n    def outer(self) -> Tuple[float, float]:\n        return float(self.levels[0]), float(self.levels[-1])\n\n    def to_dict(self) -> dict:\n        return dict(name=self.name, levels=[float(x) for x in self.levels],\n                    thr=[float(x) for x in self.thr], meta=self.meta)\n\n\n# ---------------------------------------------------------------------------\n# Fixed and calibrated codebooks\n# ---------------------------------------------------------------------------\ndef kivi_int() -> Codebook:\n    """Uniform 2-bit codebook {-1, -1/3, 1/3, 1}."""\n    return Codebook("KIVI-INT", np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]))\n\n\ndef fit_ep2_mse(z, grid: np.ndarray = EP2_C_GRID) -> Codebook:\n    """Hard-endpoint-preserving {-1, -c, c, 1}; c minimizes unweighted z-MSE on a grid."""\n    z = np.asarray(z, dtype=np.float64).ravel()\n    best = None\n    for c in grid:\n        lv = np.array([-1.0, -float(c), float(c), 1.0])\n        th = nn_thresholds(lv)\n        e = float(np.mean((apply_codebook(z, lv, th) - z) ** 2))\n        if best is None or e < best[0]:\n            best = (e, float(c), lv, th)\n    return Codebook("EP2-MSE", best[2], best[3], meta=dict(c=best[1], cal_mse_z=best[0]))\n\n\ndef fit_lloyd_max_asym(z, k: int = 4, iters: int = 150, hist=None) -> Codebook:\n    """Unconstrained k-level Lloyd-Max minimizing unweighted z-MSE (allows asymmetry)."""\n    ctr, h = make_histogram(z) if hist is None else hist\n    cw = np.cumsum(h)\n    cb = np.sort(np.interp((np.arange(k) + 0.5) / k * cw[-1], cw, ctr))\n    for _ in range(iters):\n        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])\n        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, k - 1)\n        sums = np.bincount(bi, weights=h * ctr, minlength=k)\n        cnt = np.bincount(bi, weights=h, minlength=k)\n        new = np.sort(np.where(cnt > 0, sums / np.maximum(cnt, 1e-30), cb))\n        if np.max(np.abs(new - cb)) < 1e-10:\n            cb = new\n            break\n        cb = new\n    return Codebook("LloydMax-Asym", np.sort(cb), meta=dict(iters=iters))\n\n\ndef fit_aep2(z, alpha: float = AEP2_ALPHA, iters: int = AEP2_ITERS, init=AEP2_INIT, hist=None) -> Codebook:\n    """AEP2: 4-level tail-weighted Lloyd-Max minimizing E[(1 + alpha |u|^2)(u - Q(u))^2].\n\n    Fixed initialization, fixed iteration count, levels clamped to [-1, 1]; identical\n    to the calibration used in the screening runs.\n    """\n    ctr, h = make_histogram(z) if hist is None else hist\n    w = h * (1.0 + alpha * np.abs(ctr) ** 2)\n    cb = np.sort(np.asarray(init, dtype=np.float64)).copy()\n    for _ in range(iters):\n        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])\n        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, 3)\n        sums = np.bincount(bi, weights=w * ctr, minlength=4)\n        cnt = np.bincount(bi, weights=w, minlength=4)\n        cb = np.sort(np.clip(np.where(cnt > 0, sums / np.maximum(cnt, 1e-30), cb), -1.0, 1.0))\n    return Codebook(f"AEP2", cb, meta=dict(alpha=alpha, iters=iters, init=[float(x) for x in init]))\n\n\ndef soft_objective(u, levels, alpha: float = AEP2_ALPHA) -> float:\n    """J = mean((1 + alpha u^2)(u - Q(u))^2) on calibration samples u."""\n    u = np.asarray(u, dtype=np.float64)\n    lv = np.sort(np.asarray(levels, dtype=np.float64))\n    q = apply_codebook(u, lv, nn_thresholds(lv))\n    return float(np.mean((1.0 + alpha * u ** 2) * (u - q) ** 2))\n\n\ndef fit_soft_endpoint(u, e: float, alpha: float = AEP2_ALPHA, step: float = 0.005,\n                      fine: float = 0.001, cmin: float = 0.02) -> Codebook:\n    """Symmetric soft-endpoint codebook C(e, alpha) = {-e, -c, c, e}.\n\n    Outer level e is fixed in (0, 1]; inner level c in [cmin, e - 0.02] minimizes the\n    tail-weighted objective (grid step 0.005, local refinement 0.001).\n    e = 1 recovers a hard-endpoint codebook fitted with the tail-weighted objective.\n    """\n    u = np.asarray(u, dtype=np.float64).ravel()\n    cmax = e - 0.02\n    if cmax < cmin:\n        raise ValueError(f"outer level e={e} too small for cmin={cmin}")\n    grid = np.round(np.arange(cmin, cmax + 1e-9, step), 6)\n    vals = [soft_objective(u, [-e, -c, c, e], alpha) for c in grid]\n    ib = int(np.argmin(vals))\n    c0 = float(grid[ib])\n    lo, hi = max(cmin, c0 - step), min(cmax, c0 + step)\n    fg = np.round(np.arange(lo, hi + 1e-9, fine), 6)\n    fv = [soft_objective(u, [-e, -c, c, e], alpha) for c in fg]\n    jf = int(np.argmin(fv))\n    c = float(fg[jf])\n    lv = np.array([-e, -c, c, e])\n    return Codebook(f"SoftEndpoint(e={e:g})", lv, meta=dict(\n        e=float(e), c=c, alpha=alpha, J=float(fv[jf]),\n        c_at_boundary=bool(abs(c - cmin) < 1e-9 or abs(c - cmax) < 1e-9)))\n\n\ndef fit_soft_endpoint_asym(u, e_neg: float, e_pos: float, alpha: float = AEP2_ALPHA,\n                           step: float = 0.01, fine: float = 0.002, cmin: float = 0.02) -> Codebook:\n    """Asymmetric soft-endpoint codebook {-e-, -c-, c+, e+} with fixed outer levels.\n\n    Inner levels are found by coordinate descent on the tail-weighted objective over\n    grids (coarse step, then local refinement).\n    """\n    u = np.asarray(u, dtype=np.float64).ravel()\n\n    def search(fixed_cp: Optional[float], side: str, grid):\n        best = None\n        for c in grid:\n            cm = float(c) if side == "-" else fixed_cp\n            cp = float(c) if side == "+" else fixed_cp\n            lv = [-e_neg, -cm, cp, e_pos]\n            if not (lv[0] < lv[1] < lv[2] < lv[3]):\n                continue\n            j = soft_objective(u, lv, alpha)\n            if best is None or j < best[0]:\n                best = (j, float(c))\n        return best\n\n    gm = np.round(np.arange(cmin, max(cmin, e_neg - 0.02) + 1e-9, step), 6)\n    gp = np.round(np.arange(cmin, max(cmin, e_pos - 0.02) + 1e-9, step), 6)\n    cm, cp = float(gm[len(gm) // 3]), float(gp[len(gp) // 3])\n    for _ in range(6):\n        cm = search(cp, "-", gm)[1]\n        cp = search(cm, "+", gp)[1]\n    fm = np.round(np.arange(max(cmin, cm - step), min(e_neg - 0.02, cm + step) + 1e-9, fine), 6)\n    cm = search(cp, "-", fm)[1]\n    fp = np.round(np.arange(max(cmin, cp - step), min(e_pos - 0.02, cp + step) + 1e-9, fine), 6)\n    cp = search(cm, "+", fp)[1]\n    lv = np.array([-e_neg, -cm, cp, e_pos])\n    return Codebook(f"SoftEndpointAsym(e-={e_neg:g},e+={e_pos:g})", lv,\n                    meta=dict(e_neg=float(e_neg), e_pos=float(e_pos), c_neg=cm, c_pos=cp,\n                              alpha=alpha, J=soft_objective(u, lv, alpha)))\n\n\n# ---------------------------------------------------------------------------\n# Layer routing\n# ---------------------------------------------------------------------------\nclass LayerRouter:\n    """Per-layer, per-role selection between EP2 and AEP2 (1 bit per K/V per layer).\n\n    For layer l and role r in {K, V} the calibration objective of candidate b is\n        J_{l,K}(b) = 0.5 * E_logit(b)/E_logit(EP2) + 0.5 * E_tail(b)/E_tail(EP2)\n        J_{l,V}(b) = 0.5 * E_out(b)/E_out(EP2)   + 0.5 * E_recon(b)/E_recon(EP2)\n    where E_logit is the attention-logit MSE with only K quantized, E_out the\n    attention-output MSE with only V quantized (tail queries, quantized prefix of the\n    R=128 layout), E_tail the element-wise squared error on |z| > 0.8, and E_recon the\n    element-wise MSE on normalized z.  AEP2 is selected iff J(AEP2) < J(EP2).\n\n    Stability: the decision is repeated on a 70% / 30% split of the calibration\n    sequences and the agreement with the full-calibration decision is reported.\n    """\n\n    CANDIDATES = ("EP2", "AEP2")\n    TAIL_ABS = 0.8\n\n    def __init__(self, codebooks: Dict[str, Dict[str, Codebook]], n_layers: int):\n        """codebooks[b][role] -> Codebook for b in {EP2, AEP2}, role in {K, V}."""\n        self.cb = codebooks\n        self.n_layers = n_layers\n        self.table: Dict[str, List[str]] = {"K": [], "V": []}\n        self.details: dict = {}\n\n    @classmethod\n    def elementwise_terms(cls, z, cb_pair: Dict[str, Codebook]) -> Dict[str, Tuple[float, float]]:\n        """Returns {b: (E_tail, E_recon)} for normalized samples z."""\n        z = np.asarray(z, dtype=np.float64)\n        tail = np.abs(z) > cls.TAIL_ABS\n        out = {}\n        for b, cbk in cb_pair.items():\n            err2 = (cbk(z) - z) ** 2 if z.size else np.zeros(0)\n            out[b] = (float(err2[tail].mean()) if tail.any() else float("nan"),\n                      float(err2.mean()) if z.size else float("nan"))\n        return out\n\n    @staticmethod\n    def decide(role: str, attn: Dict[str, Tuple[float, float]],\n               elem: Dict[str, Tuple[float, float]]) -> dict:\n        """attn[b] = (E_logit, E_out); elem[b] = (E_tail, E_recon)."""\n        if role == "K":\n            a = {b: float(attn[b][0]) for b in attn}\n            c = {b: float(elem[b][0]) for b in elem}\n        elif role == "V":\n            a = {b: float(attn[b][1]) for b in attn}\n            c = {b: float(elem[b][1]) for b in elem}\n        else:\n            raise ValueError(role)\n        J = {}\n        for b in LayerRouter.CANDIDATES:\n            na = a[b] / a["EP2"] if a["EP2"] > 0 else 1.0\n            nc = c[b] / c["EP2"] if c["EP2"] > 0 else 1.0\n            J[b] = 0.5 * na + 0.5 * nc\n        choice = "AEP2" if J["AEP2"] < J["EP2"] else "EP2"\n        return dict(choice=choice, J=J, attn=a, elem=c)\n\n    def fit(self, stats_fn, n_cal_seq: int) -> dict:\n        """stats_fn(layer, role, seq_indices) -> (attn_terms, elem_terms).\n\n        Calibration sequences are split into the first 70% and the remaining 30%.\n        """\n        full = list(range(n_cal_seq))\n        if n_cal_seq >= 2:\n            n70 = max(1, int(round(0.7 * n_cal_seq)))\n            splits = {"full": full, "70": full[:n70], "30": full[n70:]}\n        else:\n            splits = {"full": full, "70": full, "30": full}\n        tabs = {p: {"K": [], "V": []} for p in splits}\n        for li in range(self.n_layers):\n            self.details[li] = {}\n            for role in ("K", "V"):\n                for p, idx in splits.items():\n                    attn, elem = stats_fn(li, role, idx)\n                    d = self.decide(role, attn, elem)\n                    tabs[p][role].append(d["choice"])\n                    if p == "full":\n                        self.details[li][role] = d\n        self.table = tabs["full"]\n        stability = {}\n        for role in ("K", "V"):\n            for p in ("70", "30"):\n                stability[f"{role}_{p}_vs_full_pct"] = 100.0 * sum(\n                    x == y for x, y in zip(tabs[p][role], tabs["full"][role])) / max(self.n_layers, 1)\n        return dict(table=self.table, split_tables={p: tabs[p] for p in ("70", "30")},\n                    stability=stability,\n                    n_aep2={r: int(sum(x == "AEP2" for x in self.table[r])) for r in ("K", "V")},\n                    routing_bits=2 * self.n_layers)\n\n    def layer_codebooks(self) -> Dict[str, List[Codebook]]:\n        return {role: [self.cb[b][role] for b in self.table[role]] for role in ("K", "V")}\n'
ORIGINAL_SOURCES['kv_quant'] = '"""Group-wise 2-bit KV-cache quantizer in the KIVI layout.\n\n* Keys   : per-channel groups of G = 128 consecutive tokens (per KV head, per channel).\n* Values : per-token groups of Gv channels (Gv = G if D % G == 0, else D if D < G, else gcd(D, G)).\n* Residual window R: the most recent tokens are kept in FP16.  A completed group of G\n  tokens is quantized once at least R newer tokens follow it, i.e. when\n  (T - n_quantized) - R >= G.  R = 128 keeps at least the last 128 tokens in FP16;\n  R = 0 quantizes every completed group.\n* Storage: 2 bits per element plus one FP16 minimum and one FP16 maximum per group of\n  128 elements = 2 + 32/128 = 2.25 bits/element.  All codebooks in this repository\n  share this layout, so the bit budget is identical; layer routing adds one bit per\n  layer and role (2 * n_layers bits in total), which is negligible.\n\nThe core routines are NumPy.  ``StreamingKVCache`` is a torch/transformers cache used\nfor model evaluation and is imported lazily.\n"""\nfrom __future__ import annotations\n\nimport math\nfrom typing import Dict, List, Optional, Sequence, Tuple, Union\n\nimport numpy as np\n\nfrom .codebooks import Codebook, nn_thresholds\n\nEPS = 1e-8\nCodebookSpec = Union[Codebook, Sequence[Codebook], None]\n\n\ndef bits_per_element(bits: int = 2, G: int = 128, param_bits: int = 16, n_params: int = 2) -> float:\n    """Average bits per element of the quantized part of the cache."""\n    return bits + n_params * param_bits / G\n\n\ndef value_group_size(D: int, G: int = 128) -> int:\n    return G if D % G == 0 else (D if D < G else math.gcd(D, G))\n\n\ndef affine_norm(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:\n    """Per-row min-max normalization to [-1, 1]; returns (z, center, half_range)."""\n    g = np.asarray(g, dtype=np.float64)\n    m = g.min(axis=1, keepdims=True)\n    M = g.max(axis=1, keepdims=True)\n    c = (M + m) * 0.5\n    r = (M - m) * 0.5 + EPS\n    z = np.clip((g - c) / r, -1.0, 1.0)\n    return z, c, r\n\n\ndef k_groups(k: np.ndarray) -> Tuple[np.ndarray, tuple]:\n    """k: (B, H, T, D) -> rows of G consecutive tokens for each (b, h, d)."""\n    B, H, T, D = k.shape\n    return np.asarray(k, dtype=np.float64).transpose(0, 1, 3, 2).reshape(-1, T), (B, H, T, D)\n\n\ndef k_ungroup(g: np.ndarray, shape: tuple) -> np.ndarray:\n    B, H, T, D = shape\n    return g.reshape(B, H, D, T).transpose(0, 1, 3, 2)\n\n\ndef v_groups(v: np.ndarray, Gv: int) -> np.ndarray:\n    return np.asarray(v, dtype=np.float64).reshape(-1, Gv)\n\n\nclass ScalarQuantizer:\n    """Nearest-neighbour scalar quantizer defined by levels and thresholds."""\n\n    def __init__(self, cb: Codebook):\n        self.levels = np.asarray(cb.levels, dtype=np.float64)\n        self.thr = np.asarray(cb.thr if cb.thr is not None else nn_thresholds(cb.levels), dtype=np.float64)\n        self.name = cb.name\n\n    def __call__(self, z):\n        return self.levels[np.searchsorted(self.thr, z, side="left")]\n\n    def codes(self, z):\n        return np.searchsorted(self.thr, z, side="left").astype(np.uint8)\n\n\nclass GroupQuantizer:\n    """Quantize / dequantize K or V blocks of G tokens with a (possibly per-layer) codebook.\n\n    The quantizer stores the normalized codes implicitly by returning dequantized\n    values (fake quantization), which is sufficient for accuracy evaluation.\n    """\n\n    def __init__(self, qk: CodebookSpec = None, qv: CodebookSpec = None, G: int = 128):\n        self.qk, self.qv, self.G = qk, qv, G\n\n    @staticmethod\n    def _pick(spec: CodebookSpec, layer_idx: int) -> Optional[ScalarQuantizer]:\n        if spec is None:\n            return None\n        if isinstance(spec, (list, tuple)):\n            spec = spec[layer_idx]\n        return ScalarQuantizer(spec)\n\n    def quantize_block(self, x: np.ndarray, kind: str, layer_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:\n        """x: (B, H, T, D) block with T == G (K) ; returns (dequantized, normalized z)."""\n        if kind == "K":\n            g, shape = k_groups(x)\n            q = self._pick(self.qk, layer_idx)\n        else:\n            Gv = value_group_size(x.shape[-1], self.G)\n            g = v_groups(x, Gv)\n            shape = tuple(x.shape)\n            q = self._pick(self.qv, layer_idx)\n        z, c, r = affine_norm(g)\n        if q is None:\n            gh = g\n        else:\n            gh = c + r * q(z)\n        out = k_ungroup(gh, shape) if kind == "K" else gh.reshape(shape)\n        return out, z\n\n    def simulate(self, x: np.ndarray, kind: str, R: int = 128, layer_idx: int = 0) -> Tuple[np.ndarray, int]:\n        """Apply streaming group quantization to a full (B, H, T, D) tensor.\n\n        Returns (tensor with quantized prefix, number of quantized tokens).\n        """\n        T = x.shape[-2]\n        out = np.array(x, dtype=np.float64, copy=True)\n        nq = 0\n        while (T - nq) - R >= self.G:\n            blk, _ = self.quantize_block(out[:, :, nq:nq + self.G, :], kind, layer_idx)\n            out[:, :, nq:nq + self.G, :] = blk\n            nq += self.G\n        return out, nq\n\n\ndef quantized_token_count(T: int, R: int = 128, G: int = 128) -> int:\n    """Number of tokens quantized by the streaming rule for a cache of length T."""\n    nq = 0\n    while (T - nq) - R >= G:\n        nq += G\n    return nq\n\n\ndef effective_bits_per_element(T: int, R: int = 128, G: int = 128, bits: int = 2) -> float:\n    """Bits per element including the FP16 residual window (for reporting only)."""\n    nq = quantized_token_count(T, R, G)\n    if T == 0:\n        return float("nan")\n    return (nq * bits_per_element(bits, G) + (T - nq) * 16.0) / T\n\n\n# ---------------------------------------------------------------------------\n# torch streaming cache (lazy import)\n# ---------------------------------------------------------------------------\ndef make_streaming_cache(qk=None, qv=None, R: int = 128, G: int = 128, collect: Optional[dict] = None):\n    """Create a transformers DynamicCache subclass implementing the streaming KIVI layout.\n\n    qk / qv: None (FP16), a Codebook, or a list of Codebooks indexed by layer (routing).\n    collect: optional dict that receives normalized z samples per kind (\'K\', \'V\').\n    """\n    import torch\n    from transformers.cache_utils import DynamicCache\n\n    class _TQ:\n        def __init__(self, cb: Codebook):\n            self.levels_cpu = torch.tensor(np.asarray(cb.levels), dtype=torch.float32)\n            self.thr_cpu = torch.tensor(np.asarray(cb.thr), dtype=torch.float32)\n            self._cache = {}\n\n        def qz(self, z):\n            key = str(z.device)\n            if key not in self._cache:\n                self._cache[key] = (self.levels_cpu.to(z.device), self.thr_cpu.to(z.device))\n            lv, th = self._cache[key]\n            return lv[torch.bucketize(z.contiguous(), th)]\n\n    def wrap(spec):\n        if spec is None:\n            return None\n        if isinstance(spec, (list, tuple)):\n            return [_TQ(c) for c in spec]\n        return _TQ(spec)\n\n    class StreamingKVCache(DynamicCache):\n        def __init__(self):\n            super().__init__()\n            self.qk, self.qv = wrap(qk), wrap(qv)\n            self.R, self.G = R, G\n            self.n_quant: Dict[int, int] = {}\n            self.collect = collect\n            self.Gv = None\n\n        def _get(self, i):\n            if hasattr(self, "layers"):\n                return self.layers[i].keys, self.layers[i].values\n            return self.key_cache[i], self.value_cache[i]\n\n        def _set(self, i, k, v):\n            if hasattr(self, "layers"):\n                self.layers[i].keys, self.layers[i].values = k, v\n            else:\n                self.key_cache[i], self.value_cache[i] = k, v\n\n        def _block(self, x, kind, layer_idx):\n            if kind == "K":\n                B, H, T, D = x.shape\n                g = x.float().permute(0, 1, 3, 2).reshape(-1, T)\n                q = self.qk\n            else:\n                D = x.shape[-1]\n                if self.Gv is None:\n                    self.Gv = value_group_size(D, self.G)\n                g = x.float().reshape(-1, self.Gv)\n                q = self.qv\n            if isinstance(q, list):\n                q = q[layer_idx]\n            m = g.amin(1, keepdim=True)\n            M = g.amax(1, keepdim=True)\n            c = (M + m) * 0.5\n            r = (M - m) * 0.5 + EPS\n            z = ((g - c) / r).clamp(-1.0, 1.0)\n            if self.collect is not None:\n                self.collect.setdefault(kind, []).append(z.reshape(-1).detach().float().cpu())\n            if q is None:\n                return x\n            gh = (c + r * q.qz(z)).to(x.dtype)\n            if kind == "K":\n                B, H, T, D = x.shape\n                return gh.reshape(B, H, D, T).permute(0, 1, 3, 2)\n            return gh.reshape(x.shape)\n\n        def update(self, key_states, value_states, layer_idx, *args, **kwargs):\n            k, v = super().update(key_states, value_states, layer_idx, *args, **kwargs)\n            if k is None:\n                k, v = self._get(layer_idx)\n            T = k.shape[-2]\n            nq = self.n_quant.get(layer_idx, 0)\n            if (T - nq) - self.R >= self.G:\n                k, v = k.clone(), v.clone()\n                while (T - nq) - self.R >= self.G:\n                    k[:, :, nq:nq + self.G, :] = self._block(k[:, :, nq:nq + self.G, :], "K", layer_idx)\n                    v[:, :, nq:nq + self.G, :] = self._block(v[:, :, nq:nq + self.G, :], "V", layer_idx)\n                    nq += self.G\n                self.n_quant[layer_idx] = nq\n                self._set(layer_idx, k, v)\n            else:\n                self.n_quant.setdefault(layer_idx, nq)\n            return k, v\n\n    return StreamingKVCache()\n\n\n\ndef kv_cache_storage(T: int, n_layers: int, n_kv_heads: int, head_dim: int, R: int = 128, G: int = 128,\n                     quantized: bool = True, bits: int = 2, n_levels: int = 4) -> Dict[str, float]:\n    """Theoretical KV-cache storage of the KIVI layout for a cache of length T (all layers).\n\n    Quantized part: bits-bit codes plus one FP16 minimum and one FP16 maximum per group of G\n    elements; the unquantized residual (recent tokens) is stored in FP16.  The codebook metadata is\n    n_levels FP32 levels per role (K and V), shared by all layers; thresholds are level midpoints\n    and are not stored.  Returns sizes in MB (2**20 bytes) and the compression ratio against FP16.\n    """\n    nq = quantized_token_count(T, R, G) if quantized else 0\n    elems_kv = 2 * n_layers * n_kv_heads * head_dim * T\n    q_elems = 2 * n_layers * n_kv_heads * head_dim * nq\n    quant_bits = float(bits) * q_elems\n    n_blocks = nq // G\n    k_groups_n = n_layers * n_kv_heads * head_dim * n_blocks\n    Gv = value_group_size(head_dim, G)\n    v_groups_n = n_layers * n_kv_heads * nq * (head_dim // Gv)\n    scale_bits = 32.0 * (k_groups_n + v_groups_n)\n    resid_bits = 16.0 * (elems_kv - q_elems)\n    cb_bytes = 0 if nq == 0 else 2 * n_levels * 4\n    mb = 8 * 2 ** 20\n    total_mb = (quant_bits + scale_bits + resid_bits) / mb + cb_bytes / 2 ** 20\n    fp16_mb = 16.0 * elems_kv / mb\n    return dict(cache_len=T, quantized_tokens=nq, kv_quant_MB=quant_bits / mb, kv_scales_MB=scale_bits / mb,\n                kv_residual_fp16_MB=resid_bits / mb, codebook_metadata_bytes=cb_bytes, kv_total_MB=total_mb,\n                fp16_equiv_MB=fp16_mb, compression_vs_fp16=fp16_mb / total_mb if total_mb else float("nan"))\n'
ORIGINAL_SOURCES['longbench'] = '"""LongBench prompts and official scoring for LCC, TriviaQA and HotpotQA.\n\nPrompt templates and metrics follow the official LongBench evaluation code.\nLCC uses the raw prompt; TriviaQA and HotpotQA use the Qwen2.5-Instruct chat template\nwith a concise-answer system instruction.\n"""\nfrom __future__ import annotations\n\nimport json\nimport os\nimport re\nimport string\nimport urllib.request\nimport zipfile\nfrom collections import Counter\n\nLONGBENCH_ZIP_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"\n\nDATASET2PROMPT = {\n    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\\n\\nThe following are given passages.\\n{context}\\n\\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\\n\\nQuestion: {input}\\nAnswer:",\n    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\\n\\n{context}\\n\\n{input}",\n    "lcc": "Please complete the code given below. \\n{context}Next line of code:\\n",\n}\nDATASET2MAXGEN = {"hotpotqa": 32, "triviaqa": 32, "lcc": 64}\nTASK_METRIC_NAME = {"hotpotqa": "QA F1", "triviaqa": "QA F1", "lcc": "Code Sim"}\nCHAT_TASKS = {"triviaqa", "hotpotqa"}\nCHAT_SYSTEM = "Answer the question concisely with only the short answer."\nFIRST_LINE_TASKS = {"triviaqa"}\n\n\ndef ensure_longbench(data_dir: str) -> str:\n    root = os.path.join(data_dir, "data")\n    if os.path.isdir(root) and os.path.exists(os.path.join(root, "lcc.jsonl")):\n        return root\n    os.makedirs(data_dir, exist_ok=True)\n    zp = os.path.join(data_dir, "data.zip")\n    if not os.path.exists(zp):\n        urllib.request.urlretrieve(LONGBENCH_ZIP_URL, zp)\n    with zipfile.ZipFile(zp) as z:\n        z.extractall(data_dir)\n    return root\n\n\ndef load_task(root: str, task: str):\n    with open(os.path.join(root, f"{task}.jsonl"), encoding="utf-8") as f:\n        return [json.loads(l) for l in f]\n\n\ndef normalize_answer(s):\n    s = re.sub(r"\\b(a|an|the)\\b", " ", s.lower())\n    s = "".join(ch for ch in s if ch not in set(string.punctuation))\n    return " ".join(s.split())\n\n\ndef f1_score(prediction, ground_truth):\n    common = Counter(prediction) & Counter(ground_truth)\n    num_same = sum(common.values())\n    if num_same == 0:\n        return 0\n    p = num_same / len(prediction)\n    r = num_same / len(ground_truth)\n    return 2 * p * r / (p + r)\n\n\ndef qa_f1_score(prediction, ground_truth):\n    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())\n\n\ndef _levenshtein(a, b):\n    if a == b:\n        return 0\n    if not a:\n        return len(b)\n    if not b:\n        return len(a)\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i]\n        for j, cb in enumerate(b, 1):\n            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))\n        prev = cur\n    return prev[-1]\n\n\ndef fuzz_ratio(a, b):\n    """Equivalent of fuzzywuzzy.fuzz.ratio: round(100 * (len(a)+len(b) - lev) / (len(a)+len(b)))."""\n    if len(a) + len(b) == 0:\n        return 100\n    return int(round(100.0 * (len(a) + len(b) - _levenshtein(a, b)) / (len(a) + len(b))))\n\n\ndef lcc_pred_line(prediction):\n    for line in prediction.lstrip("\\n").split("\\n"):\n        if ("`" not in line) and ("#" not in line) and ("//" not in line):\n            return line\n    return ""\n\n\ndef code_sim_score(prediction, ground_truth):\n    return fuzz_ratio(lcc_pred_line(prediction), ground_truth) / 100\n\n\nTASK_METRIC = {"hotpotqa": qa_f1_score, "triviaqa": qa_f1_score, "lcc": code_sim_score}\n\n\ndef score_example(task, prediction, answers) -> float:\n    if task in FIRST_LINE_TASKS:\n        prediction = prediction.lstrip("\\n").split("\\n")[0]\n    return float(max(TASK_METRIC[task](prediction, gt) for gt in answers))\n\n\ndef first_line_qa_score(prediction, answers) -> float:\n    p = prediction.lstrip("\\n").split("\\n")[0]\n    return float(max(qa_f1_score(p, gt) for gt in answers))\n\n\ndef build_prompt_ids(tok, task, ex, max_input_len):\n    """Official raw prompt with middle truncation."""\n    prompt = DATASET2PROMPT[task].format(**ex)\n    ids = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]\n    raw_len = int(ids.numel())\n    truncated = False\n    if raw_len > max_input_len:\n        half = int(max_input_len / 2)\n        prompt = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)\n        ids = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]\n        truncated = True\n    return ids, raw_len, truncated\n\n\ndef build_prompt_ids_chat(tok, task, ex, max_input_len):\n    """LCC: raw prompt.  QA: official prompt inside the Instruct chat template."""\n    if task not in CHAT_TASKS:\n        return build_prompt_ids(tok, task, ex, max_input_len)\n    prompt = DATASET2PROMPT[task].format(**ex)\n\n    def render(p):\n        msgs = [{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": p}]\n        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)\n        return tok(text, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]\n\n    ids = render(prompt)\n    raw_len = int(ids.numel())\n    truncated = False\n    if raw_len > max_input_len:\n        p_ids = tok(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]\n        budget = max_input_len - (raw_len - int(p_ids.numel()))\n        half = int(budget / 2)\n        prompt = tok.decode(p_ids[:half], skip_special_tokens=True) + tok.decode(p_ids[-half:], skip_special_tokens=True)\n        ids = render(prompt)\n        truncated = True\n    return ids, raw_len, truncated\n'
ORIGINAL_SOURCES['metrics'] = '"""Paired bootstrap confidence intervals."""\nfrom __future__ import annotations\n\nimport numpy as np\n\n\ndef paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 2026):\n    """Paired bootstrap of mean(a - b) over examples; returns diff and percentile 95% CI."""\n    a = np.asarray(a, dtype=np.float64)\n    b = np.asarray(b, dtype=np.float64)\n    d = a - b\n    n = len(d)\n    if n == 0:\n        return None\n    rng = np.random.default_rng(seed)\n    idx = rng.integers(0, n, size=(n_boot, n))\n    means = d[idx].mean(axis=1)\n    return dict(diff=float(d.mean()), ci_low=float(np.percentile(means, 2.5)),\n                ci_high=float(np.percentile(means, 97.5)), n=int(n))\n'
# Shared runtime. Original quantization modules are embedded verbatim below.
import os, sys, gc, json, math, time, csv, types, argparse, subprocess, tempfile
import hashlib, traceback, signal, inspect, random, re, shutil
from pathlib import Path

def _ensure_deps():
    import importlib.util
    need = {"numpy":"numpy", "torch":"torch", "transformers":"transformers",
            "datasets":"datasets", "accelerate":"accelerate", "pandas":"pandas",
            "pyarrow":"pyarrow", "huggingface_hub":"huggingface_hub"}
    missing = [p for m,p in need.items() if importlib.util.find_spec(m) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)

if os.environ.get("SE_WORKER") is None and __name__ == "__main__":
    _ensure_deps()

import numpy as np
import torch

def _load_original():
    pkg = types.ModuleType("src")
    pkg.__path__ = []
    sys.modules["src"] = pkg
    mods = {}
    for name in ("codebooks", "kv_quant", "longbench", "metrics"):
        mod = types.ModuleType("src." + name)
        mod.__package__ = "src"
        mod.__file__ = "<embedded src/" + name + ".py>"
        sys.modules["src." + name] = mod
        setattr(pkg, name, mod)
        exec(compile(ORIGINAL_SOURCES[name], mod.__file__, "exec"), mod.__dict__)
        mods[name] = mod
    return mods

_M = _load_original()
CBM, KV, LB, MET = (_M[n] for n in ("codebooks", "kv_quant", "longbench", "metrics"))
SEQ, G, SEED = 2048, 128, 2026
MIB = 2 ** 20

def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)

def clean_json(x):
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.generic):
        return clean_json(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x

def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
    os.replace(tmp, path)

def save_json(path, obj):
    atomic_text(path, json.dumps(clean_json(obj), ensure_ascii=False, indent=1))

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def keyhash(x):
    return hashlib.sha256(json.dumps(clean_json(x), sort_keys=True).encode()).hexdigest()[:20]

def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def boot(a, b, n=10000):
    if len(a) == 0:
        return None
    return MET.paired_bootstrap(a, b, n_boot=n, seed=SEED)

def stratified_boot(per_task, n=10000):
    """Resample paired examples independently within each task; macro-average tasks."""
    rng = np.random.default_rng(SEED)
    draws, means = [], []
    for task in sorted(per_task):
        d = np.asarray(per_task[task], dtype=np.float64)
        if not len(d):
            continue
        means.append(float(d.mean()))
        chunks = []
        for s in range(0, n, 1000):
            z = min(1000, n-s)
            chunks.append(d[rng.integers(0, len(d), size=(z,len(d)))].mean(axis=1))
        draws.append(np.concatenate(chunks))
    if not means:
        return None
    v = np.mean(draws, axis=0)
    return dict(diff=float(np.mean(means)), ci_low=float(np.percentile(v,2.5)),
                ci_high=float(np.percentile(v,97.5)),
                n=int(sum(len(x) for x in per_task.values())), tasks=len(means))

def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None

def read_jobs(out):
    jobs = {}
    for p in sorted((Path(out)/"jobs").glob("*.json")):
        j = read_json(p)
        jobs[j["id"]] = j
    # Include partial work if the process stopped before completing a job.
    for p in sorted((Path(out)/"partial").glob("*.json")):
        j = read_json(p)
        jid = j["id"]
        if jid in jobs and jobs[jid].get("complete"):
            continue
        if jid not in jobs:
            jobs[jid] = dict(id=jid, meta=j["meta"], n=j["n"], items={}, complete=False)
        jobs[jid]["items"].update(j["items"])
    return jobs

def finalize(out, status=None):
    out = Path(out)
    jobs = read_jobs(out)
    records = {}
    for p in sorted((out/"records").glob("*.json")):
        r = read_json(p)
        records[r["name"]] = r["data"]
    rows = []
    for j in jobs.values():
        m = j["meta"]
        vals = [j["items"][str(i)] for i in range(j["n"]) if str(i) in j["items"]]
        if m.get("kind") == "ppl":
            row = {k:v for k,v in m.items() if k not in ("codebooks",)}
            row.update(n=len(vals), expected=j["n"], complete=j["complete"])
            if vals:
                nll = mean([v["nll"] for v in vals])
                row.update(nll=nll, ppl=math.exp(nll))
            rows.append(row)
    # Aliases refer to previously computed identical codebooks.
    for name, data in records.items():
        if "/alias/" in name:
            j = jobs.get(data["job"])
            if j:
                m = data["meta"]
                vals = [j["items"][str(i)] for i in range(j["n"]) if str(i) in j["items"]]
                row = {k:v for k,v in m.items() if k != "codebooks"}
                row.update(n=len(vals), expected=j["n"], complete=j["complete"], reused=True)
                if vals:
                    nll=mean([v["nll"] for v in vals])
                    row.update(nll=nll,ppl=math.exp(nll))
                rows.append(row)
        elif name.startswith("bench/"):
            rows.append(dict(kind="benchmark", **data))
    summaries = {}
    for name,data in records.items():
        if "/summary/" in name:
            summaries[name[len("summary/"):]] = data
            if isinstance(data, dict) and "rows" in data:
                rows.extend(data["rows"])
    old = read_json(out/"results.json") if (out/"results.json").exists() else {}
    result = dict(source_commit=SOURCE_COMMIT,
                  status=status or old.get("status","running"),
                  config=read_json(out/"config.json") if (out/"config.json").exists() else {},
                  records=records, jobs=jobs, rows=rows)
    save_json(out/"results.json", result)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=cols or ["kind"])
    w.writeheader()
    for r in rows:
        w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                    for k,v in clean_json(r).items()})
    atomic_text(out/"results.csv",buf.getvalue())
    return result

class Runtime:
    def __init__(self, args, model_id, phase):
        self.a=args
        self.model_id=model_id
        self.phase=phase
        self.rank=int(os.environ.get("SE_RANK","0"))
        self.world=int(os.environ.get("SE_WORLD","1"))
        self.out=Path(args.out)
        self.sync=Path(os.environ["SE_SYNC"])
        self.bc=0
        self.start=float(os.environ.get("SE_START",time.time()))
        self.samples={}
        self.fits={}
        self.data={}
        self.ppl_cache={}
        self.durations={}
        self.model=None
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        random.seed(SEED)

    def remaining(self):
        return self.a.budget_min*60 - (time.time()-self.start)

    def barrier(self):
        self.bc += 1
        p=self.sync/f"{self.bc}_{self.rank}"
        p.touch()
        while not all((self.sync/f"{self.bc}_{r}").exists() for r in range(self.world)):
            time.sleep(.02)

    def record(self,name,data):
        name=f"{self.phase}/{name}"
        if self.rank==0:
            save_json(self.out/"records"/(keyhash(name)+".json"),dict(name=name,data=data))
            finalize(self.out)
        self.barrier()

    def get_record(self,name):
        name=f"{self.phase}/{name}"
        p=self.out/"records"/(keyhash(name)+".json")
        return read_json(p)["data"] if p.exists() else None

    def shared(self,name,fn):
        """Compute once on rank 0 and share a JSON-serializable result."""
        full=f"{self.phase}/{name}"
        p=self.out/"records"/(keyhash(full)+".json")
        if self.rank==0 and not p.exists():
            data=fn()
            save_json(p,dict(name=full,data=data))
            finalize(self.out)
        self.barrier()
        return read_json(p)["data"]

    def load(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, logging
        logging.set_verbosity_error()
        if self.a.smoke:
            from transformers import LlamaConfig, LlamaForCausalLM
            cfg=LlamaConfig(vocab_size=128,hidden_size=64,intermediate_size=128,
                            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                            head_dim=32,max_position_embeddings=8192)
            self.model=LlamaForCausalLM(cfg).eval()
            self.tok=SmokeTokenizer()
            self.dev=torch.device("cpu")
        else:
            rev=REVISIONS.get(self.model_id)
            self.tok=AutoTokenizer.from_pretrained(self.model_id,revision=rev,token=False)
            kw=dict(attn_implementation="sdpa",token=False,revision=rev)
            if self.phase=="7b":
                n=torch.cuda.device_count()
                kw.update(device_map="auto",max_memory={i:"13GiB" for i in range(n)})
            else:
                kw.update(device_map={"":0})
            try:
                self.model=AutoModelForCausalLM.from_pretrained(
                    self.model_id,dtype=torch.float16,**kw).eval()
            except TypeError as e:
                if "dtype" not in str(e):
                    raise
                self.model=AutoModelForCausalLM.from_pretrained(
                    self.model_id,torch_dtype=torch.float16,**kw).eval()
            self.dev=self.model.get_input_embeddings().weight.device
        params=inspect.signature(self.model.forward).parameters
        self.cache_arg="cache" if "cache" in params else "past_key_values"
        self.has_keep="logits_to_keep" in params
        self.eos=set()
        ge=getattr(self.model.generation_config,"eos_token_id",None)
        self.eos.update(int(x) for x in (ge if isinstance(ge,(list,tuple)) else [ge]) if ge is not None)
        if self.tok.eos_token_id is not None:
            self.eos.add(int(self.tok.eos_token_id))
        import transformers
        self.shared("environment",lambda:dict(
            model=self.model_id,revision=REVISIONS.get(self.model_id),
            torch=torch.__version__,transformers=transformers.__version__,
            workers=self.world,gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            G=G,seed=SEED,ppl_chunk=128,smoke=self.a.smoke))

    def fwd(self,ids,cache,last=False):
        ids=torch.as_tensor(ids,dtype=torch.long,device=self.dev).reshape(1,-1)
        kw={self.cache_arg:cache,"use_cache":True}
        if last and self.has_keep:
            kw["logits_to_keep"]=1
        with torch.inference_mode():
            out=self.model(input_ids=ids,**kw).logits
        return out[0,-1] if last else out[0]

    def cache(self,spec,R):
        if spec is None:
            return KV.make_streaming_cache(None,None,R=R,G=G)
        def cb(role):
            d=spec.get(role)
            return None if d is None else CBM.Codebook(d["name"],d["levels"],d.get("thr"),d.get("meta",{}))
        return KV.make_streaming_cache(cb("K"),cb("V"),R=R,G=G)

    def wiki(self,split):
        key=("wiki",split)
        if key not in self.data:
            if self.a.smoke:
                gen=torch.Generator().manual_seed({"train":1,"validation":2,"test":3}[split])
                self.data[key]=torch.randint(3,128,(4096,),generator=gen)
            else:
                try:
                    from datasets import load_dataset
                    ds=load_dataset("Salesforce/wikitext","wikitext-2-raw-v1",split=split,token=False)
                    texts=ds["text"]
                except Exception:
                    import pandas as pd
                    fn=f"{split}-00000-of-00001.parquet"
                    texts=pd.read_parquet(f"hf://datasets/Salesforce/wikitext/wikitext-2-raw-v1/{fn}")["text"].tolist()
                self.data[key]=self.tok("\n\n".join(texts),return_tensors="pt").input_ids[0]
        return self.data[key]

    def c4(self,split):
        key=("c4",split)
        if key not in self.data:
            need=8*SEQ
            if self.a.smoke:
                gen=torch.Generator().manual_seed(10 if split=="train" else 11)
                self.data[key]=torch.randint(3,128,(need,),generator=gen)
                return self.data[key]
            def collect(it):
                texts=[]
                ids=None
                for ex in it:
                    t=ex["text"]
                    if not t.strip():
                        continue
                    texts.append(t)
                    if len(texts)%16==0:
                        ids=self.tok("\n\n".join(texts),return_tensors="pt").input_ids[0]
                        if len(ids)>=need:
                            return ids[:need]
                if texts:
                    ids=self.tok("\n\n".join(texts),return_tensors="pt").input_ids[0]
                if ids is None or len(ids)<need:
                    raise RuntimeError("Not enough C4 tokens")
                return ids[:need]
            try:
                from datasets import load_dataset
                ds=load_dataset("allenai/c4","en",split=split,streaming=True,token=False)
                self.data[key]=collect(ds)
            except Exception as e:
                log("C4 streaming failed; using direct shard:",repr(e))
                import urllib.request,gzip
                shard="c4-train.00000-of-01024.json.gz" if split=="train" else "c4-validation.00000-of-00008.json.gz"
                url="https://huggingface.co/datasets/allenai/c4/resolve/main/en/"+shard
                with urllib.request.urlopen(url,timeout=120) as resp:
                    with gzip.GzipFile(fileobj=resp) as f:
                        self.data[key]=collect(json.loads(line) for line in f)
        return self.data[key]

    def seqs(self,domain,split,n,length=SEQ):
        ids=self.wiki(split) if domain=="wiki" else self.c4(split)
        if self.a.smoke:
            length=min(length,384)
        if len(ids)<n*length:
            raise RuntimeError(f"Insufficient data: {domain}/{split}")
        return [ids[i*length:(i+1)*length].clone() for i in range(n)]

    def collect(self,domain,R):
        key=(domain,R)
        if key in self.samples:
            return self.samples[key]
        path=self.out/"calibration_samples"/f"{self.phase}_{domain}_R{R}.npz"
        if self.rank==0 and not path.exists():
            col={}
            n=1 if self.a.smoke else 4
            for ids in self.seqs(domain,"train",n):
                cache=KV.make_streaming_cache(None,None,R=R,G=G,collect=col)
                for s in range(0,len(ids),128):
                    self.fwd(ids[s:s+128],cache,last=True)
                del cache
            rng=np.random.default_rng(SEED)
            arr={}
            for kind in ("K","V"):
                z=torch.cat(col[kind]).numpy().astype(np.float64)
                if z.size>250000:
                    z=z[rng.choice(z.size,250000,replace=False)]
                arr[kind]=z
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            with open(tmp,"wb") as f:
                np.savez(f,**arr)
            os.replace(tmp,path)
            del col,arr
            free()
        self.barrier()
        with np.load(path) as f:
            self.samples[key]={k:f[k].copy() for k in ("K","V")}
        return self.samples[key]

    def fit(self,domain,R,method):
        """method: ('kivi',), ('ep2',), or ('soft', eK, eV, alpha)."""
        ident=dict(domain=domain,R=R,method=list(method))
        name="fit/"+keyhash(ident)
        if name in self.fits:
            return self.fits[name]
        # All workers must observe the same existence state before branching.
        self.barrier()
        existing=self.get_record(name)
        self.barrier()
        if existing is not None:
            self.fits[name]=existing["codebooks"]
            return self.fits[name]
        samples=None if method[0]=="kivi" else self.collect(domain,R)
        def compute():
            spec={}
            for idx,role in enumerate(("K","V")):
                if method[0]=="kivi":
                    cb=CBM.kivi_int()
                elif method[0]=="ep2":
                    cb=CBM.fit_ep2_mse(samples[role])
                else:
                    cb=CBM.fit_soft_endpoint(samples[role],float(method[1+idx]),alpha=float(method[3]))
                spec[role]=cb.to_dict()
            return dict(**ident,codebooks=spec)
        # Avoid rewriting the large combined result for every individual fit.
        full=f"{self.phase}/{name}"
        p=self.out/"records"/(keyhash(full)+".json")
        if self.rank==0:
            save_json(p,dict(name=full,data=compute()))
        self.barrier()
        self.fits[name]=read_json(p)["data"]["codebooks"]
        return self.fits[name]

    def distributed(self,meta,n,fn,priority=False):
        meta=dict(model=self.model_id,**meta)
        jid=keyhash(dict(phase=self.phase,meta=meta,n=n))
        final=self.out/"jobs"/(jid+".json")
        partial=self.out/"partial"/f"{jid}_{self.rank}.json"
        decision=self.sync/f"decision_{self.bc}"
        if self.rank==0:
            done=final.exists() and read_json(final).get("complete",False)
            kind=meta.get("kind","other")
            estimate=self.durations.get(kind,0)
            reserve=0 if priority else 60
            skip=(not done and self.remaining()<max(reserve,estimate+reserve))
            save_json(decision,dict(done=done,skip=skip))
        self.barrier()
        dec=read_json(decision)
        self.barrier()
        if dec["done"]:
            return read_json(final)
        if dec["skip"]:
            self.record("skipped/"+jid,dict(meta=meta,reason="time budget"))
            if self.rank==0: log("SKIP (time budget)",meta.get("method"),meta.get("kind"))
            return None

        previous={}
        if final.exists():
            previous.update(read_json(final)["items"])
        for p in (self.out/"partial").glob(jid+"_*.json"):
            previous.update(read_json(p)["items"])
        mine={k:v for k,v in previous.items() if int(k)%self.world==self.rank}
        t0=time.time()
        for i in range(self.rank,n,self.world):
            if str(i) in previous:
                continue
            mine[str(i)]=fn(i)
            # Durable per-item checkpoints; combined files are refreshed per sub-experiment.
            save_json(partial,dict(id=jid,meta=meta,n=n,items=mine))
            if self.remaining() < -120:
                break
        self.barrier()
        if self.rank==0:
            items={}
            for p in (self.out/"partial").glob(jid+"_*.json"):
                items.update(read_json(p)["items"])
            complete=len(items)==n
            save_json(final,dict(id=jid,meta=meta,n=n,items=items,complete=complete,
                                 elapsed_s=time.time()-t0))
            for p in (self.out/"partial").glob(jid+"_*.json"):
                p.unlink()
            finalize(self.out)
            log(self.phase,meta.get("experiment"),meta.get("kind"),meta.get("method"),
                "R="+str(meta.get("R")),f"{len(items)}/{n}",f"{time.time()-t0:.1f}s")
        self.barrier()
        j=read_json(final)
        self.durations[meta.get("kind","other")]=j.get("elapsed_s",0)
        return j

    def nll(self,ids,spec,R):
        cache=self.cache(spec,R)
        total,cnt,prev=0.0,0,None
        ids=ids.to(self.dev)
        for s in range(0,len(ids),128):
            chunk=ids[s:s+128]
            logits=self.fwd(chunk,cache).float()
            tgt=chunk.to(logits.device)
            if prev is not None:
                total+=float(torch.nn.functional.cross_entropy(prev.unsqueeze(0),tgt[:1]))
                cnt+=1
            if len(chunk)>1:
                total+=float(torch.nn.functional.cross_entropy(logits[:-1],tgt[1:],reduction="sum"))
                cnt+=len(chunk)-1
            prev=logits[-1]
        del cache
        return total/cnt

    def ppl(self,experiment,method,spec,R,domain="wiki",split="test",n=None,
            calibration="wiki",role="KV",extra=None):
        if n is None:
            n=self.a.n_test
        if self.a.smoke:
            n=min(n,2)
        data_key=(domain,split,n)
        if data_key not in self.data:
            self.data[data_key]=self.seqs(domain,split,n)
        seq=self.data[data_key]
        meta=dict(kind="ppl",experiment=experiment,method=method,R=R,
                  calibration=calibration,role=role,eval_domain=domain,split=split,
                  codebooks=spec)
        if extra:
            meta.update(extra)
        # FP16 is independent of R; identical codebooks are evaluated only once.
        signature=None if spec is None else {
            k:None if v is None else dict(levels=v["levels"],thr=v["thr"]) for k,v in spec.items()}
        dedup=keyhash(dict(signature=signature,R=None if spec is None else R,
                           domain=domain,split=split,n=n))
        if dedup in self.ppl_cache:
            j=self.ppl_cache[dedup]
            self.record("alias/"+keyhash(meta),dict(job=j["id"],meta=dict(model=self.model_id,**meta)))
            return j
        j=self.distributed(meta,n,lambda i:dict(nll=self.nll(seq[i],spec,R)))
        if j is not None and j["complete"]:
            self.ppl_cache[dedup]=j
        return j

    def compare_ppl(self,name,entries,refs):
        """entries and refs: label -> job. Differences are method minus reference."""
        if self.rank==0:
            rows=[]
            for label,j in entries.items():
                if not j or not j["complete"]: continue
                for ref,k in refs.items():
                    if not k or not k["complete"] or label==ref: continue
                    a=[j["items"][str(i)]["nll"] for i in range(j["n"])]
                    b=[k["items"][str(i)]["nll"] for i in range(k["n"])]
                    if len(a)!=len(b): continue
                    bs=boot(a,b,200 if self.a.smoke else 10000)
                    rows.append(dict(kind="ppl_comparison",model=self.model_id,experiment=name,
                                     method=label,reference=ref,R=j["meta"]["R"],
                                     delta_nll=bs["diff"],ci_low=bs["ci_low"],ci_high=bs["ci_high"],n=bs["n"]))
            data=dict(rows=rows)
        else:
            data=None
        self.record("summary/"+name,data)

    def chat(self,text,system=None):
        if getattr(self.tok,"chat_template",None):
            msgs=[]
            if system:
                msgs.append(dict(role="system",content=system))
            msgs.append(dict(role="user",content=text))
            s=self.tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
            return self.tok(s,return_tensors="pt",add_special_tokens=False).input_ids[0]
        return self.tok(text,return_tensors="pt").input_ids[0]

    def prefill(self,ids,cache,chunk=1024):
        logits=None
        for s in range(0,len(ids),chunk):
            logits=self.fwd(ids[s:s+chunk],cache,last=True)
        return logits

    def generate(self,ids,spec,R,max_new,ignore_eos=False,chunk=1024):
        cache=self.cache(spec,R)
        logits=self.prefill(ids,cache,chunk)
        gen=[]
        for t in range(max_new):
            nxt=int(logits.argmax())
            if not ignore_eos and nxt in self.eos:
                break
            gen.append(nxt)
            if t+1<max_new:
                logits=self.fwd([nxt],cache,last=True)
        del cache
        return gen

class SmokeTokenizer:
    """Only used by --smoke for a local CPU integration check."""
    chat_template=None
    eos_token_id=2
    def __call__(self,text,return_tensors="pt",**kw):
        ids=[3+(ord(c)%125) for c in text] or [3]
        return types.SimpleNamespace(input_ids=torch.tensor([ids],dtype=torch.long))
    def decode(self,ids,skip_special_tokens=True):
        if torch.is_tensor(ids): ids=ids.tolist()
        return "".join(chr(32+(int(i)%95)) for i in ids)

def restrict(spec,role):
    if role=="KV" or spec is None:
        return spec
    return dict(K=spec["K"] if role=="K" else None,V=spec["V"] if role=="V" else None)

def worker_main(args):
    phase=os.environ["SE_PHASE"]
    if getattr(args,"model",None):
        MODELS[phase]=args.model
    if phase=="benchmark":
        run_benchmark(args)
        return
    rt=Runtime(args,MODELS[phase],phase)
    with torch.inference_mode():
        rt.load()
        run_phase(rt)

def download_model(model):
    from huggingface_hub import snapshot_download
    snapshot_download(model,revision=REVISIONS.get(model),token=False,
                      allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.jinja","tokenizer*"])

def launch_phase(args,phase,world,start):
    out=Path(args.out)
    sync=Path(tempfile.mkdtemp(prefix="se_sync_"))
    procs=[]
    try:
        if phase!="benchmark" and not args.smoke:
            download_model(MODELS[phase])
        for rank in range(world):
            env=os.environ.copy()
            env.update(SE_WORKER="1",SE_RANK=str(rank),SE_WORLD=str(world),
                       SE_PHASE=phase,SE_SYNC=str(sync),SE_START=str(start),
                       TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="2")
            if not args.smoke and phase!="7b":
                visible=os.environ.get("CUDA_VISIBLE_DEVICES")
                ids=visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
                env["CUDA_VISIBLE_DEVICES"]=ids[rank]
            cmd=[sys.executable,str(Path(__file__).resolve())]+list(args.original_argv)
            # Pass the resolved output directory explicitly.
            cmd += ["--out",str(out)]
            procs.append(subprocess.Popen(cmd,env=env))
        failed=False
        while any(p.poll() is None for p in procs):
            if any(p.poll() not in (None,0) for p in procs):
                failed=True
                break
            if time.time()-start > args.budget_min*60+180:
                log("Hard time limit reached; preserving saved results.")
                failed=True
                break
            time.sleep(1)
        if any(p.poll() not in (None,0) for p in procs):
            failed=True
        if failed:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
        for p in procs:
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        return not failed
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        shutil.rmtree(sync,ignore_errors=True)

def main():
    p=argparse.ArgumentParser(description=DESCRIPTION)
    default="/kaggle/working/"+RUN_NAME if os.path.isdir("/kaggle/working") else "./"+RUN_NAME
    p.add_argument("--out",default=default)
    p.add_argument("--budget-min",type=float,default=110)
    p.add_argument("--n-test",type=int,default=32)
    p.add_argument("--smoke",action="store_true",help="Tiny CPU integration test; not a research run")
    add_args(p)
    argv=sys.argv[1:]
    args,_=p.parse_known_args(argv)
    args.original_argv=argv
    if os.environ.get("SE_WORKER"):
        worker_main(args)
        return
    if not args.smoke:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required. Select Kaggle GPU T4 x2.")
        ngpu=torch.cuda.device_count()
    else:
        ngpu=2
    out=Path(args.out).resolve()
    config={k:v for k,v in vars(args).items() if k not in ("out","original_argv","budget_min")}
    config.update(source_commit=SOURCE_COMMIT,run=RUN_NAME)
    if (out/"config.json").exists() and read_json(out/"config.json")!=config:
        out=out.with_name(out.name+"_"+time.strftime("%Y%m%d_%H%M%S"))
        log("Different configuration found; writing to",out)
    out.mkdir(parents=True,exist_ok=True)
    args.out=str(out)
    save_json(out/"config.json",config)
    start=time.time()
    world=min(2,ngpu)
    ok=True
    finalize(out,"running")
    try:
        for phase in phases(args):
            remaining=args.budget_min*60-(time.time()-start)
            if phase=="7b" and (ngpu<2 or (remaining<args.seven_b_min*60 and not args.force_7b)):
                log(f"Skipping optional 7B: GPUs={ngpu}, remaining={remaining/60:.1f} min")
                save_json(out/"records"/"skip_7b.json",dict(name="skip_7b",
                          data=dict(reason="requires two GPUs and sufficient remaining time",
                                    remaining_min=remaining/60)))
                continue
            w=1 if phase in ("7b","benchmark") else world
            success=launch_phase(args,phase,w,start)
            ok=ok and success
            finalize(out,"running")
            if not success:
                log("Phase failed; saved results remain available:",phase)
                if time.time()-start>args.budget_min*60:
                    break
    finally:
        result=finalize(out)
        skipped=any("/skipped/" in k for k in result["records"])
        incomplete=any(not j["complete"] for j in result["jobs"].values())
        status="complete" if ok and not skipped and not incomplete else "partial"
        finalize(out,status)
        log("Finished:",status,"results:",out)
        if not ok:
            raise SystemExit(1)


DESCRIPTION="Experiments 1, 2 and 4: recalibration, orthogonal ablation, packed KV benchmark."
RUN_NAME="exp1_ablation_recal_bench"
MODELS={"3b":"Qwen/Qwen2.5-3B-Instruct","7b":"Qwen/Qwen2.5-7B-Instruct"}

PAIRS={
 "hard":(1.0,1.0),
 "Soft88":(.88,.88),
 "Soft82":(.82,.82),
 "K76V92":(.76,.92),
 "K76V88":(.76,.88),
 "K72V82":(.72,.82),
}

def add_args(p):
    p.add_argument("--n-val",type=int,default=8)
    p.add_argument("--skip-7b",action="store_true")
    p.add_argument("--force-7b",action="store_true",help="Attempt 7B whenever any time remains")
    p.add_argument("--seven-b-min",type=float,default=25)

def phases(args):
    return ["benchmark","3b"]+([] if args.skip_7b else ["7b"])

def job_nll(j):
    return mean([j["items"][str(i)]["nll"] for i in range(j["n"])])

def recalibration(rt):
    domains=("wiki","c4")
    nv=min(rt.a.n_val,4) if rt.phase=="7b" else rt.a.n_val
    selected={}
    # Freeze every selection before evaluating any test sequence.
    for domain in domains:
        for R in (0,128):
            candidates={}
            scores={}
            for label,(ek,ev) in PAIRS.items():
                spec=rt.fit(domain,R,("soft",ek,ev,3.0))
                candidates[label]=spec
                j=rt.ppl("exp1_validation",label,spec,R,domain=domain,split="validation",
                         n=nv,calibration=domain,extra=dict(e_K=ek,e_V=ev,alpha=3.0))
                if j and j["complete"]:
                    scores[label]=job_nll(j)
            if len(scores)!=len(PAIRS):
                raise RuntimeError("Validation selection incomplete; no test-based fallback is used.")
            best=min(scores,key=scores.get)
            selected[(domain,R)]=candidates[best]
            rt.record(f"selection/{domain}/R{R}",dict(
                domain=domain,R=R,selected=best,e_K=PAIRS[best][0],e_V=PAIRS[best][1],
                alpha=3.0,validation_nll=scores,codebooks=candidates[best],
                validation_split=f"{domain}/validation",
                note="Inner levels fitted on training data; outer levels selected on validation data only."))

    nt=rt.a.n_test
    if rt.phase=="7b":
        # Use the measured 7B validation speed to choose a feasible test size.
        # All 7B methods use the same test subset.
        times=[j.get("elapsed_s",0)/max(1,j["n"]) for j in read_jobs(rt.out).values()
               if j["meta"].get("model")==rt.model_id and j["meta"].get("kind")=="ppl"]
        per=mean(times) or 2.0
        estimated=per*nt*17
        if estimated>rt.remaining():
            nt=min(nt,16)
        rt.record("7b_test_size",dict(n_test=nt,estimated_seconds_per_sequence=per))

    fp=rt.ppl("exp1","FP16",None,128,n=nt,calibration="none")
    for R in (0,128):
        entries={}
        kivi=rt.fit("wiki",128,("kivi",))
        entries["KIVI-INT2"]=rt.ppl("exp1","KIVI-INT2",kivi,R,n=nt,calibration="none")
        for domain in domains:
            label=f"{domain}:selected"
            entries[label]=rt.ppl("exp1","selected",selected[(domain,R)],R,n=nt,calibration=domain)
        for domain in domains:
            for label,method in [
                ("EP2-MSE",("ep2",)),
                ("Soft82",("soft",.82,.82,3.)),
                ("K76V92",("soft",.76,.92,3.))]:
                if rt.phase=="7b" and label=="K76V92":
                    continue
                spec=rt.fit(domain,R,method)
                entries[f"{domain}:{label}"]=rt.ppl("exp1",label,spec,R,n=nt,calibration=domain)
        rt.compare_ppl(f"exp1_R{R}",entries,
                       {k:v for k,v in {"FP16":fp,"KIVI-INT2":entries["KIVI-INT2"],
                                        "wiki:selected":entries["wiki:selected"],
                                        "wiki:EP2-MSE":entries.get("wiki:EP2-MSE")}.items()})

def ablation(rt):
    # Original paper calibration: WikiText-2 train, R=128 collection.
    methods={"KIVI-INT2":rt.fit("wiki",128,("kivi",))}
    factors={"KIVI-INT2":dict(e_K=1.,e_V=1.,alpha=None)}
    for e in (1.0,.82):
        for alpha in (0.,1.,3.,5.,8.):
            if e==1.0 and alpha==0:
                label="EP2-MSE"
                method=("ep2",)
            else:
                label=f"Soft_e{e:g}_a{alpha:g}"
                method=("soft",e,e,alpha)
            methods[label]=rt.fit("wiki",128,method)
            factors[label]=dict(e_K=e,e_V=e,alpha=alpha)

    fp=rt.ppl("exp2","FP16",None,128,calibration="none")
    alljobs={}
    # Complete the main KV grid first, then run role-specific breakdowns.
    for role in ("KV","K","V"):
        for R in (0,128):
            entries={}
            for label,spec in methods.items():
                f=factors[label]
                # Full factorial grid for KV. For K/V-only, evaluate every requested
                # condition; additional hard-endpoint alpha values remain in the KV grid.
                if role!="KV" and f["e_K"]==1.0 and f["alpha"] in (1.,5.,8.):
                    continue
                entries[label]=rt.ppl("exp2",label,restrict(spec,role),R,role=role,
                                      calibration="none" if label=="KIVI-INT2" else "wiki",
                                      extra=f)
                alljobs[(role,R,label)]=entries[label]
            rt.compare_ppl(f"exp2_{role}_R{R}",entries,
                           {"FP16":fp,"KIVI-INT2":entries.get("KIVI-INT2"),
                            "EP2-MSE":entries.get("EP2-MSE")})
            rows=[]
            if rt.rank==0:
                base=entries.get("EP2-MSE")
                shrink=entries.get("Soft_e0.82_a0")
                for alpha in (1.,3.,5.,8.):
                    tail=entries.get(f"Soft_e1_a{alpha:g}")
                    both=entries.get(f"Soft_e0.82_a{alpha:g}")
                    js=[base,shrink,tail,both]
                    if all(j and j["complete"] for j in js):
                        arr=[np.array([j["items"][str(i)]["nll"] for i in range(j["n"])]) for j in js]
                        interaction=arr[3]-arr[2]-arr[1]+arr[0]
                        b=boot(interaction,np.zeros_like(interaction),200 if rt.a.smoke else 10000)
                        rows.append(dict(kind="interaction",model=rt.model_id,experiment="exp2",
                                         role=role,R=R,alpha=alpha,e=.82,
                                         shrinkage_effect=float(np.mean(arr[1]-arr[0])),
                                         tail_effect=float(np.mean(arr[2]-arr[0])),
                                         combined_effect=float(np.mean(arr[3]-arr[0])),
                                         interaction=b["diff"],ci_low=b["ci_low"],ci_high=b["ci_high"]))
            rt.record(f"summary/interaction_{role}_R{R}",dict(rows=rows))

def run_phase(rt):
    recalibration(rt)
    if rt.phase=="3b":
        ablation(rt)

# ---------------- Real packed uint8 storage benchmark ----------------

def _groups(x,kind):
    B,H,T,D=x.shape
    if kind=="K":
        assert T%G==0
        return x.float().reshape(B,H,T//G,G,D).permute(0,1,2,4,3).reshape(-1,G)
    return x.float().reshape(-1,KV.value_group_size(D,G))

def pack_tensor(x,kind,cb):
    g=_groups(x,kind)
    mn=g.amin(1,keepdim=True)
    mx=g.amax(1,keepdim=True)
    c=(mx+mn)*.5
    r=(mx-mn)*.5+KV.EPS
    z=((g-c)/r).clamp(-1.,1.)
    codes=torch.bucketize(z.contiguous(),cb["thr"]).to(torch.uint8)
    q=codes.reshape(-1,4)
    packed=(q[:,0] | (q[:,1]<<2) | (q[:,2]<<4) | (q[:,3]<<6)).contiguous()
    return dict(packed=packed,min=mn.to(torch.float16),max=mx.to(torch.float16),
                shape=tuple(x.shape),kind=kind)

def unpack_tensor(p,cb,uniform=False):
    packed=p["packed"]
    codes=torch.stack((packed&3,(packed>>2)&3,(packed>>4)&3,(packed>>6)&3),dim=1).reshape(-1)
    if uniform:
        z=codes.float()*(2./3.)-1.
    else:
        z=cb["levels"][codes.long()]
    mn=p["min"].float()
    mx=p["max"].float()
    c=(mx+mn)*.5
    r=(mx-mn)*.5+KV.EPS
    z=z.reshape(-1,KV.value_group_size(p["shape"][-1],G) if p["kind"]=="V" else G)
    y=(c+r*z).to(torch.float16)
    B,H,T,D=p["shape"]
    if p["kind"]=="K":
        return y.reshape(B,H,T//G,D,G).permute(0,1,2,4,3).reshape(B,H,T,D)
    return y.reshape(B,H,T,D)

def tensor_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel()*obj.element_size()
    if isinstance(obj,dict):
        return sum(tensor_bytes(v) for v in obj.values())
    if isinstance(obj,(list,tuple)):
        return sum(tensor_bytes(v) for v in obj)
    return 0

def read_layer(layer,books,method):
    if method=="FP16":
        return layer["K"],layer["V"]
    out=[]
    for kind in ("K","V"):
        p=layer[kind]
        tail=layer[kind+"_tail"]
        if p is None:
            out.append(tail)
        else:
            x=unpack_tensor(p,books[kind],uniform=method=="KIVI-INT2")
            out.append(torch.cat((x,tail),dim=2) if tail.shape[2] else x)
    return out[0],out[1]

def make_books(method,device):
    if method=="FP16":
        return None
    src=BENCH_BOOKS["KIVI" if method=="KIVI-INT2" else "Soft82"]
    result={}
    for kind in ("K","V"):
        levels=np.asarray(src[kind],dtype=np.float64)
        if method=="KIVI-INT2":
            levels=np.asarray(CBM.kivi_int().levels)
        result[kind]=dict(levels=torch.tensor(levels,dtype=torch.float32,device=device),
                          thr=torch.tensor(CBM.nn_thresholds(levels),dtype=torch.float32,device=device))
    return result

def encode_layer(k,v,books,R):
    T=k.shape[2]
    nq=KV.quantized_token_count(T,R,G)
    layer={}
    for kind,x in (("K",k),("V",v)):
        layer[kind]=pack_tensor(x[:,:,:nq,:],kind,books[kind]) if nq else None
        layer[kind+"_tail"]=x[:,:,nq:,:].clone().contiguous()
    return layer

def append_layer(layer,k,v,books,R,method):
    """Append tokens while retaining only packed prefix and FP16 residual."""
    if method=="FP16":
        return dict(K=torch.cat((layer["K"],k),2),V=torch.cat((layer["V"],v),2))
    tails={kind:torch.cat((layer[kind+"_tail"],x),2) for kind,x in (("K",k),("V",v))}
    T=tails["K"].shape[2]
    nq=KV.quantized_token_count(T,R,G)
    result={}
    for kind in ("K","V"):
        old=layer[kind]
        tail=tails[kind]
        if nq:
            new=pack_tensor(tail[:,:,:nq,:],kind,books[kind])
            if old is None:
                result[kind]=new
            else:
                shape=list(old["shape"])
                shape[2]+=nq
                B,H,oldT,D=old["shape"]
                def merge(a,b):
                    # Both K and V layouts are ordered batch, head, then time.
                    merged=torch.cat((a.reshape(B*H,-1),b.reshape(B*H,-1)),dim=1)
                    return merged.reshape((-1,) if a.ndim==1 else (-1,a.shape[1]))
                result[kind]=dict(packed=merge(old["packed"],new["packed"]),
                                  min=merge(old["min"],new["min"]),
                                  max=merge(old["max"],new["max"]),
                                  shape=tuple(shape),kind=kind)
        else:
            result[kind]=old
        result[kind+"_tail"]=tail[:,:,nq:,:].contiguous()
    return result

def cuda_time(fn,device,repeats=10,warmup=3):
    for _ in range(warmup):
        y=fn()
        del y
    times=[]
    if device.type=="cuda":
        torch.cuda.synchronize(device)
        for _ in range(repeats):
            a=torch.cuda.Event(enable_timing=True)
            b=torch.cuda.Event(enable_timing=True)
            a.record()
            y=fn()
            b.record()
            b.synchronize()
            times.append(float(a.elapsed_time(b)))
            del y
    else:
        for _ in range(repeats):
            t=time.perf_counter()
            y=fn()
            times.append((time.perf_counter()-t)*1000)
            del y
    return dict(median=float(np.median(times)),mean=float(np.mean(times)),
                std=float(np.std(times,ddof=1)) if len(times)>1 else 0.)

@torch.inference_mode()
def run_benchmark(args):
    device=torch.device("cpu" if args.smoke else "cuda:0")
    out=Path(args.out)
    # Qwen2.5-3B-Instruct KV geometry, batch 1, all 36 layers.
    L,H,D=(2,1,32) if args.smoke else (36,2,128)
    lengths=(256,512) if args.smoke else (2048,4096,8192,16384)
    repeats=1 if args.smoke else 10
    warm=1 if args.smoke else 3
    torch.manual_seed(SEED)

    def sync():
        if device.type=="cuda": torch.cuda.synchronize(device)
    def allocated():
        return torch.cuda.memory_allocated(device) if device.type=="cuda" else 0

    for T in lengths:
      for R in (0,128):
        fp_attn=None
        fp_bytes=None
        for method in ("FP16","KIVI-INT2","Soft-Endpoint"):
            name=f"bench/T{T}/R{R}/{method}"
            dest=out/"records"/(keyhash(name)+".json")
            if dest.exists():
                old=read_json(dest)["data"]
                if method=="FP16":
                    fp_attn=old["attention_step_ms"]
                    fp_bytes=old["storage_bytes"]
                continue
            free()
            books=make_books(method,device)
            sync()
            baseline=allocated()
            cache=[]
            max_error=0.
            # Generate one layer at a time to avoid retaining a second full FP16 cache.
            for li in range(L):
                gen=torch.Generator(device=device).manual_seed(SEED+li)
                k=torch.randn((1,H,T,D),generator=gen,device=device,dtype=torch.float16)
                v=torch.randn((1,H,T,D),generator=gen,device=device,dtype=torch.float16)
                if method=="FP16":
                    layer=dict(K=k.clone(),V=v.clone())
                else:
                    layer=encode_layer(k,v,books,R)
                    if li==0:
                        specs={}
                        for kind in ("K","V"):
                            if method=="KIVI-INT2":
                                specs[kind]=CBM.kivi_int()
                            else:
                                specs[kind]=CBM.Codebook(kind,BENCH_BOOKS["Soft82"][kind])
                        ref=KV.make_streaming_cache(specs["K"],specs["V"],R=R,G=G)
                        for s in range(0,T,128):
                            rk,rv=ref.update(k[:,:,s:s+128,:],v[:,:,s:s+128,:],0)
                        ak,av=read_layer(layer,books,method)
                        max_error=max(float((ak-rk).abs().max()),float((av-rv).abs().max()))
                        if max_error>0.002:
                            raise AssertionError(f"Packed cache differs from original: {max_error}")
                        del ref,rk,rv,ak,av
                cache.append(layer)
                del k,v,layer
            free()
            sync()
            persistent=allocated()-baseline
            storage=tensor_bytes(cache)+tensor_bytes(books)
            nq=0 if method=="FP16" else KV.quantized_token_count(T,R,G)
            payload=0 if method=="FP16" else sum(layer[k]["packed"].numel() for layer in cache for k in ("K","V"))
            metadata=0 if method=="FP16" else sum(
                tensor_bytes(layer[k]["min"])+tensor_bytes(layer[k]["max"])
                for layer in cache for k in ("K","V") if layer[k] is not None)
            residual=storage if method=="FP16" else sum(
                tensor_bytes(layer[k+"_tail"]) for layer in cache for k in ("K","V"))
            codebook_bytes=tensor_bytes(books) if books else 0

            def unpack_all():
                return [read_layer(layer,books,method) for layer in cache]

            q=torch.randn((1,H,1,D),device=device,dtype=torch.float16)
            def attention_step():
                result=None
                for layer in cache:
                    k,v=read_layer(layer,books,method)
                    result=torch.nn.functional.scaled_dot_product_attention(q,k,v)
                return result

            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
            unpack=cuda_time(unpack_all,device,repeats,warm) if method!="FP16" else dict(median=0.,mean=0.,std=0.)
            sync()
            peak_unpack=torch.cuda.max_memory_allocated(device)-baseline if device.type=="cuda" else 0
            if device.type=="cuda":
                torch.cuda.reset_peak_memory_stats(device)
            attn=cuda_time(attention_step,device,repeats,warm)
            peak_attn=torch.cuda.max_memory_allocated(device)-baseline if device.type=="cuda" else 0

            # Time initial encoding of a single layer, then scale to all layers.
            gen=torch.Generator(device=device).manual_seed(SEED)
            k=torch.randn((1,H,T,D),generator=gen,device=device,dtype=torch.float16)
            v=torch.randn((1,H,T,D),generator=gen,device=device,dtype=torch.float16)
            if method=="FP16":
                enc=dict(median=0.,mean=0.,std=0.)
            else:
                enc=cuda_time(lambda:encode_layer(k,v,books,R),device,repeats=3 if not args.smoke else 1,warmup=1)
            del k,v

            nk=torch.randn((1,H,1,D),device=device,dtype=torch.float16)
            nv=torch.randn((1,H,1,D),device=device,dtype=torch.float16)
            # Append to every layer, restoring the original cache outside each timing.
            def append_all():
                return [append_layer(layer,nk,nv,books,R,method) for layer in cache]
            app=cuda_time(append_all,device,repeats=3 if not args.smoke else 1,warmup=1)

            flush_ms=None
            if method!="FP16":
                # Advance one layer to the state immediately before the next flush.
                probe=cache[0]
                for _ in range(2*G+R+1):
                    tail_len=probe["K_tail"].shape[2]
                    if (tail_len+1)-R>=G:
                        break
                    probe=append_layer(probe,nk,nv,books,R,method)
                flush=cuda_time(lambda:append_layer(probe,nk,nv,books,R,method),
                                device,repeats=3 if not args.smoke else 1,warmup=1)
                flushed=append_layer(probe,nk,nv,books,R,method)
                assert flushed["K_tail"].shape[2] < probe["K_tail"].shape[2]+1
                flush_ms=flush["median"]*L
                del probe,flushed

            if method=="FP16":
                fp_attn=attn["median"]
                fp_bytes=storage
            elems=2*L*H*T*D
            row=dict(experiment="exp4",method=method,R=R,context=T,layers=L,kv_heads=H,head_dim=D,
                     batch=1,quantized_tokens=nq,storage_bytes=storage,storage_mib=storage/MIB,
                     payload_mib=payload/MIB,minmax_metadata_mib=metadata/MIB,
                     residual_or_fp16_mib=residual/MIB,codebook_bytes=codebook_bytes,
                     effective_bits=8*storage/elems,
                     compression_vs_fp16=fp_bytes/storage if fp_bytes else None,
                     persistent_allocated_mib=persistent/MIB if device.type=="cuda" else None,
                     peak_unpack_allocated_mib=peak_unpack/MIB if device.type=="cuda" else None,
                     peak_attention_allocated_mib=peak_attn/MIB if device.type=="cuda" else None,
                     unpack_ms=unpack["median"],unpack_ms_std=unpack["std"],
                     attention_step_ms=attn["median"],
                     attention_overhead_vs_fp16_ms=attn["median"]-fp_attn if fp_attn is not None else None,
                     initial_pack_all_layers_ms_estimate=enc["median"]*L,
                     append_one_token_ms=app["median"],flush_all_layers_ms_estimate=flush_ms,
                     max_abs_error_vs_original=max_error,
                     note="Synthetic cache microbenchmark; eager PyTorch, not a fused kernel.")
            save_json(dest,dict(name=name,data=row))
            finalize(out)
            log("benchmark",T,R,method,f"{storage/MIB:.3f} MiB",f"unpack {unpack['median']:.3f} ms")
            del cache,books,q,nk,nv
            free()

if __name__ == "__main__":
    main()
