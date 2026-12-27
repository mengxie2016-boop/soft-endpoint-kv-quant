#!/usr/bin/env python3
"""Standalone Kaggle T4 x2 experiment. Enable Internet and select GPU T4 x2.
Run: python exp2_cross_family_gen.py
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


DESCRIPTION="Experiment 3: cross-family perplexity, LongBench, and autoregressive generation."
RUN_NAME="exp2_cross_family_gen"
MODELS={"llama3b":"unsloth/Llama-3.2-3B-Instruct"}

def add_args(p):
    p.add_argument("--model",default=None,help="Optional alternative ungated model")
    p.add_argument("--lb-n",type=int,default=20,help="LongBench examples per task at R=128")
    p.add_argument("--lb-n-r0",type=int,default=8,help="LongBench examples per task at R=0")
    p.add_argument("--gsm-n",type=int,default=16)
    p.add_argument("--drift-n",type=int,default=8)
    p.add_argument("--drift-tokens",type=int,default=128)

def phases(args):
    if args.model:
        MODELS["llama3b"]=args.model
    return ["llama3b"]

def numeric_answer(text):
    if "####" in text:
        text=text.rsplit("####",1)[1]
        matches=re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?",text)
        if matches:
            return normalize_number(matches[0])
    matches=re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?",text)
    return normalize_number(matches[-1]) if matches else None

def normalize_number(s):
    try:
        from decimal import Decimal
        return str(Decimal(s.replace(",","")).normalize())
    except Exception:
        return None

def repetition(ids):
    if len(ids)<3:
        return 0.
    tri=list(zip(ids,ids[1:],ids[2:]))
    return 1.-len(set(tri))/len(tri)

def kl_top(a,b):
    la=torch.log_softmax(a.float(),dim=-1)
    lb=torch.log_softmax(b.to(la.device).float(),dim=-1)
    kl=float((la.exp()*(la-lb)).sum())
    return max(0.,kl),int(int(la.argmax())==int(lb.argmax()))

def fp_rollout(rt,ids,n):
    cache=rt.cache(None,128)
    logits=rt.prefill(ids,cache)
    tokens,saved=[],[]
    for t in range(n):
        saved.append(logits.detach().float().cpu())
        nxt=int(logits.argmax())
        tokens.append(nxt)
        if t+1<n:
            logits=rt.fwd([nxt],cache,last=True)
    del cache
    return tokens,torch.stack(saved)

def drift_eval(rt,ids,spec,R,reference,ref_logits):
    n=len(reference)
    # Teacher forcing on the same FP16-generated trajectory.
    cache=rt.cache(spec,R)
    logits=rt.prefill(ids,cache)
    forced_kl,forced_agree=[],[]
    for t in range(n):
        k,a=kl_top(ref_logits[t].to(logits.device),logits)
        forced_kl.append(k)
        forced_agree.append(a)
        if t+1<n:
            logits=rt.fwd([reference[t]],cache,last=True)
    del cache

    # Free generation: both distributions are evaluated on the quantized model's
    # own trajectory, exposing errors that accumulate after divergence.
    qc=rt.cache(spec,R)
    fc=rt.cache(None,128)
    ql=rt.prefill(ids,qc)
    fl=rt.prefill(ids,fc)
    tokens,free_kl,free_agree=[],[],[]
    for t in range(n):
        k,a=kl_top(fl,ql)
        free_kl.append(k)
        free_agree.append(a)
        nxt=int(ql.argmax())
        tokens.append(nxt)
        if t+1<n:
            ql=rt.fwd([nxt],qc,last=True)
            fl=rt.fwd([nxt],fc,last=True)
    del qc,fc
    prefix=0
    for a,b in zip(tokens,reference):
        if a!=b: break
        prefix+=1
    bins=[]
    width=max(1,n//4)
    for s in range(0,n,width):
        e=min(n,s+width)
        bins.append(dict(start=s+1,end=e,
                         reference_kl=mean(forced_kl[s:e]),
                         free_kl=mean(free_kl[s:e]),
                         reference_top1=mean(forced_agree[s:e]),
                         free_top1=mean(free_agree[s:e])))
    return dict(score=float(np.mean(free_kl)),tokens=tokens,
                text=rt.tok.decode(tokens,skip_special_tokens=True),
                reference_kl=mean(forced_kl),free_kl=mean(free_kl),
                reference_top1=mean(forced_agree),free_top1=mean(free_agree),
                common_prefix=prefix,first_divergence=prefix+1 if prefix<n else None,
                position_agreement=mean([int(a==b) for a,b in zip(tokens,reference)]),
                repeated_trigrams=repetition(tokens),
                reference_repeated_trigrams=repetition(reference),
                bins=bins,free_kl_per_token=free_kl,reference_kl_per_token=forced_kl)

def summarize_generation(rt,name,jobs,metric_note=""):
    rows=[]
    if rt.rank==0:
        nb=200 if rt.a.smoke else 10000
        for R in (0,128):
            group={label:j for (label,r),j in jobs.items() if r==R and j is not None}
            fp=jobs.get(("FP16",None))
            if fp is not None:
                group={"FP16":fp,**group}
            for label,j in group.items():
                items=j["items"]
                if not items: continue
                vals=list(items.values())
                tasks=sorted(set(v.get("task","all") for v in vals))
                bytask={t:[v["score"] for v in vals if v.get("task","all")==t] for t in tasks}
                row=dict(kind="generation_summary",model=rt.model_id,experiment=name,
                         method=label,R=R,n=len(vals),expected=j["n"],complete=j["complete"],
                         score=mean([mean(v) for v in bytask.values()]),metric=metric_note)
                for t in tasks:
                    row["task_"+t]=mean(bytask[t])
                if name=="drift":
                    for k in ("reference_kl","free_kl","reference_top1","free_top1",
                              "common_prefix","position_agreement","repeated_trigrams"):
                        row[k]=mean([v[k] for v in vals])
                    for b in range(len(vals[0]["bins"])):
                        row[f"free_kl_bin{b+1}"]=mean([v["bins"][b]["free_kl"] for v in vals])
                        row[f"reference_kl_bin{b+1}"]=mean([v["bins"][b]["reference_kl"] for v in vals])
                rows.append(row)

            # Compare every method with FP16, KIVI and EP2 on common completed items.
            for label,j in group.items():
                for ref in ("FP16","KIVI-INT2","EP2-MSE"):
                    if label==ref or ref not in group: continue
                    k=group[ref]
                    common=sorted(set(j["items"]) & set(k["items"]),key=int)
                    if not common: continue
                    strata={}
                    for i in common:
                        a,b=j["items"][i],k["items"][i]
                        strata.setdefault(a.get("task","all"),[]).append(a["score"]-b["score"])
                    bs=stratified_boot(strata,nb)
                    rows.append(dict(kind="generation_comparison",model=rt.model_id,experiment=name,
                                     method=label,reference=ref,R=R,delta=bs["diff"],
                                     ci_low=bs["ci_low"],ci_high=bs["ci_high"],n=bs["n"],
                                     metric=metric_note))
                    if len(strata)>1:
                        for t,d in strata.items():
                            bt=stratified_boot({t:d},nb)
                            rows.append(dict(kind="generation_comparison",model=rt.model_id,
                                             experiment=name,task=t,method=label,reference=ref,R=R,
                                             delta=bt["diff"],ci_low=bt["ci_low"],ci_high=bt["ci_high"],
                                             n=bt["n"],metric=metric_note))
    rt.record("summary/"+name,dict(rows=rows))

def run_phase(rt):
    a=rt.a
    methods={
        "KIVI-INT2":rt.fit("wiki",128,("kivi",)),
        "EP2-MSE":rt.fit("wiki",128,("ep2",)),
        "Soft82":rt.fit("wiki",128,("soft",.82,.82,3.)),
        "K76V92":rt.fit("wiki",128,("soft",.76,.92,3.)),
    }
    fp=rt.ppl("exp3","FP16",None,128,calibration="none")
    for R in (0,128):
        entries={}
        for label,spec in methods.items():
            entries[label]=rt.ppl("exp3",label,spec,R,calibration="none" if label=="KIVI-INT2" else "wiki")
        rt.compare_ppl(f"exp3_ppl_R{R}",entries,
                       {"FP16":fp,"KIVI-INT2":entries["KIVI-INT2"],"EP2-MSE":entries["EP2-MSE"]})

    # Cross-domain calibration transfer on the same non-Qwen model.
    for R in (0,128):
        spec=rt.fit("c4",128,("soft",.82,.82,3.))
        j=rt.ppl("exp3_c4","Soft82",spec,R,calibration="c4")
        rt.compare_ppl(f"exp3_c4_R{R}",{"c4:Soft82":j},{"FP16":fp})

    # ---------- LongBench ----------
    tasks=("lcc","triviaqa","hotpotqa")
    if a.smoke:
        lb_data={t:[dict(ids=torch.arange(3,3+300)%120+3,answers=["abc"]) for _ in range(2)] for t in tasks}
    else:
        # Rank 0 downloads once; other workers reuse the extracted files.
        root="/tmp/se_longbench"
        if rt.rank==0:
            LB.ensure_longbench(root)
        rt.barrier()
        lb_data={}
        for t in tasks:
            sel=[]
            for idx,ex in enumerate(LB.load_task(os.path.join(root,"data"),t)):
                ids,raw_len,trunc=LB.build_prompt_ids_chat(rt.tok,t,ex,4096)
                if len(ids)<1024: continue
                sel.append(dict(ids=ids,answers=ex["answers"],file_idx=idx,truncated=trunc))
                if len(sel)>=max(a.lb_n,a.lb_n_r0): break
            if not sel:
                raise RuntimeError("No LongBench examples for "+t)
            lb_data[t]=sel

    lbjobs={}
    for R,count in ((128,a.lb_n),(0,a.lb_n_r0)):
        if a.smoke: count=min(count,1)
        examples=[(t,ex) for t in tasks for ex in lb_data[t][:count]]
        if not examples: continue
        def lb_fn(i,spec,R):
            t,ex=examples[i]
            gen=rt.generate(ex["ids"],spec,R,4 if a.smoke else LB.DATASET2MAXGEN[t])
            pred=rt.tok.decode(gen,skip_special_tokens=True)
            return dict(task=t,score=100.*LB.score_example(t,pred,ex["answers"]),
                        prediction=pred,file_idx=ex.get("file_idx",i),
                        input_tokens=len(ex["ids"]),generated_tokens=len(gen))
        if R==128:
            lbjobs[("FP16",None)]=rt.distributed(
                dict(kind="longbench",experiment="exp3",method="FP16",R=None),
                len(examples),lambda i:lb_fn(i,None,128))
        for label,spec in methods.items():
            lbjobs[(label,R)]=rt.distributed(
                dict(kind="longbench",experiment="exp3",method=label,R=R),
                len(examples),lambda i,spec=spec,R=R:lb_fn(i,spec,R))
        summarize_generation(rt,"longbench",lbjobs,"LongBench score (0-100), task macro average")

    # ---------- Multi-token autoregressive drift ----------
    nd=1 if a.smoke else a.drift_n
    nt=8 if a.smoke else a.drift_tokens
    plen=256 if a.smoke else 1024
    test=rt.wiki("test")
    # Use later test text, disjoint from the first 32 perplexity sequences when possible.
    offset=32*SEQ
    if len(test)<offset+nd*(plen+nt):
        offset=0
    prompts=[test[offset+i*(plen+nt):offset+i*(plen+nt)+plen].clone() for i in range(nd)]

    # Store reference trajectories once. Logits are recomputed per worker as needed,
    # with a one-item cache to limit memory.
    driftjobs={}
    cached={}
    reference_files={}
    def reference(i):
        if i not in cached:
            cached.clear()
            path=reference_files.get(i)
            if path is not None and path.exists():
                cached[i]=torch.load(path,map_location="cpu",weights_only=True)
            else:
                cached[i]=fp_rollout(rt,prompts[i],nt)
                path=Path(tempfile.gettempdir())/f"se_ref_{os.getpid()}_{i}.pt"
                torch.save(cached[i],path)
                reference_files[i]=path
        return cached[i]

    def fp_drift(i):
        ref,lg=reference(i)
        width=max(1,nt//4)
        bins=[dict(start=s+1,end=min(nt,s+width),reference_kl=0.,free_kl=0.,
                   reference_top1=1.,free_top1=1.) for s in range(0,nt,width)]
        return dict(task="drift",score=0.,tokens=ref,
                    text=rt.tok.decode(ref,skip_special_tokens=True),
                    reference_kl=0.,free_kl=0.,reference_top1=1.,free_top1=1.,
                    common_prefix=nt,first_divergence=None,position_agreement=1.,
                    repeated_trigrams=repetition(ref),reference_repeated_trigrams=repetition(ref),
                    bins=bins)

    driftjobs[("FP16",None)]=rt.distributed(
        dict(kind="drift",experiment="exp3",method="FP16",R=None,prompt_tokens=plen,new_tokens=nt),
        nd,fp_drift)
    for R in (0,128):
        for label,spec in methods.items():
            def fn(i,spec=spec,R=R):
                ref,lg=reference(i)
                return dict(task="drift",**drift_eval(rt,prompts[i],spec,R,ref,lg))
            driftjobs[(label,R)]=rt.distributed(
                dict(kind="drift",experiment="exp3",method=label,R=R,prompt_tokens=plen,new_tokens=nt),
                nd,fn)
        summarize_generation(rt,"drift",driftjobs,"KL(FP16 || quantized), free-running trajectory; lower is better")
    cached.clear()
    for path in reference_files.values():
        path.unlink(missing_ok=True)
    free()

    # ---------- Needle in a haystack ----------
    lengths=(256,) if a.smoke else (1024,2048,4096)
    depths=(.1,.5,.9)
    needles=[]
    hay=rt.wiki("validation")
    for li,length in enumerate(lengths):
        for di,depth in enumerate(depths):
            code=str(13579+7919*(li*3+di)) 
            code=code[-5:]
            # Decode a sufficiently long text span and retain the requested token count.
            raw=hay[:min(len(hay),length)].tolist()
            text=rt.tok.decode(raw,skip_special_tokens=True)
            cut=int(len(text)*depth)
            needle=f"\nThe secret access code for the blue cabinet is {code}.\n"
            context=text[:cut]+needle+text[cut:]
            prompt=("Read the following text and answer the question at the end.\n\n"+context+
                    "\n\nQuestion: What is the secret access code for the blue cabinet? "
                    "Reply with only the five-digit code.")
            ids=rt.chat(prompt)
            needles.append(dict(ids=ids,code=code,task=f"length_{length}",depth=depth))
    needlejobs={}
    def needle_fn(i,spec,R):
        ex=needles[i]
        gen=rt.generate(ex["ids"],spec,R,4 if a.smoke else 12)
        pred=rt.tok.decode(gen,skip_special_tokens=True)
        return dict(task=ex["task"],depth=ex["depth"],score=float(ex["code"] in pred),
                    prediction=pred,answer=ex["code"],input_tokens=len(ex["ids"]))
    needlejobs[("FP16",None)]=rt.distributed(
        dict(kind="needle",experiment="exp3",method="FP16",R=None),
        len(needles),lambda i:needle_fn(i,None,128))
    for R in (0,128):
        for label,spec in methods.items():
            needlejobs[(label,R)]=rt.distributed(
                dict(kind="needle",experiment="exp3",method=label,R=R),
                len(needles),lambda i,spec=spec,R=R:needle_fn(i,spec,R))
        summarize_generation(rt,"needle",needlejobs,"Needle exact retrieval accuracy; higher is better")

    # ---------- GSM8K ----------
    ng=1 if a.smoke else a.gsm_n
    if a.smoke:
        gsm=[dict(ids=prompts[0],answer="4")]
    else:
        import pandas as pd
        base="https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/"
        train=pd.read_parquet(base+"train-00000-of-00001.parquet")
        ds=pd.read_parquet(base+"test-00000-of-00001.parquet")
        shots=[]
        for i in range(4):
            ex=train.iloc[i]
            ans=re.sub(r"<<.*?>>","",str(ex["answer"]))
            shots.append(f"Question: {ex['question']}\nAnswer: {ans}")
        gsm=[]
        for i in range(ng):
            ex=ds.iloc[i]
            # Few-shot context ensures that a substantial prefix is quantized.
            count=4
            while True:
                prompt=("Solve the math problem. End with #### followed by the numeric answer.\n\n"+
                        "\n\n".join(shots[:count])+
                        f"\n\nQuestion: {ex['question']}\nAnswer:")
                ids=rt.chat(prompt)
                if len(ids)>=512 or count>=len(train):
                    break
                extra=train.iloc[count]
                shots.append(f"Question: {extra['question']}\nAnswer: "+re.sub(r"<<.*?>>","",str(extra["answer"])))
                count+=1
            gsm.append(dict(ids=ids,answer=numeric_answer(str(ex["answer"]))))

    def gsm_fn(i,spec,R):
        ex=gsm[i]
        gen=rt.generate(ex["ids"],spec,R,4 if a.smoke else 256)
        pred=rt.tok.decode(gen,skip_special_tokens=True)
        parsed=numeric_answer(pred)
        return dict(task="gsm8k",score=float(parsed is not None and parsed==ex["answer"]),
                    prediction=pred,parsed=parsed,answer=ex["answer"],
                    input_tokens=len(ex["ids"]),generated_tokens=len(gen),
                    reached_limit=len(gen)>= (4 if a.smoke else 256))
    gsmjobs={}
    gsmjobs[("FP16",None)]=rt.distributed(
        dict(kind="gsm8k",experiment="exp3",method="FP16",R=None),
        len(gsm),lambda i:gsm_fn(i,None,128))
    for R in (128,0):
        for label,spec in methods.items():
            gsmjobs[(label,R)]=rt.distributed(
                dict(kind="gsm8k",experiment="exp3",method=label,R=R),
                len(gsm),lambda i,spec=spec,R=R:gsm_fn(i,spec,R))
        summarize_generation(rt,"gsm8k",gsmjobs,"GSM8K accuracy; higher is better")

if __name__ == "__main__":
    main()
