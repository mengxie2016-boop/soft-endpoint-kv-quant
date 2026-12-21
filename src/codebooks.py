"""Scalar 2-bit codebook family on the per-group normalized interval [-1, 1].

Every codebook is a 4-level nearest-neighbour quantizer defined by sorted reconstruction
levels and three decision thresholds placed at the midpoints between adjacent levels.
All codebooks operate on the *same* per-group min-max normalization used by KIVI
(z = clip((g - c) / r, -1, 1)), so they share one storage layout and bit budget.

Members
-------
KIVI-INT        uniform levels {-1, -1/3, 1/3, 1}
EP2-MSE         hard-endpoint-preserving {-1, -c, c, 1}, c chosen by unweighted z-MSE
LloydMax-Asym   unconstrained 4-level Lloyd-Max (unweighted z-MSE), asymmetric
AEP2            tail-weighted Lloyd-Max, weight w(u) = 1 + alpha |u|^2 (alpha = 3)
SoftEndpoint    fixed outer levels {-e, e} (or {-e-, e+}), inner levels fitted with
                the tail-weighted objective; C(e, alpha)
LayerRouter     per layer and per role (K or V) selects EP2 or AEP2 (1 bit each)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AEP2_ALPHA = 3.0
AEP2_ITERS = 30
AEP2_INIT = np.array([-0.95, -0.26, 0.26, 0.95], dtype=np.float64)
EP2_C_GRID = np.round(np.linspace(0.05, 0.95, 91), 4)


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------
def nn_thresholds(levels: Sequence[float]) -> np.ndarray:
    levels = np.sort(np.asarray(levels, dtype=np.float64))
    return 0.5 * (levels[1:] + levels[:-1])


def make_histogram(s, nb: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    s = np.clip(np.asarray(s).ravel(), -1.0, 1.0).astype(np.float64)
    h, edges = np.histogram(s, bins=nb, range=(-1.0, 1.0))
    ctr = 0.5 * (edges[1:] + edges[:-1])
    return ctr, h.astype(np.float64)


def apply_codebook(z, levels, thr) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.asarray(levels, dtype=np.float64)[np.searchsorted(np.asarray(thr), z, side="left")]


def weighted_mse(z, levels, thr, alpha: float = 0.0) -> float:
    """mean(w (z - Q(z))^2) / mean(w) with w = 1 + alpha z^2 (alpha = 0: plain MSE)."""
    z = np.asarray(z, dtype=np.float64)
    q = apply_codebook(z, levels, thr)
    w = 1.0 + alpha * z ** 2 if alpha > 0 else np.ones_like(z)
    return float(np.sum(w * (q - z) ** 2) / np.sum(w))


@dataclass
class Codebook:
    name: str
    levels: np.ndarray
    thr: np.ndarray = field(default=None)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.levels = np.sort(np.asarray(self.levels, dtype=np.float64))
        if self.thr is None:
            self.thr = nn_thresholds(self.levels)
        else:
            self.thr = np.asarray(self.thr, dtype=np.float64)

    def __call__(self, z):
        return apply_codebook(z, self.levels, self.thr)

    def mse(self, z, alpha: float = 0.0) -> float:
        return weighted_mse(z, self.levels, self.thr, alpha)

    @property
    def outer(self) -> Tuple[float, float]:
        return float(self.levels[0]), float(self.levels[-1])

    def to_dict(self) -> dict:
        return dict(name=self.name, levels=[float(x) for x in self.levels],
                    thr=[float(x) for x in self.thr], meta=self.meta)


# ---------------------------------------------------------------------------
# Fixed and calibrated codebooks
# ---------------------------------------------------------------------------
def kivi_int() -> Codebook:
    """Uniform 2-bit codebook {-1, -1/3, 1/3, 1}."""
    return Codebook("KIVI-INT", np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]))


def fit_ep2_mse(z, grid: np.ndarray = EP2_C_GRID) -> Codebook:
    """Hard-endpoint-preserving {-1, -c, c, 1}; c minimizes unweighted z-MSE on a grid."""
    z = np.asarray(z, dtype=np.float64).ravel()
    best = None
    for c in grid:
        lv = np.array([-1.0, -float(c), float(c), 1.0])
        th = nn_thresholds(lv)
        e = float(np.mean((apply_codebook(z, lv, th) - z) ** 2))
        if best is None or e < best[0]:
            best = (e, float(c), lv, th)
    return Codebook("EP2-MSE", best[2], best[3], meta=dict(c=best[1], cal_mse_z=best[0]))


def fit_lloyd_max_asym(z, k: int = 4, iters: int = 150, hist=None) -> Codebook:
    """Unconstrained k-level Lloyd-Max minimizing unweighted z-MSE (allows asymmetry)."""
    ctr, h = make_histogram(z) if hist is None else hist
    cw = np.cumsum(h)
    cb = np.sort(np.interp((np.arange(k) + 0.5) / k * cw[-1], cw, ctr))
    for _ in range(iters):
        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])
        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, k - 1)
        sums = np.bincount(bi, weights=h * ctr, minlength=k)
        cnt = np.bincount(bi, weights=h, minlength=k)
        new = np.sort(np.where(cnt > 0, sums / np.maximum(cnt, 1e-30), cb))
        if np.max(np.abs(new - cb)) < 1e-10:
            cb = new
            break
        cb = new
    return Codebook("LloydMax-Asym", np.sort(cb), meta=dict(iters=iters))


def fit_aep2(z, alpha: float = AEP2_ALPHA, iters: int = AEP2_ITERS, init=AEP2_INIT, hist=None) -> Codebook:
    """AEP2: 4-level tail-weighted Lloyd-Max minimizing E[(1 + alpha |u|^2)(u - Q(u))^2].

    Fixed initialization, fixed iteration count, levels clamped to [-1, 1]; identical
    to the calibration used in the screening runs.
    """
    ctr, h = make_histogram(z) if hist is None else hist
    w = h * (1.0 + alpha * np.abs(ctr) ** 2)
    cb = np.sort(np.asarray(init, dtype=np.float64)).copy()
    for _ in range(iters):
        bnd = np.concatenate([[-np.inf], 0.5 * (cb[1:] + cb[:-1]), [np.inf]])
        bi = np.clip(np.searchsorted(bnd, ctr, side="right") - 1, 0, 3)
        sums = np.bincount(bi, weights=w * ctr, minlength=4)
        cnt = np.bincount(bi, weights=w, minlength=4)
        cb = np.sort(np.clip(np.where(cnt > 0, sums / np.maximum(cnt, 1e-30), cb), -1.0, 1.0))
    return Codebook(f"AEP2", cb, meta=dict(alpha=alpha, iters=iters, init=[float(x) for x in init]))


def soft_objective(u, levels, alpha: float = AEP2_ALPHA) -> float:
    """J = mean((1 + alpha u^2)(u - Q(u))^2) on calibration samples u."""
    u = np.asarray(u, dtype=np.float64)
    lv = np.sort(np.asarray(levels, dtype=np.float64))
    q = apply_codebook(u, lv, nn_thresholds(lv))
    return float(np.mean((1.0 + alpha * u ** 2) * (u - q) ** 2))


def fit_soft_endpoint(u, e: float, alpha: float = AEP2_ALPHA, step: float = 0.005,
                      fine: float = 0.001, cmin: float = 0.02) -> Codebook:
    """Symmetric soft-endpoint codebook C(e, alpha) = {-e, -c, c, e}.

    Outer level e is fixed in (0, 1]; inner level c in [cmin, e - 0.02] minimizes the
    tail-weighted objective (grid step 0.005, local refinement 0.001).
    e = 1 recovers a hard-endpoint codebook fitted with the tail-weighted objective.
    """
    u = np.asarray(u, dtype=np.float64).ravel()
    cmax = e - 0.02
    if cmax < cmin:
        raise ValueError(f"outer level e={e} too small for cmin={cmin}")
    grid = np.round(np.arange(cmin, cmax + 1e-9, step), 6)
    vals = [soft_objective(u, [-e, -c, c, e], alpha) for c in grid]
    ib = int(np.argmin(vals))
    c0 = float(grid[ib])
    lo, hi = max(cmin, c0 - step), min(cmax, c0 + step)
    fg = np.round(np.arange(lo, hi + 1e-9, fine), 6)
    fv = [soft_objective(u, [-e, -c, c, e], alpha) for c in fg]
    jf = int(np.argmin(fv))
    c = float(fg[jf])
    lv = np.array([-e, -c, c, e])
    return Codebook(f"SoftEndpoint(e={e:g})", lv, meta=dict(
        e=float(e), c=c, alpha=alpha, J=float(fv[jf]),
        c_at_boundary=bool(abs(c - cmin) < 1e-9 or abs(c - cmax) < 1e-9)))


def fit_soft_endpoint_asym(u, e_neg: float, e_pos: float, alpha: float = AEP2_ALPHA,
                           step: float = 0.01, fine: float = 0.002, cmin: float = 0.02) -> Codebook:
    """Asymmetric soft-endpoint codebook {-e-, -c-, c+, e+} with fixed outer levels.

    Inner levels are found by coordinate descent on the tail-weighted objective over
    grids (coarse step, then local refinement).
    """
    u = np.asarray(u, dtype=np.float64).ravel()

    def search(fixed_cp: Optional[float], side: str, grid):
        best = None
        for c in grid:
            cm = float(c) if side == "-" else fixed_cp
            cp = float(c) if side == "+" else fixed_cp
            lv = [-e_neg, -cm, cp, e_pos]
            if not (lv[0] < lv[1] < lv[2] < lv[3]):
                continue
            j = soft_objective(u, lv, alpha)
            if best is None or j < best[0]:
                best = (j, float(c))
        return best

    gm = np.round(np.arange(cmin, max(cmin, e_neg - 0.02) + 1e-9, step), 6)
    gp = np.round(np.arange(cmin, max(cmin, e_pos - 0.02) + 1e-9, step), 6)
    cm, cp = float(gm[len(gm) // 3]), float(gp[len(gp) // 3])
    for _ in range(6):
        cm = search(cp, "-", gm)[1]
        cp = search(cm, "+", gp)[1]
    fm = np.round(np.arange(max(cmin, cm - step), min(e_neg - 0.02, cm + step) + 1e-9, fine), 6)
    cm = search(cp, "-", fm)[1]
    fp = np.round(np.arange(max(cmin, cp - step), min(e_pos - 0.02, cp + step) + 1e-9, fine), 6)
    cp = search(cm, "+", fp)[1]
    lv = np.array([-e_neg, -cm, cp, e_pos])
    return Codebook(f"SoftEndpointAsym(e-={e_neg:g},e+={e_pos:g})", lv,
                    meta=dict(e_neg=float(e_neg), e_pos=float(e_pos), c_neg=cm, c_pos=cp,
                              alpha=alpha, J=soft_objective(u, lv, alpha)))


# ---------------------------------------------------------------------------
# Layer routing
# ---------------------------------------------------------------------------
class LayerRouter:
    """Per-layer, per-role selection between EP2 and AEP2 (1 bit per K/V per layer).

    For layer l and role r in {K, V} the calibration objective of candidate b is
        J_{l,K}(b) = 0.5 * E_logit(b)/E_logit(EP2) + 0.5 * E_tail(b)/E_tail(EP2)
        J_{l,V}(b) = 0.5 * E_out(b)/E_out(EP2)   + 0.5 * E_recon(b)/E_recon(EP2)
    where E_logit is the attention-logit MSE with only K quantized, E_out the
    attention-output MSE with only V quantized (tail queries, quantized prefix of the
    R=128 layout), E_tail the element-wise squared error on |z| > 0.8, and E_recon the
    element-wise MSE on normalized z.  AEP2 is selected iff J(AEP2) < J(EP2).

    Stability: the decision is repeated on a 70% / 30% split of the calibration
    sequences and the agreement with the full-calibration decision is reported.
    """

    CANDIDATES = ("EP2", "AEP2")
    TAIL_ABS = 0.8

    def __init__(self, codebooks: Dict[str, Dict[str, Codebook]], n_layers: int):
        """codebooks[b][role] -> Codebook for b in {EP2, AEP2}, role in {K, V}."""
        self.cb = codebooks
        self.n_layers = n_layers
        self.table: Dict[str, List[str]] = {"K": [], "V": []}
        self.details: dict = {}

    @classmethod
    def elementwise_terms(cls, z, cb_pair: Dict[str, Codebook]) -> Dict[str, Tuple[float, float]]:
        """Returns {b: (E_tail, E_recon)} for normalized samples z."""
        z = np.asarray(z, dtype=np.float64)
        tail = np.abs(z) > cls.TAIL_ABS
        out = {}
        for b, cbk in cb_pair.items():
            err2 = (cbk(z) - z) ** 2 if z.size else np.zeros(0)
            out[b] = (float(err2[tail].mean()) if tail.any() else float("nan"),
                      float(err2.mean()) if z.size else float("nan"))
        return out

    @staticmethod
    def decide(role: str, attn: Dict[str, Tuple[float, float]],
               elem: Dict[str, Tuple[float, float]]) -> dict:
        """attn[b] = (E_logit, E_out); elem[b] = (E_tail, E_recon)."""
        if role == "K":
            a = {b: float(attn[b][0]) for b in attn}
            c = {b: float(elem[b][0]) for b in elem}
        elif role == "V":
            a = {b: float(attn[b][1]) for b in attn}
            c = {b: float(elem[b][1]) for b in elem}
        else:
            raise ValueError(role)
        J = {}
        for b in LayerRouter.CANDIDATES:
            na = a[b] / a["EP2"] if a["EP2"] > 0 else 1.0
            nc = c[b] / c["EP2"] if c["EP2"] > 0 else 1.0
            J[b] = 0.5 * na + 0.5 * nc
        choice = "AEP2" if J["AEP2"] < J["EP2"] else "EP2"
        return dict(choice=choice, J=J, attn=a, elem=c)

    def fit(self, stats_fn, n_cal_seq: int) -> dict:
        """stats_fn(layer, role, seq_indices) -> (attn_terms, elem_terms).

        Calibration sequences are split into the first 70% and the remaining 30%.
        """
        full = list(range(n_cal_seq))
        if n_cal_seq >= 2:
            n70 = max(1, int(round(0.7 * n_cal_seq)))
            splits = {"full": full, "70": full[:n70], "30": full[n70:]}
        else:
            splits = {"full": full, "70": full, "30": full}
        tabs = {p: {"K": [], "V": []} for p in splits}
        for li in range(self.n_layers):
            self.details[li] = {}
            for role in ("K", "V"):
                for p, idx in splits.items():
                    attn, elem = stats_fn(li, role, idx)
                    d = self.decide(role, attn, elem)
                    tabs[p][role].append(d["choice"])
                    if p == "full":
                        self.details[li][role] = d
        self.table = tabs["full"]
        stability = {}
        for role in ("K", "V"):
            for p in ("70", "30"):
                stability[f"{role}_{p}_vs_full_pct"] = 100.0 * sum(
                    x == y for x, y in zip(tabs[p][role], tabs["full"][role])) / max(self.n_layers, 1)
        return dict(table=self.table, split_tables={p: tabs[p] for p in ("70", "30")},
                    stability=stability,
                    n_aep2={r: int(sum(x == "AEP2" for x in self.table[r])) for r in ("K", "V")},
                    routing_bits=2 * self.n_layers)

    def layer_codebooks(self) -> Dict[str, List[Codebook]]:
        return {role: [self.cb[b][role] for b in self.table[role]] for role in ("K", "V")}
