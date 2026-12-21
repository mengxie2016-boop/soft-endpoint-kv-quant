"""Group-wise 2-bit KV-cache quantizer in the KIVI layout.

* Keys   : per-channel groups of G = 128 consecutive tokens (per KV head, per channel).
* Values : per-token groups of Gv channels (Gv = G if D % G == 0, else D if D < G, else gcd(D, G)).
* Residual window R: the most recent tokens are kept in FP16.  A completed group of G
  tokens is quantized once at least R newer tokens follow it, i.e. when
  (T - n_quantized) - R >= G.  R = 128 keeps at least the last 128 tokens in FP16;
  R = 0 quantizes every completed group.
* Storage: 2 bits per element plus one FP16 minimum and one FP16 maximum per group of
  128 elements = 2 + 32/128 = 2.25 bits/element.  All codebooks in this repository
  share this layout, so the bit budget is identical; layer routing adds one bit per
  layer and role (2 * n_layers bits in total), which is negligible.

The core routines are NumPy.  ``StreamingKVCache`` is a torch/transformers cache used
for model evaluation and is imported lazily.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .codebooks import Codebook, nn_thresholds

EPS = 1e-8
CodebookSpec = Union[Codebook, Sequence[Codebook], None]


def bits_per_element(bits: int = 2, G: int = 128, param_bits: int = 16, n_params: int = 2) -> float:
    """Average bits per element of the quantized part of the cache."""
    return bits + n_params * param_bits / G


def value_group_size(D: int, G: int = 128) -> int:
    return G if D % G == 0 else (D if D < G else math.gcd(D, G))


def affine_norm(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row min-max normalization to [-1, 1]; returns (z, center, half_range)."""
    g = np.asarray(g, dtype=np.float64)
    m = g.min(axis=1, keepdims=True)
    M = g.max(axis=1, keepdims=True)
    c = (M + m) * 0.5
    r = (M - m) * 0.5 + EPS
    z = np.clip((g - c) / r, -1.0, 1.0)
    return z, c, r


def k_groups(k: np.ndarray) -> Tuple[np.ndarray, tuple]:
    """k: (B, H, T, D) -> rows of G consecutive tokens for each (b, h, d)."""
    B, H, T, D = k.shape
    return np.asarray(k, dtype=np.float64).transpose(0, 1, 3, 2).reshape(-1, T), (B, H, T, D)


def k_ungroup(g: np.ndarray, shape: tuple) -> np.ndarray:
    B, H, T, D = shape
    return g.reshape(B, H, D, T).transpose(0, 1, 3, 2)


def v_groups(v: np.ndarray, Gv: int) -> np.ndarray:
    return np.asarray(v, dtype=np.float64).reshape(-1, Gv)


class ScalarQuantizer:
    """Nearest-neighbour scalar quantizer defined by levels and thresholds."""

    def __init__(self, cb: Codebook):
        self.levels = np.asarray(cb.levels, dtype=np.float64)
        self.thr = np.asarray(cb.thr if cb.thr is not None else nn_thresholds(cb.levels), dtype=np.float64)
        self.name = cb.name

    def __call__(self, z):
        return self.levels[np.searchsorted(self.thr, z, side="left")]

    def codes(self, z):
        return np.searchsorted(self.thr, z, side="left").astype(np.uint8)


class GroupQuantizer:
    """Quantize / dequantize K or V blocks of G tokens with a (possibly per-layer) codebook.

    The quantizer stores the normalized codes implicitly by returning dequantized
    values (fake quantization), which is sufficient for accuracy evaluation.
    """

    def __init__(self, qk: CodebookSpec = None, qv: CodebookSpec = None, G: int = 128):
        self.qk, self.qv, self.G = qk, qv, G

    @staticmethod
    def _pick(spec: CodebookSpec, layer_idx: int) -> Optional[ScalarQuantizer]:
        if spec is None:
            return None
        if isinstance(spec, (list, tuple)):
            spec = spec[layer_idx]
        return ScalarQuantizer(spec)

    def quantize_block(self, x: np.ndarray, kind: str, layer_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """x: (B, H, T, D) block with T == G (K) ; returns (dequantized, normalized z)."""
        if kind == "K":
            g, shape = k_groups(x)
            q = self._pick(self.qk, layer_idx)
        else:
            Gv = value_group_size(x.shape[-1], self.G)
            g = v_groups(x, Gv)
            shape = tuple(x.shape)
            q = self._pick(self.qv, layer_idx)
        z, c, r = affine_norm(g)
        if q is None:
            gh = g
        else:
            gh = c + r * q(z)
        out = k_ungroup(gh, shape) if kind == "K" else gh.reshape(shape)
        return out, z

    def simulate(self, x: np.ndarray, kind: str, R: int = 128, layer_idx: int = 0) -> Tuple[np.ndarray, int]:
        """Apply streaming group quantization to a full (B, H, T, D) tensor.

        Returns (tensor with quantized prefix, number of quantized tokens).
        """
        T = x.shape[-2]
        out = np.array(x, dtype=np.float64, copy=True)
        nq = 0
        while (T - nq) - R >= self.G:
            blk, _ = self.quantize_block(out[:, :, nq:nq + self.G, :], kind, layer_idx)
            out[:, :, nq:nq + self.G, :] = blk
            nq += self.G
        return out, nq


def quantized_token_count(T: int, R: int = 128, G: int = 128) -> int:
    """Number of tokens quantized by the streaming rule for a cache of length T."""
    nq = 0
    while (T - nq) - R >= G:
        nq += G
    return nq


def effective_bits_per_element(T: int, R: int = 128, G: int = 128, bits: int = 2) -> float:
    """Bits per element including the FP16 residual window (for reporting only)."""
    nq = quantized_token_count(T, R, G)
    if T == 0:
        return float("nan")
    return (nq * bits_per_element(bits, G) + (T - nq) * 16.0) / T


# ---------------------------------------------------------------------------
# torch streaming cache (lazy import)
# ---------------------------------------------------------------------------
def make_streaming_cache(qk=None, qv=None, R: int = 128, G: int = 128, collect: Optional[dict] = None):
    """Create a transformers DynamicCache subclass implementing the streaming KIVI layout.

    qk / qv: None (FP16), a Codebook, or a list of Codebooks indexed by layer (routing).
    collect: optional dict that receives normalized z samples per kind ('K', 'V').
    """
    import torch
    from transformers.cache_utils import DynamicCache

    class _TQ:
        def __init__(self, cb: Codebook):
            self.levels_cpu = torch.tensor(np.asarray(cb.levels), dtype=torch.float32)
            self.thr_cpu = torch.tensor(np.asarray(cb.thr), dtype=torch.float32)
            self._cache = {}

        def qz(self, z):
            key = str(z.device)
            if key not in self._cache:
                self._cache[key] = (self.levels_cpu.to(z.device), self.thr_cpu.to(z.device))
            lv, th = self._cache[key]
            return lv[torch.bucketize(z.contiguous(), th)]

    def wrap(spec):
        if spec is None:
            return None
        if isinstance(spec, (list, tuple)):
            return [_TQ(c) for c in spec]
        return _TQ(spec)

    class StreamingKVCache(DynamicCache):
        def __init__(self):
            super().__init__()
            self.qk, self.qv = wrap(qk), wrap(qv)
            self.R, self.G = R, G
            self.n_quant: Dict[int, int] = {}
            self.collect = collect
            self.Gv = None

        def _get(self, i):
            if hasattr(self, "layers"):
                return self.layers[i].keys, self.layers[i].values
            return self.key_cache[i], self.value_cache[i]

        def _set(self, i, k, v):
            if hasattr(self, "layers"):
                self.layers[i].keys, self.layers[i].values = k, v
            else:
                self.key_cache[i], self.value_cache[i] = k, v

        def _block(self, x, kind, layer_idx):
            if kind == "K":
                B, H, T, D = x.shape
                g = x.float().permute(0, 1, 3, 2).reshape(-1, T)
                q = self.qk
            else:
                D = x.shape[-1]
                if self.Gv is None:
                    self.Gv = value_group_size(D, self.G)
                g = x.float().reshape(-1, self.Gv)
                q = self.qv
            if isinstance(q, list):
                q = q[layer_idx]
            m = g.amin(1, keepdim=True)
            M = g.amax(1, keepdim=True)
            c = (M + m) * 0.5
            r = (M - m) * 0.5 + EPS
            z = ((g - c) / r).clamp(-1.0, 1.0)
            if self.collect is not None:
                self.collect.setdefault(kind, []).append(z.reshape(-1).detach().float().cpu())
            if q is None:
                return x
            gh = (c + r * q.qz(z)).to(x.dtype)
            if kind == "K":
                B, H, T, D = x.shape
                return gh.reshape(B, H, D, T).permute(0, 1, 3, 2)
            return gh.reshape(x.shape)

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            k, v = super().update(key_states, value_states, layer_idx, *args, **kwargs)
            if k is None:
                k, v = self._get(layer_idx)
            T = k.shape[-2]
            nq = self.n_quant.get(layer_idx, 0)
            if (T - nq) - self.R >= self.G:
                k, v = k.clone(), v.clone()
                while (T - nq) - self.R >= self.G:
                    k[:, :, nq:nq + self.G, :] = self._block(k[:, :, nq:nq + self.G, :], "K", layer_idx)
                    v[:, :, nq:nq + self.G, :] = self._block(v[:, :, nq:nq + self.G, :], "V", layer_idx)
                    nq += self.G
                self.n_quant[layer_idx] = nq
                self._set(layer_idx, k, v)
            else:
                self.n_quant.setdefault(layer_idx, nq)
            return k, v

    return StreamingKVCache()



def kv_cache_storage(T: int, n_layers: int, n_kv_heads: int, head_dim: int, R: int = 128, G: int = 128,
                     quantized: bool = True, bits: int = 2, n_levels: int = 4) -> Dict[str, float]:
    """Theoretical KV-cache storage of the KIVI layout for a cache of length T (all layers).

    Quantized part: bits-bit codes plus one FP16 minimum and one FP16 maximum per group of G
    elements; the unquantized residual (recent tokens) is stored in FP16.  The codebook metadata is
    n_levels FP32 levels per role (K and V), shared by all layers; thresholds are level midpoints
    and are not stored.  Returns sizes in MB (2**20 bytes) and the compression ratio against FP16.
    """
    nq = quantized_token_count(T, R, G) if quantized else 0
    elems_kv = 2 * n_layers * n_kv_heads * head_dim * T
    q_elems = 2 * n_layers * n_kv_heads * head_dim * nq
    quant_bits = float(bits) * q_elems
    n_blocks = nq // G
    k_groups_n = n_layers * n_kv_heads * head_dim * n_blocks
    Gv = value_group_size(head_dim, G)
    v_groups_n = n_layers * n_kv_heads * nq * (head_dim // Gv)
    scale_bits = 32.0 * (k_groups_n + v_groups_n)
    resid_bits = 16.0 * (elems_kv - q_elems)
    cb_bytes = 0 if nq == 0 else 2 * n_levels * 4
    mb = 8 * 2 ** 20
    total_mb = (quant_bits + scale_bits + resid_bits) / mb + cb_bytes / 2 ** 20
    fp16_mb = 16.0 * elems_kv / mb
    return dict(cache_len=T, quantized_tokens=nq, kv_quant_MB=quant_bits / mb, kv_scales_MB=scale_bits / mb,
                kv_residual_fp16_MB=resid_bits / mb, codebook_metadata_bytes=cb_bytes, kv_total_MB=total_mb,
                fp16_equiv_MB=fp16_mb, compression_vs_fp16=fp16_mb / total_mb if total_mb else float("nan"))
