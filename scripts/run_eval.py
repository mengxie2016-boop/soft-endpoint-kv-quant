#!/usr/bin/env python3
"""Evaluate 2-bit KV-cache codebooks: calibration, WikiText-2 perplexity and LongBench.

Example
-------
python scripts/run_eval.py --model Qwen/Qwen2.5-7B-Instruct \
    --methods FP16,KIVI-INT,EP2-MSE,LloydMax-Asym,AEP2-Both,C2_AEP2K_EP2V,C3_EP2K_AEP2V,\
C4_Soft82,C5_Soft88,C6_K76_V92,C7_LayerRouted \
    --parts calib,ppl,longbench --out results/run2

Writes <out>.json and <out>.md with paired bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.codebooks import (Codebook, kivi_int, fit_ep2_mse, fit_lloyd_max_asym, fit_aep2,  # noqa: E402
                           fit_soft_endpoint, make_histogram, LayerRouter, AEP2_ALPHA)
from src.kv_quant import bits_per_element, make_streaming_cache, value_group_size  # noqa: E402
from src.metrics import paired_bootstrap  # noqa: E402
from src import longbench as LB  # noqa: E402

SEQ = 2048
ROUTE_R = 128

# method -> (K codebook, V codebook); "ROUTED" = per-layer {EP2, AEP2}
METHODS = {
    "KIVI-INT": ("KIVI", "KIVI"),
    "EP2-MSE": ("EP2", "EP2"),
    "LloydMax-Asym": ("LM", "LM"),
    "RAEQ-KV": ("EP2", "LM"),
    "Rev-KV": ("LM", "EP2"),
    "AEP2-Both": ("AEP2", "AEP2"),
    "AEP2-K+LM-V": ("AEP2", "LM"),
    "LM-K+AEP2-V": ("LM", "AEP2"),
    "C0_EP2": ("EP2", "EP2"),
    "C1_AEP2": ("AEP2", "AEP2"),
    "C2_AEP2K_EP2V": ("AEP2", "EP2"),
    "C3_EP2K_AEP2V": ("EP2", "AEP2"),
    "C4_Soft82": ("Soft82", "Soft82"),
    "C5_Soft88": ("Soft88", "Soft88"),
    "C6_K76_V92": ("Soft76", "Soft92"),
    "C7_LayerRouted": ("ROUTED", "ROUTED"),
    # local endpoint neighborhood around C6 (confirmation run)
    "R3_K72_V92": ("Soft72", "Soft92"),
    "R3_K80_V92": ("Soft80", "Soft92"),
    "R3_K76_V88": ("Soft76", "Soft88"),
    "R3_K76_V96": ("Soft76", "Soft96"),
}
SOFT_E = {"Soft72": 0.72, "Soft76": 0.76, "Soft80": 0.80, "Soft82": 0.82, "Soft88": 0.88,
          "Soft92": 0.92, "Soft96": 0.96}
DEFAULT_METHODS = "FP16,KIVI-INT,EP2-MSE,LloydMax-Asym,AEP2-Both,C2_AEP2K_EP2V,C3_EP2K_AEP2V,C4_Soft82,C5_Soft88,C6_K76_V92,C7_LayerRouted"
RUN2_CANDIDATES = ["C0_EP2", "C1_AEP2", "C2_AEP2K_EP2V", "C3_EP2K_AEP2V",
                   "C4_Soft82", "C5_Soft88", "C6_K76_V92", "C7_LayerRouted"]
METHOD_PRESETS = {
    "run2": ["FP16"] + RUN2_CANDIDATES,
    "run2-candidates": list(RUN2_CANDIDATES),
    "screening": ["FP16", "KIVI-INT", "EP2-MSE", "LloydMax-Asym", "RAEQ-KV", "Rev-KV",
                  "AEP2-Both", "AEP2-K+LM-V", "LM-K+AEP2-V"],
    # confirmation run (Run 3)
    "run3-neighborhood": ["C6_K76_V92", "R3_K72_V92", "R3_K80_V92", "R3_K76_V88", "R3_K76_V96"],
    "run3-residual": ["KIVI-INT", "EP2-MSE", "AEP2-Both", "C4_Soft82", "C5_Soft88", "C6_K76_V92"],
    "run3-longbench": ["FP16", "KIVI-INT", "EP2-MSE", "C5_Soft88", "C6_K76_V92"],
    "run3-3b": ["FP16", "KIVI-INT", "EP2-MSE", "LloydMax-Asym", "AEP2-Both", "C4_Soft82",
                "C5_Soft88", "C6_K76_V92"],
}
PPL_CHUNK = 128


def expand_methods(spec: str):
    """Expand a preset name or a comma-separated list; presets may be mixed with names."""
    out = []
    for tok in (x.strip() for x in spec.split(",")):
        if not tok:
            continue
        for m in METHOD_PRESETS.get(tok, [tok]):
            if m not in out:
                out.append(m)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--methods", default=DEFAULT_METHODS,
                   help="comma-separated methods, or a preset: run2 = FP16 + C0..C7; "
                        "run2-candidates = C0..C7; screening = FP16 + screening baselines; "
                        "run3-neighborhood, run3-residual, run3-longbench, run3-3b = confirmation-run sets")
    p.add_argument("--parts", default="calib,ppl,longbench")
    p.add_argument("--residuals", default="128,0", help="residual windows for WikiText-2 PPL")
    p.add_argument("--ppl-chunk", type=int, default=PPL_CHUNK,
                   help="streaming chunk (tokens) for WikiText-2 PPL; 128 is the default protocol. "
                        "Residual windows R in 1..G-1 act exactly like R=G with 128-token chunks, so "
                        "use e.g. --ppl-chunk 32 to distinguish R=32 and R=64 from R=128")
    p.add_argument("--G", type=int, default=128)
    p.add_argument("--alpha", type=float, default=AEP2_ALPHA)
    p.add_argument("--n-cal-seq", type=int, default=4)
    p.add_argument("--n-test-seq", type=int, default=32)
    p.add_argument("--lb-tasks", default="lcc,triviaqa,hotpotqa")
    p.add_argument("--lb-n", type=int, default=40)
    p.add_argument("--lb-offset", type=int, default=0,
                   help="skip this many qualifying LongBench examples per task before taking --lb-n; "
                        "e.g. --lb-offset 40 --lb-n 60 evaluates qualifying positions 40..99")
    p.add_argument("--lb-R", type=int, default=128)
    p.add_argument("--lb-max-input", type=int, default=4096)
    p.add_argument("--lb-min-input", type=int, default=1024)
    p.add_argument("--lb-data-dir", default="longbench_data")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--device-map", default="auto")
    p.add_argument("--out", default="results/eval")
    p.add_argument("--codebooks", default=None, help="optional JSON of pre-calibrated codebooks to reuse")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    T0 = time.time()
    methods = expand_methods(args.methods)
    parts = set(x.strip() for x in args.parts.split(","))
    residuals = [int(x) for x in args.residuals.split(",")]
    G = args.G
    for m in methods:
        if m != "FP16" and m not in METHODS:
            raise SystemExit(f"unknown method {m}; known: {sorted(METHODS)}")

    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = dict(device_map=args.device_map) if torch.cuda.is_available() else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, **kw).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, **kw).eval()
    if not torch.cuda.is_available():
        model = model.to(dtype)
    IN_DEV = model.get_input_embeddings().weight.device
    cfg = model.config
    NLAYERS = cfg.num_hidden_layers
    N_Q = cfg.num_attention_heads
    N_KV = getattr(cfg, "num_key_value_heads", N_Q)
    HEAD_DIM = getattr(cfg, "head_dim", None) or cfg.hidden_size // N_Q
    N_REP = N_Q // N_KV

    res = dict(model=args.model, dtype=args.dtype, G=G, bits_per_element=bits_per_element(2, G),
               alpha=args.alpha, methods=methods, codebooks={}, routing=None, ppl={}, longbench={}, errors=[])

    def fwd(ids, cache):
        with torch.no_grad():
            return model(input_ids=ids, past_key_values=cache, use_cache=True).logits

    def free_mem():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- data ----------------
    def load_wt(split):
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]
        except Exception:
            import pandas as pd
            fn = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}[split]
            df = pd.read_parquet(f"hf://datasets/Salesforce/wikitext/wikitext-2-raw-v1/{fn}")
            return tok("\n\n".join(df["text"].tolist()), return_tensors="pt").input_ids[0]

    train_ids = load_wt("train")
    cal_ids = train_ids[: args.n_cal_seq * SEQ]

    # ---------------- calibration ----------------
    CB: dict = {}
    if args.codebooks:
        saved = json.load(open(args.codebooks))
        for name, roles in saved["codebooks"].items():
            CB[name] = {r: Codebook(name, v["levels"], v.get("thr"), v.get("meta", {})) for r, v in roles.items()}
    else:
        col = {}
        for i in range(args.n_cal_seq):
            ids = cal_ids[i * SEQ:(i + 1) * SEQ].to(IN_DEV)
            cache = make_streaming_cache(None, None, R=128, G=G, collect=col)
            for s in range(0, SEQ, 128):
                fwd(ids[s:s + 128].unsqueeze(0), cache)
            del cache
        rng = np.random.default_rng(args.seed)
        calz = {}
        for kind in ("K", "V"):
            z = torch.cat(col[kind]).numpy().astype(np.float64)
            if z.size > 250_000:
                z = z[rng.choice(z.size, 250_000, replace=False)]
            calz[kind] = z
        needed = set()
        for m in methods:
            if m != "FP16":
                needed.update(METHODS[m])
        if "ROUTED" in needed:
            needed.update({"EP2", "AEP2"})
        needed.discard("ROUTED")
        for kind in ("K", "V"):
            z = calz[kind]
            hist = make_histogram(z)
            fitted = {"KIVI": kivi_int(), "EP2": fit_ep2_mse(z), "LM": fit_lloyd_max_asym(z, hist=hist),
                      "AEP2": fit_aep2(z, alpha=args.alpha, hist=hist)}
            for s, e in SOFT_E.items():
                if s in needed:
                    fitted[s] = fit_soft_endpoint(z, e, alpha=args.alpha)
            for name, cb in fitted.items():
                cb.meta["cal_mse_z"] = cb.mse(z)
                cb.meta["cal_tail_weighted_mse"] = cb.mse(z, args.alpha)
                CB.setdefault(name, {})[kind] = cb
    res["codebooks"] = {n: {r: c.to_dict() for r, c in roles.items()} for n, roles in CB.items()}

    # ---------------- layer routing ----------------
    ROUTE = {"K": ["EP2"] * NLAYERS, "V": ["EP2"] * NLAYERS}
    if any(m != "FP16" and "ROUTED" in METHODS[m] for m in methods):
        res["routing"] = calibrate_routing(model, tok, cal_ids, args, CB, G, NLAYERS, N_Q, N_KV, HEAD_DIM,
                                           N_REP, IN_DEV, ROUTE)

    def spec(method):
        if method == "FP16":
            return None, None
        a, b = METHODS[method]

        def role(name, r):
            if name == "ROUTED":
                return [CB[ROUTE[r][li]][r] for li in range(NLAYERS)]
            return CB[name][r]
        return role(a, "K"), role(b, "V")

    def cache_for(method, R):
        qk, qv = spec(method)
        return make_streaming_cache(qk, qv, R=R, G=G)

    # ---------------- WikiText-2 PPL ----------------
    if "ppl" in parts:
        test_ids = load_wt("test")[: args.n_test_seq * SEQ]

        step = args.ppl_chunk
        if step <= 0:
            raise SystemExit("--ppl-chunk must be positive")

        def stream_nll(ids_1d, method, R):
            ids = ids_1d.to(IN_DEV)
            cache = cache_for(method, R)
            nll, cnt, prev_last = 0.0, 0, None
            for s in range(0, ids.numel(), step):
                chunk = ids[s:s + 128].unsqueeze(0)
                logits = fwd(chunk, cache)[0].float()
                tgt = chunk[0].to(logits.device)
                C = chunk.shape[1]
                if prev_last is not None:
                    nll += float(torch.nn.functional.cross_entropy(prev_last.unsqueeze(0), tgt[:1]))
                    cnt += 1
                if C > 1:
                    nll += float(torch.nn.functional.cross_entropy(logits[:-1], tgt[1:], reduction="sum"))
                    cnt += C - 1
                prev_last = logits[-1]
            del cache
            free_mem()
            return nll / cnt

        pa = res["ppl"] = dict(n_test_seq=args.n_test_seq, seq_len=SEQ, chunk=args.ppl_chunk,
                               residuals=residuals, rows=[], seq_nll={}, bootstrap=[])
        fp = [stream_nll(test_ids[i * SEQ:(i + 1) * SEQ], "FP16", 128) for i in range(args.n_test_seq)]
        pa["seq_nll"]["FP16"] = fp
        fp_nll = float(np.mean(fp))
        pa["fp16_ppl"] = math.exp(fp_nll)
        for R in residuals:
            for m in methods:
                if m == "FP16":
                    continue
                try:
                    seq = [stream_nll(test_ids[i * SEQ:(i + 1) * SEQ], m, R) for i in range(args.n_test_seq)]
                except Exception as e:  # keep going, record error
                    res["errors"].append(f"ppl R={R} {m}: {e!r}")
                    continue
                pa["seq_nll"][f"R{R}/{m}"] = seq
                nll = float(np.mean(seq))
                pa["rows"].append(dict(R=R, method=m, ppl=math.exp(nll), dNLL=nll - fp_nll))
                print(f"PPL R={R} {m}: {math.exp(nll):.4f} [{time.time() - T0:.0f}s]", flush=True)
        for R in residuals:
            keys = [f"R{R}/{m}" for m in methods if m != "FP16" and f"R{R}/{m}" in pa["seq_nll"]]
            for i, k1 in enumerate(keys):
                for k2 in keys[:i]:
                    b = paired_bootstrap(pa["seq_nll"][k1], pa["seq_nll"][k2], args.n_boot, args.seed)
                    pa["bootstrap"].append(dict(R=R, method=k1.split("/")[1], ref=k2.split("/")[1], **b))

    # ---------------- LongBench ----------------
    if "longbench" in parts:
        root = LB.ensure_longbench(args.lb_data_dir)
        tasks = [t.strip() for t in args.lb_tasks.split(",") if t.strip()]
        eos_ids = set()
        ge = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos_ids.update(int(x) for x in (ge if isinstance(ge, (list, tuple)) else [ge]) if ge is not None)
        if tok.eos_token_id is not None:
            eos_ids.add(int(tok.eos_token_id))

        def greedy(ids, method, max_new):
            ids = ids.to(IN_DEV)
            cache = cache_for(method, args.lb_R)
            logits = None
            for s in range(0, int(ids.numel()), 1024):
                logits = fwd(ids[s:s + 1024].unsqueeze(0), cache)
            nxt = int(logits[0, -1].argmax())
            gen = []
            for _ in range(max_new):
                if nxt in eos_ids:
                    break
                gen.append(nxt)
                logits = fwd(torch.tensor([[nxt]], device=IN_DEV), cache)
                nxt = int(logits[0, -1].argmax())
            del cache
            free_mem()
            return tok.decode(gen, skip_special_tokens=True)

        pb = res["longbench"] = dict(R=args.lb_R, n=args.lb_n, offset=args.lb_offset, scores={},
                                     per_example={}, predictions={},
                                     lcc_stats={}, qa_first_line={}, bootstrap=[], task_info={})
        for t in tasks:
            rows = LB.load_task(root, t)
            sel = []
            n_qual = 0
            for idx, ex in enumerate(rows):
                ids, raw_len, trunc = LB.build_prompt_ids_chat(tok, t, ex, args.lb_max_input)
                if int(ids.numel()) < args.lb_min_input:
                    continue
                pos = n_qual
                n_qual += 1
                if pos < args.lb_offset:
                    continue
                sel.append(dict(ids=ids, answers=ex["answers"], truncated=trunc, pos=pos, file_idx=idx))
                if len(sel) >= args.lb_n:
                    break
            pb["task_info"][t] = dict(n=len(sel), n_truncated=sum(s["truncated"] for s in sel),
                                      chat_template=t in LB.CHAT_TASKS,
                                      qualifying_positions=[s["pos"] for s in sel],
                                      file_idx=[s["file_idx"] for s in sel])
            for m in methods:
                preds = [greedy(s["ids"], m, LB.DATASET2MAXGEN[t]) for s in sel]
                sc = [100.0 * LB.score_example(t, p, s["answers"]) for p, s in zip(preds, sel)]
                pb["predictions"].setdefault(t, {})[m] = preds
                pb["per_example"].setdefault(t, {})[m] = sc
                pb["scores"].setdefault(t, {})[m] = float(np.mean(sc)) if sc else float("nan")
                if t == "lcc":
                    lines = [LB.lcc_pred_line(p) for p in preds]
                    pb["lcc_stats"][m] = dict(n=len(sc), n_lt20=int(sum(x < 20 for x in sc)),
                                              n_ge80=int(sum(x >= 80 for x in sc)),
                                              n_short_pred=int(sum(len(l) < 3 for l in lines)))
                else:
                    pb["qa_first_line"].setdefault(t, {})[m] = float(np.mean(
                        [100.0 * LB.first_line_qa_score(p, s["answers"]) for p, s in zip(preds, sel)]))
                print(f"LongBench {t} {m}: {pb['scores'][t][m]:.2f} [{time.time() - T0:.0f}s]", flush=True)
            ms = [m for m in methods if m in pb["per_example"][t]]
            for i, m1 in enumerate(ms):
                for m2 in ms[:i]:
                    b = paired_bootstrap(pb["per_example"][t][m1], pb["per_example"][t][m2], args.n_boot, args.seed)
                    pb["bootstrap"].append(dict(task=t, method=m1, ref=m2, **b))
        if tasks:
            for m in methods:
                vals = [pb["scores"][t][m] for t in tasks if m in pb["scores"].get(t, {})]
                if vals:
                    pb["scores"].setdefault("Avg", {})[m] = float(np.mean(vals))
        # pooled comparison: per-example scores of all tasks concatenated (as in the confirmation run)
        if len(tasks) > 1:
            ms = [m for m in methods if all(m in pb["per_example"].get(t, {}) for t in tasks)]
            pooled = {m: [x for t in tasks for x in pb["per_example"][t][m]] for m in ms}
            for i, m1 in enumerate(ms):
                for m2 in ms[:i]:
                    b = paired_bootstrap(pooled[m1], pooled[m2], args.n_boot, args.seed)
                    pb["bootstrap"].append(dict(task="ALL(pooled)", method=m1, ref=m2, **b))

    res["elapsed_s"] = time.time() - T0
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    open(args.out + ".md", "w").write(to_markdown(res))
    print(f"wrote {args.out}.json / .md", flush=True)


def calibrate_routing(model, tok, cal_ids, args, CB, G, NLAYERS, N_Q, N_KV, HEAD_DIM, N_REP, IN_DEV, ROUTE):
    """Per-layer routing calibration on WikiText-2 train (objective at R=128)."""
    import torch

    n_seq = args.n_cal_seq
    lay_z = {kd: {li: [] for li in range(NLAYERS)} for kd in ("K", "V")}
    for i in range(n_seq):
        cur = {kd: {} for kd in ("K", "V")}
        cache = make_streaming_cache(None, None, R=ROUTE_R, G=G)
        orig = cache._block

        def block(x, kind, layer_idx, _cur=cur, _orig=orig):
            out = _orig(x, kind, layer_idx)
            g = (x.float().permute(0, 1, 3, 2).reshape(-1, x.shape[-2]) if kind == "K"
                 else x.float().reshape(-1, value_group_size(x.shape[-1], G)))
            m_, M_ = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
            z = ((g - (M_ + m_) * 0.5) / ((M_ - m_) * 0.5 + 1e-8)).clamp(-1, 1)
            _cur[kind].setdefault(layer_idx, []).append(z.reshape(-1).cpu())
            return out
        cache._block = block
        ids = cal_ids[i * SEQ:(i + 1) * SEQ].to(IN_DEV)
        with torch.no_grad():
            for s in range(0, SEQ, 128):
                model(input_ids=ids[s:s + 128].unsqueeze(0), past_key_values=cache, use_cache=True)
        for kd in ("K", "V"):
            for li in range(NLAYERS):
                lay_z[kd][li].append(torch.cat(cur[kd][li]).numpy() if cur[kd].get(li) else np.zeros(0, np.float32))
        del cache

    captured, cal_seqs = {}, []

    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def rope(x, cos, sin):
        if cos.ndim == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return x * cos + rotate_half(x) * sin

    def hook(li):
        def pre(module, a, kwargs):
            hs = kwargs.get("hidden_states", a[0] if a else None)
            pe = kwargs.get("position_embeddings", a[1] if len(a) > 1 else None)
            b, L, _ = hs.shape
            q = module.q_proj(hs).view(b, L, N_Q, HEAD_DIM).transpose(1, 2)
            k = module.k_proj(hs).view(b, L, N_KV, HEAD_DIM).transpose(1, 2)
            v = module.v_proj(hs).view(b, L, N_KV, HEAD_DIM).transpose(1, 2)
            if pe is None:
                pos = kwargs.get("position_ids", torch.arange(L, device=hs.device).unsqueeze(0))
                pe = model.model.rotary_emb(hs, pos)
            captured[li] = (rope(q, *pe).detach().half().cpu(), rope(k, *pe).detach().half().cpu(),
                            v.detach().half().cpu())
        return pre

    hooks = [model.model.layers[li].self_attn.register_forward_pre_hook(hook(li), with_kwargs=True)
             for li in range(NLAYERS)]
    try:
        for si in range(n_seq):
            captured.clear()
            with torch.no_grad():
                model(input_ids=cal_ids[si * SEQ:(si + 1) * SEQ].unsqueeze(0).to(IN_DEV), use_cache=False)
            cal_seqs.append(dict(captured))
    finally:
        for h in hooks:
            h.remove()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    T_TAIL = min(G, SEQ // 2)
    nq = ((SEQ - ROUTE_R) // G) * G
    Gv = value_group_size(HEAD_DIM, G)
    qpos = torch.arange(SEQ - T_TAIL, SEQ, device=dev)[:, None]
    kpos = torch.arange(0, SEQ, device=dev)[None, :]
    cmask = torch.where(kpos <= qpos, 0.0, float("-inf"))[None, None]
    scale = 1.0 / math.sqrt(HEAD_DIM)

    def qz(z, cb):
        lv = torch.tensor(cb.levels, dtype=torch.float32, device=z.device)
        th = torch.tensor(cb.thr, dtype=torch.float32, device=z.device)
        return lv[torch.bucketize(z.contiguous(), th)]

    def quant_K(k, cb):
        out = k.clone()
        for s in range(0, nq, G):
            kb = k[:, :, s:s + G, :]
            B, H, T, D = kb.shape
            g = kb.permute(0, 1, 3, 2).reshape(-1, T)
            m_, M_ = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
            c, r = (M_ + m_) * 0.5, (M_ - m_) * 0.5 + 1e-8
            z = ((g - c) / r).clamp(-1, 1)
            out[:, :, s:s + G, :] = (c + r * qz(z, cb)).reshape(B, H, D, T).permute(0, 1, 3, 2)
        return out

    def quant_V(v, cb):
        out = v.clone()
        vb = v[:, :, :nq, :]
        g = vb.reshape(-1, Gv)
        m_, M_ = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
        c, r = (M_ + m_) * 0.5, (M_ - m_) * 0.5 + 1e-8
        z = ((g - c) / r).clamp(-1, 1)
        out[:, :, :nq, :] = (c + r * qz(z, cb)).reshape(vb.shape)
        return out

    def rep(x):
        if N_REP == 1:
            return x
        B, H, T, D = x.shape
        return x[:, :, None].expand(B, H, N_REP, T, D).reshape(B, H * N_REP, T, D)

    attn_cache = {}

    def attn_terms(si, li):
        if (si, li) in attn_cache:
            return attn_cache[(si, li)]
        q, k, v = (t.to(dev).float() for t in cal_seqs[si][li])
        q = q[:, :, -T_TAIL:, :]
        s_ref = torch.matmul(q, rep(k).transpose(-2, -1)) * scale
        valid = (cmask == 0.0).expand_as(s_ref)
        p_ref = torch.softmax(s_ref + cmask, dim=-1)
        out = {}
        for b in ("EP2", "AEP2"):
            s_k = torch.matmul(q, rep(quant_K(k, CB[b]["K"])).transpose(-2, -1)) * scale
            e_logit = float(((s_k - s_ref)[valid] ** 2).mean())
            e_out = float((torch.matmul(p_ref, rep(quant_V(v, CB[b]["V"]) - v)) ** 2).mean())
            out[b] = (e_logit, e_out)
        attn_cache[(si, li)] = out
        return out

    def stats_fn(li, role, idx):
        acc = {b: np.zeros(2) for b in ("EP2", "AEP2")}
        for si in idx:
            o = attn_terms(si, li)
            for b in acc:
                acc[b] += np.array(o[b])
        attn = {b: acc[b] / max(len(idx), 1) for b in acc}
        z = np.concatenate([lay_z[role][li][si] for si in idx]) if idx else np.zeros(0)
        elem = LayerRouter.elementwise_terms(z, {b: CB[b][role] for b in ("EP2", "AEP2")})
        return attn, elem

    router = LayerRouter({b: CB[b] for b in ("EP2", "AEP2")}, NLAYERS)
    info = router.fit(stats_fn, n_seq)
    ROUTE["K"], ROUTE["V"] = list(info["table"]["K"]), list(info["table"]["V"])
    info["details"] = {str(k): v for k, v in router.details.items()}
    return info


def to_markdown(res) -> str:
    L = [f"# 2-bit KV-cache codebook evaluation: {res['model']} ({res['dtype']})",
         "",
         f"- G = {res['G']}, {res['bits_per_element']:.2f} bits/element on the quantized part",
         ""]
    if res.get("codebooks"):
        L += ["## Calibrated codebooks", "", "| codebook | K levels | V levels |", "|---|---|---|"]
        for n, roles in res["codebooks"].items():
            f = lambda r: "[" + ", ".join(f"{x:.6f}" for x in roles[r]["levels"]) + "]"
            L.append(f"| {n} | {f('K')} | {f('V')} |")
        L.append("")
    if res.get("routing"):
        rt = res["routing"]
        L += ["## Layer routing", "", f"- K: {' '.join(rt['table']['K'])}", f"- V: {' '.join(rt['table']['V'])}",
              f"- stability: {json.dumps(rt['stability'])}", ""]
    pa = res.get("ppl") or {}
    if pa.get("rows"):
        L += ["## WikiText-2 test PPL", "", f"- FP16 PPL: {pa['fp16_ppl']:.4f}",
              f"- streaming chunk: {pa.get('chunk', 128)} tokens", "",
              "| R | method | PPL | dNLL vs FP16 |", "|---|---|---|---|"]
        for r in pa["rows"]:
            L.append(f"| {r['R']} | {r['method']} | {r['ppl']:.4f} | {r['dNLL']:.5f} |")
        L += ["", "### Paired bootstrap (dNLL, negative = better)", "", "| R | method | vs | dNLL | 95% CI |", "|---|---|---|---|---|"]
        for b in pa["bootstrap"]:
            L.append(f"| {b['R']} | {b['method']} | {b['ref']} | {b['diff']:.5f} | [{b['ci_low']:.5f}, {b['ci_high']:.5f}] |")
        L.append("")
    pb = res.get("longbench") or {}
    if pb.get("scores"):
        tasks = [t for t in pb["scores"] if t != "Avg"]
        off = pb.get("offset", 0)
        L += [f"## LongBench R={pb['R']}" + (f" (qualifying positions {off}..{off + pb['n'] - 1})" if off else ""), "", "| method | " + " | ".join(tasks + ["Avg"]) + " |",
              "|" + "---|" * (len(tasks) + 2)]
        for m in res["methods"]:
            L.append(f"| {m} | " + " | ".join(f"{pb['scores'].get(t, {}).get(m, float('nan')):.2f}"
                                               for t in tasks + ["Avg"]) + " |")
        L += ["", "### Paired bootstrap (score difference, positive = better)", "",
              "| task | method | vs | diff | 95% CI |", "|---|---|---|---|---|"]
        for b in pb["bootstrap"]:
            L.append(f"| {b['task']} | {b['method']} | {b['ref']} | {b['diff']:.2f} | [{b['ci_low']:.2f}, {b['ci_high']:.2f}] |")
    if res.get("errors"):
        L += ["", "## Errors", ""] + [f"- {e}" for e in res["errors"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
