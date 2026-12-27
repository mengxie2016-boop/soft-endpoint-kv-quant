#!/usr/bin/env python3
"""Generate four vector figures for the soft-endpoint KV-cache experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "mathtext.fontset": "dejavusans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Okabe-Ito palette.
BLACK = "#000000"
ORANGE = "#E69F00"
SKY = "#56B4E9"
GREEN = "#009E73"
YELLOW = "#F0E442"
BLUE = "#0072B2"
VERM = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#666666"

METHODS = ["KIVI-INT2", "EP2-MSE", "Soft82", "K76V92"]
COLORS = {"FP16": BLACK, "KIVI-INT2": VERM, "EP2-MSE": ORANGE,
          "Soft82": BLUE, "K76V92": GREEN, "Soft-Endpoint": BLUE}
MARKERS = {"FP16": "s", "KIVI-INT2": "o", "EP2-MSE": "^",
           "Soft82": "D", "K76V92": "v", "Soft-Endpoint": "D"}
NAMES = {"FP16": "FP16", "KIVI-INT2": "KIVI-INT", "EP2-MSE": "EP2-MSE",
         "Soft82": "Soft82", "K76V92": "K76/V92", "Soft-Endpoint": "Soft-Endpoint"}

# Previously reported Qwen2.5-7B-Instruct results, used only if the optional
# 7B recalibration run is absent.
QWEN7_PREV = {
    "FP16": (7.3309, 7.3309),
    "KIVI-INT2": (13.2620, 8.3554),
    "EP2-MSE": (12.9013, 8.1211),
    "Soft82": (9.9541, 8.0104),
    "K76V92": (10.2679, 8.0421),
}
QWEN7_LB_PREV = {"FP16": 67.73, "KIVI-INT2": 54.60, "EP2-MSE": 58.49, "K76V92": 59.04}


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.04,
                metadata={"Creator": "matplotlib", "Title": name[:-4]})
    plt.close(fig)
    print(path, flush=True)


def grid(ax):
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def fig1(out):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.65), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    # Qwen2.5-7B-Instruct key codebooks reported in the initial evaluation.
    books = [
        ("KIVI-INT", 1.0, 1/3, VERM),
        ("EP2-MSE", 1.0, 0.27, ORANGE),
        ("Soft88", 0.88, 0.289, PURPLE),
        ("Soft82", 0.82, 0.271, BLUE),
        ("Soft76", 0.76, 0.253, GREEN),
    ]
    for i, (name, e, c, col) in enumerate(books):
        y = len(books) - 1 - i
        ax.plot([-1, 1], [y, y], color="#CCCCCC", lw=0.8, zorder=1)
        ax.scatter([-e, -c, c, e], [y]*4, color=col, s=25, zorder=3,
                   edgecolors="black", linewidths=0.35)
        th = [-(e+c)/2, 0, (e+c)/2]
        ax.scatter(th, [y]*3, marker="|", color=GRAY, s=45, linewidths=0.8, zorder=2)
    ax.set_yticks(range(len(books)))
    ax.set_yticklabels([b[0] for b in books][::-1])
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.55, len(books)-0.45)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("Normalized value $u$")
    ax.set_title("(a) Reconstruction levels", loc="left")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    u = np.linspace(-1, 1, 401)
    for name, e, c, col in [books[0], books[1], books[3]]:
        lv = np.array([-e, -c, c, e])
        q = lv[np.searchsorted((lv[1:] + lv[:-1]) / 2, u, side="left")]
        ax.plot(u, q, color=col, label=name, lw=1.4)
    ax.plot([-1, 1], [-1, 1], ls=":", color=GRAY, lw=0.9, label="Identity")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("Normalized value $u$")
    ax.set_ylabel("Reconstructed value $Q(u)$")
    ax.set_title("(b) Quantizer response", loc="left")
    grid(ax)

    ax = axes[2]
    for alpha, col in zip([0, 1, 3, 5, 8], [BLACK, SKY, BLUE, PURPLE, VERM]):
        ax.plot(u, 1 + alpha*np.abs(u)**2, color=col, label=rf"$\alpha={alpha}$")
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 9.5)
    ax.set_xticks([-1, 0, 1])
    ax.set_xlabel("Normalized value $u$")
    ax.set_ylabel(r"$w(u)=1+\alpha |u|^2$")
    ax.set_title("(c) Tail weighting", loc="left")
    grid(ax)
    ax.legend(loc="upper center", ncol=2, fontsize=6.8, handlelength=1.3,
              columnspacing=0.7, borderaxespad=0.1)

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], color=col, lw=1.6, marker="o", markersize=4.5,
               markeredgecolor="black", markeredgewidth=0.35, label=name)
        for name, _e, _c, col in books
    ] + [
        Line2D([0], [0], color=GRAY, lw=1.0, ls=":", label="Identity")
    ]
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=6,
               columnspacing=0.9, handlelength=1.5)
    save(fig, out, "fig1_codebook_geometry.pdf")


def load_results(folder, allow_smoke=False):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Missing input directory: {folder}")
    rows = []
    files = sorted(set(list(folder.rglob("results.json")) + list(folder.rglob("*_results.json"))))
    if not files:
        raise FileNotFoundError(f"No results.json found under {folder}")
    for p in files:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("config", {}).get("smoke") and not allow_smoke:
            raise ValueError(f"Smoke-test data rejected: {p}")
        if d.get("status") != "complete":
            print(f"Warning: {p} has status {d.get('status')}; incomplete rows are ignored.", flush=True)
        for r in d.get("rows", []):
            if r.get("complete", True):
                rows.append(r)
        # Recover reused evaluations from raw records. Some exported row lists
        # omit aliases, although the underlying jobs and alias records are saved.
        jobs = d.get("jobs", {})
        for name, data in d.get("records", {}).items():
            if "/alias/" not in name:
                continue
            job = jobs.get(data["job"])
            if not job or not job.get("complete"):
                continue
            row = {k: v for k, v in data["meta"].items() if k != "codebooks"}
            vals = [job["items"][str(i)]["nll"] for i in range(job["n"])]
            nll = float(np.mean(vals))
            row.update(n=len(vals), expected=job["n"], complete=True, reused=True,
                       nll=nll, ppl=float(np.exp(nll)))
            rows.append(row)
    return rows


def find(rows, required=True, **kw):
    hits = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    if not hits:
        if required:
            raise KeyError(f"Missing result: {kw}")
        return None
    return hits[0]


def ppl(rows, model, experiment, method, R=128, required=True, **kw):
    q = dict(kind="ppl", model=model, experiment=experiment, method=method, **kw)
    if method != "FP16":
        q["R"] = R
    r = find(rows, required=required, **q)
    return None if r is None else float(r["ppl"])


Q3 = "Qwen/Qwen2.5-3B-Instruct"
Q7 = "Qwen/Qwen2.5-7B-Instruct"
LL = "unsloth/Llama-3.2-3B-Instruct"
MN = "mistralai/Ministral-3-3B-Instruct-2512-BF16"


def ablation_label(e, a):
    if e == 1.0 and a == 0:
        return "EP2-MSE"
    return f"Soft_e{e:g}_a{a:g}"


def fig2(rows, out):
    alphas = [0, 1, 3, 5, 8]
    ends = [1.0, 0.82]
    fp = ppl(rows, Q3, "exp2", "FP16")
    def val(method, R, role="KV"):
        return ppl(rows, Q3, "exp2", method, R, role=role)

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.25), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("oi", ["#FFFFFF", SKY, BLUE])
    mats = {}
    for R in (0, 128):
        mats[R] = np.array([[val(ablation_label(e, a), R) for a in alphas] for e in ends])

    for ax, R, letter in [(axes[0, 0], 0, "a"), (axes[0, 1], 128, "b")]:
        m = mats[R]
        # Normalize each protocol separately; annotate with exact perplexities.
        lo, hi = float(m.min()), float(m.max())
        norm = (m-lo)/(hi-lo) if hi > lo else np.zeros_like(m)
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i,j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i,j] > 0.62 else "black")
        ax.set_xticks(range(len(alphas)), [str(a) for a in alphas])
        ax.set_yticks([0, 1], [r"$e=1$", r"$e=0.82$"])
        ax.set_xlabel(r"Tail weight $\alpha$")
        ax.set_title(f"({letter}) Perplexity, $R={R}$", loc="left")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)

    ax = axes[1, 0]
    points = []
    for e, col, marker in [(1.0, ORANGE, "^"), (0.82, BLUE, "o")]:
        for a in alphas:
            label = ablation_label(e, a)
            x = np.log(val(label, 0)/fp)
            y = np.log(val(label, 128)/fp)
            points.append((x, y, label))
        xs = [np.log(val(ablation_label(e, a), 0)/fp) for a in alphas]
        ys = [np.log(val(ablation_label(e, a), 128)/fp) for a in alphas]
        ax.scatter(xs, ys, color=col, marker=marker, s=28, zorder=3,
                   label=rf"$e={e:g}$", edgecolors="black", linewidths=0.3)
    kx = np.log(val("KIVI-INT2", 0)/fp)
    ky = np.log(val("KIVI-INT2", 128)/fp)
    points.append((kx, ky, "KIVI-INT2"))
    ax.scatter([kx], [ky], color=VERM, marker="X", s=38, zorder=3, label="KIVI-INT")
    front = []
    for p in sorted(set((p[0], p[1]) for p in points)):
        if not front or p[1] < front[-1][1]:
            front.append(p)
    ax.plot([p[0] for p in front], [p[1] for p in front], color=GRAY,
            ls="--", lw=1, zorder=2, label="Pareto frontier")
    ax.set_xlabel(r"Excess NLL at $R=0$")
    ax.set_ylabel(r"Excess NLL at $R=128$")
    ax.set_title("(c) Residual-window trade-off", loc="left")
    ax.margins(x=0.12, y=0.15)
    grid(ax)
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)

    ax = axes[1, 1]
    labels = ["KIVI-INT2", "EP2-MSE", "Soft_e1_a3", "Soft_e0.82_a0", "Soft_e0.82_a3"]
    short = ["KIVI", "EP2", "Tail\nonly", "Shrink\nonly", "Both"]
    x = np.arange(len(labels))
    width = 0.19
    series = [("K", 0, BLUE, None), ("V", 0, GREEN, None),
              ("K", 128, BLUE, "///"), ("V", 128, GREEN, "///")]
    for j, (role, R, col, hatch) in enumerate(series):
        ys = [np.log(val(l, R, role)/fp) for l in labels]
        ax.bar(x+(j-1.5)*width, ys, width, color=col if R == 0 else "white",
               edgecolor=col, hatch=hatch, linewidth=0.9, zorder=3,
               label=f"{role}-only, $R={R}$")
    ax.set_xticks(x, short)
    ax.set_ylabel("Excess NLL over FP16")
    ax.set_title("(d) Key-only and value-only", loc="left")
    ax.axhline(0, color=BLACK, lw=0.6)
    heights = [patch.get_height() for patch in ax.patches]
    lo, hi = min(0.0, min(heights)), max(0.0, max(heights))
    span = max(hi-lo, 1e-12)
    ax.set_ylim(lo-0.06*span if lo < 0 else 0, hi+0.10*span)
    grid(ax)
    handles, labs = ax.get_legend_handles_labels()
    fig.legend(handles, labs, loc="outside lower center", ncol=4)
    save(fig, out, "fig2_orthogonal_ablation.pdf")


def model_ppl(rows, model, method, R):
    if model == LL:
        return ppl(rows, LL, "exp3", method, R)
    if model == MN:
        if method == "FP16":
            return ppl(rows, MN, "third_family", "FP16", 128, eval_domain="wiki")
        if method == "KIVI-INT2":
            return ppl(rows, MN, "third_family", "KIVI-INT2", R, eval_domain="wiki")
        return ppl(rows, MN, "third_family", method, R, eval_domain="wiki", calibration="wiki")
    if model == Q3:
        return ppl(rows, Q3, "exp1", method, R,
                   **({} if method in ("FP16", "KIVI-INT2") else {"calibration": "wiki"}))
    if model == Q7:
        v = ppl(rows, Q7, "exp1", method, R, required=False,
                **({} if method in ("FP16", "KIVI-INT2") else {"calibration": "wiki"}))
        if v is not None:
            return v
        return QWEN7_PREV[method][0 if R == 0 else 1]
    raise KeyError(model)


def gen(rows, experiment, method, R):
    return find(rows, kind="generation_summary", experiment=experiment, method=method, R=R)


def fig3(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.9), layout="constrained")
    models = [(Q7, "Qwen\n7B"), (Q3, "Qwen\n3B"), (LL, "Llama\n3B"), (MN, "Minis.\n3B")]
    allm = ["FP16"] + METHODS

    for ax, R, title in [(axes[0, 0], 0, "(a) WikiText-2, $R=0$"),
                         (axes[0, 1], 128, "(b) WikiText-2, $R=128$")]:
        x = np.arange(len(models))
        w = 0.16
        for j, m in enumerate(allm):
            ys = [model_ppl(rows, model, m, R) for model, _ in models]
            ax.bar(x+(j-2)*w, ys, w, color=COLORS[m], zorder=3)
        ax.set_xticks(x, [n for _, n in models], fontsize=7.0)
        ax.set_ylabel("Perplexity")
        ax.set_title(title, loc="left")
        grid(ax)

    ax = axes[0, 2]
    groups = ["Qwen 7B\nprevious", "Llama\n$R=128$", "Llama\n$R=0$"]
    x = np.arange(3)
    w = 0.16
    for j, m in enumerate(allm):
        lb_r0 = 67.0972 if m == "FP16" else gen(rows, "longbench", m, 0)["score"]
        vals = [
            QWEN7_LB_PREV.get(m, np.nan),
            gen(rows, "longbench", m, 128)["score"],
            lb_r0,
        ]
        ax.bar(x+(j-2)*w, vals, w, color=COLORS[m], zorder=3)
    ax.set_xticks(x, groups, fontsize=6.8)
    ax.set_ylabel("Macro-average score")
    ax.set_ylim(0, 100)
    ax.set_title("(c) LongBench", loc="left")
    grid(ax)

    ax = axes[1, 0]
    for m in METHODS:
        for R, ls in [(0, "-"), (128, "--")]:
            r = gen(rows, "drift", m, R)
            ys = [r[f"free_kl_bin{i}"] for i in range(1, 5)]
            ax.plot([1, 2, 3, 4], ys, color=COLORS[m], ls=ls,
                    marker=MARKERS[m], markersize=3)
    ax.set_xticks([1, 2, 3, 4], ["1–32", "33–64", "65–96", "97–128"], fontsize=6.8)
    ax.set_xlabel("Generated token interval")
    ax.set_ylabel(r"KL$(p_{\mathrm{FP16}}\,\|\,p_{\mathrm{quant}})$")
    ax.set_title("(d) Llama-3.2 free generation", loc="left")
    ax.set_ylim(bottom=0)
    grid(ax)

    ax = axes[1, 1]
    transfer = []
    for model, short in [(Q3, "Q3B"), (LL, "L3B"), (MN, "M3B")]:
        for R in (0, 128):
            if model == Q3:
                a = ppl(rows, Q3, "exp1", "Soft82", R, calibration="wiki")
                b = ppl(rows, Q3, "exp1", "Soft82", R, calibration="c4")
            elif model == LL:
                a = ppl(rows, LL, "exp3", "Soft82", R, calibration="wiki")
                b = ppl(rows, LL, "exp3_c4", "Soft82", R, calibration="c4")
            else:
                a = ppl(rows, MN, "third_family", "Soft82", R, eval_domain="wiki", calibration="wiki")
                b = ppl(rows, MN, "third_family_c4_cal", "Soft82", R, eval_domain="wiki", calibration="c4")
            transfer.append((f"{short}\n{R}", a, b))
    x = np.arange(len(transfer))
    ax.bar(x-0.18, [t[1] for t in transfer], 0.36, color=BLUE, label="WikiText-2", zorder=3)
    ax.bar(x+0.18, [t[2] for t in transfer], 0.36, color=PURPLE, label="C4", zorder=3)
    ax.set_xticks(x, [t[0] for t in transfer], fontsize=6.8)
    ax.set_xlabel("Model and residual window $R$")
    ax.set_ylabel("Soft82 perplexity")
    ax.set_title("(e) Calibration transfer", loc="left")
    ax.legend(fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1, columnspacing=0.7)
    ax.set_ylim(0, max(max(t[1], t[2]) for t in transfer)*1.25)
    grid(ax)

    ax = axes[1, 2]
    tasks = [("needle", 128, "NIAH\n128"), ("gsm8k", 128, "GSM\n128"),
             ("needle", 0, "NIAH\n0"), ("gsm8k", 0, "GSM\n0")]
    x = np.arange(len(tasks))
    w = 0.16
    for j, m in enumerate(allm):
        ys = [100*gen(rows, t, m, R)["score"] for t, R, _ in tasks]
        ax.bar(x+(j-2)*w, ys, w, color=COLORS[m], zorder=3)
    ax.set_xticks(x, [t[2] for t in tasks], fontsize=7)
    ax.set_xlabel("Task and residual window $R$")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(f) Llama-3.2 generation", loc="left")
    grid(ax)

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=COLORS[m], label=NAMES[m]) for m in allm]
    handles += [Line2D([0], [0], color=GRAY, ls="-", label=r"(d) $R=0$"),
                Line2D([0], [0], color=GRAY, ls="--", label=r"(d) $R=128$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    save(fig, out, "fig3_cross_family_eval.pdf")


def fig4(rows, out):
    bench = [r for r in rows if r.get("kind") == "benchmark"]
    if not bench:
        raise KeyError("Missing packed-memory benchmark results")
    contexts = sorted(set(int(r["context"]) for r in bench))
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8), layout="constrained")

    def series(method, R, field):
        vals = []
        for t in contexts:
            r = find(bench, method=method, R=R, context=t)
            vals.append(float(r[field]))
        return np.array(vals)

    x = np.arange(len(contexts))
    ticks = [f"{t//1024}K" if t >= 1024 else str(t) for t in contexts]
    specs = [
        ("FP16", 128, "-", "FP16"),
        ("KIVI-INT2", 0, "-", "KIVI-INT, $R=0$"),
        ("KIVI-INT2", 128, "--", "KIVI-INT, $R=128$"),
        ("Soft-Endpoint", 0, "-", "Soft-Endpoint, $R=0$"),
        ("Soft-Endpoint", 128, "--", "Soft-Endpoint, $R=128$"),
    ]
    for method, R, ls, label in specs:
        common = dict(color=COLORS[method], ls=ls, marker=MARKERS[method], label=label,
                      markerfacecolor="white" if method == "KIVI-INT2" else COLORS[method])
        axes[0, 0].plot(x, series(method, R, "storage_mib"), **common)
        axes[0, 1].plot(x, series(method, R, "effective_bits"), **common)
        if method != "FP16":
            axes[1, 0].plot(x, series(method, R, "unpack_ms"), **common)
            axes[1, 1].plot(x, series(method, R, "attention_overhead_vs_fp16_ms"), **common)

    titles = [
        ("(a) Persistent KV-cache storage", "Storage (MiB)"),
        ("(b) Effective bit rate", "Bits per element"),
        ("(c) Full-cache unpacking", "Latency per step (ms)"),
        ("(d) Attention overhead over FP16", "Latency difference (ms)"),
    ]
    for ax, (title, ylabel) in zip(axes.flat, titles):
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Context length (tokens)")
        ax.set_xticks(x, ticks)
        grid(ax)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set_ylim(bottom=0)
    axes[1, 1].axhline(0, color=BLACK, lw=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    save(fig, out, "fig4_packed_memory_latency.pdf")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT/"results")
    p.add_argument("--output", type=Path, default=ROOT/"figures")
    p.add_argument("--fig1-only", action="store_true")
    p.add_argument("--allow-smoke", action="store_true", help="Allow synthetic smoke-test inputs")
    args = p.parse_args()
    fig1(args.output)
    if args.fig1_only:
        return
    rows = load_results(args.input, allow_smoke=args.allow_smoke)
    fig2(rows, args.output)
    fig3(rows, args.output)
    fig4(rows, args.output)


if __name__ == "__main__":
    main()
