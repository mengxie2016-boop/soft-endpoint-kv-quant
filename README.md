# Soft-Endpoint and Tail-Weighted 2-Bit KV-Cache Quantization

Code for calibrating and evaluating a family of 2-bit scalar codebooks for key-value (KV)
caches in the KIVI layout (per-channel keys, per-token values, group size `G = 128`,
2.25 bits/element on the quantized part). Every codebook is applied to the same per-group
min-max normalization to `[-1, 1]`, so all methods share one storage layout and bit budget.

## Codebook family (`src/codebooks.py`)

| name | levels | calibration |
|---|---|---|
| `KIVI-INT` | `{-1, -1/3, 1/3, 1}` | none (uniform) |
| `EP2-MSE` | `{-1, -c, c, 1}` | `c` minimizes unweighted z-MSE (grid 0.05..0.95) |
| `LloydMax-Asym` | 4 free levels | unconstrained Lloyd-Max, unweighted z-MSE |
| `AEP2` | 4 free levels | tail-weighted Lloyd-Max, `w(u) = 1 + alpha |u|^2`, `alpha = 3` |
| `SoftEndpoint` | `{-e, -c, c, e}` or `{-e-, -c-, c+, e+}` | `e` fixed, inner levels minimize the tail-weighted objective |
| `LayerRouter` | per layer `EP2` or `AEP2` | layer-wise objective at `R = 128`, 1 bit per K/V per layer, 70/30 stability check |

Keys and values are calibrated separately on held-out WikiText-2 training text.

## Screening candidates

| id | K codebook | V codebook |
|---|---|---|
| `C0_EP2` | EP2 | EP2 |
| `C1_AEP2` | AEP2 | AEP2 |
| `C2_AEP2K_EP2V` | AEP2 | EP2 |
| `C3_EP2K_AEP2V` | EP2 | AEP2 |
| `C4_Soft82` | SoftEndpoint e=0.82 | SoftEndpoint e=0.82 |
| `C5_Soft88` | SoftEndpoint e=0.88 | SoftEndpoint e=0.88 |
| `C6_K76_V92` | SoftEndpoint e=0.76 | SoftEndpoint e=0.92 |
| `C7_LayerRouted` | routed {EP2, AEP2} | routed {EP2, AEP2} |

## Confirmation-run candidates (local neighborhood of `C6`)

| id | K codebook | V codebook |
|---|---|---|
| `R3_K72_V92` | SoftEndpoint e=0.72 | SoftEndpoint e=0.92 |
| `R3_K80_V92` | SoftEndpoint e=0.80 | SoftEndpoint e=0.92 |
| `R3_K76_V88` | SoftEndpoint e=0.76 | SoftEndpoint e=0.88 |
| `R3_K76_V96` | SoftEndpoint e=0.76 | SoftEndpoint e=0.96 |

## Layout

```
src/codebooks.py   codebook family and layer router (NumPy)
src/kv_quant.py    group quantizer (NumPy) and streaming transformers cache (torch)
src/longbench.py   LongBench prompts (LCC raw, QA with chat template) and official scoring
src/metrics.py     paired bootstrap
scripts/run_eval.py  CLI: calibration, WikiText-2 PPL (R=128, R=0), LongBench, bootstrap CIs
tests/             unit tests (NumPy only)
configs/           command-line configurations of the confirmation run (Run 3)
results_reference/ saved Run 2 and Run 3 results used by the tests
experiments/       ablation, cross-family experiments, and figure generation
results/           saved ablation and cross-family results
```

## Usage

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v

python scripts/run_eval.py --model Qwen/Qwen2.5-7B-Instruct \
    --methods FP16,KIVI-INT,EP2-MSE,LloydMax-Asym,AEP2-Both,C2_AEP2K_EP2V,C3_EP2K_AEP2V,C4_Soft82,C5_Soft88,C6_K76_V92,C7_LayerRouted \
    --parts calib,ppl,longbench --out results/eval
```

Outputs: `results/eval.json` and `results/eval.md`.

Method presets for `--methods`: `run2` selects `FP16` plus the Run 2 candidates `C0_EP2`,
`C1_AEP2`, `C2_AEP2K_EP2V`, `C3_EP2K_AEP2V`, `C4_Soft82`, `C5_Soft88`, `C6_K76_V92` and
`C7_LayerRouted`; `run2-candidates` selects `C0`--`C7` without `FP16`; `screening` selects `FP16`
and the screening baselines. Presets can be mixed with method names.

Confirmation-run presets: `run3-neighborhood` (`C6` and its four neighbors), `run3-residual`
(`KIVI-INT`, `EP2-MSE`, `AEP2-Both`, `C4`, `C5`, `C6`), `run3-longbench` (`FP16`, `KIVI-INT`,
`EP2-MSE`, `C5`, `C6`) and `run3-3b` (`FP16`, `KIVI-INT`, `EP2-MSE`, `LloydMax-Asym`, `AEP2-Both`,
`C4`, `C5`, `C6`). `--ppl-chunk 32` streams WikiText-2 in 32-token chunks, which is needed to
distinguish residual windows `R = 32` and `R = 64` from `R = 128`; perplexities from 32-token and
128-token chunks are not directly comparable, especially at `R = 0`. `--lb-offset K` skips the first
`K` qualifying LongBench examples per task, so `--lb-offset 40 --lb-n 60` evaluates qualifying
positions 40..99. LongBench output also contains pooled paired bootstrap comparisons over all tasks
(`ALL(pooled)`). `src/kv_quant.py: kv_cache_storage` computes the theoretical packed KV-cache
storage of the KIVI layout; the evaluation cache itself stores dequantized FP16 tensors.
`configs/run3_confirmation.json` lists the settings of each confirmation-run part.

`tests/test_run3_confirmation.py` checks the saved confirmation-run results (parity with the earlier
runs, soft-endpoint codebook structure for the 7B and 3B models, neighborhood and residual-window
results, LongBench splits and pooled comparisons, storage accounting, 3B comparisons) and the new
CLI presets and options.

`tests/test_run2_reproduction.py` checks that the soft-endpoint fitting (tail-weighted objective on
the calibration samples, separate K/V fits, coarse grid step 0.005 and refinement step 0.001) gives
the same inner levels as the Run 2 script on synthetic samples, that the fitted value is the minimum
on the refined grid, and that the C7 routing objective reproduces the saved Run 2 layer decisions
from the saved per-layer terms. The Run 2 calibration samples were not saved, so the calibrated
Run 2 codebooks themselves cannot be refitted from files.

Evaluation protocol: WikiText-2 train, 4 x 2048 tokens for calibration; WikiText-2 test,
32 x 2048 tokens, residual windows `R = 128` and `R = 0`; LongBench `lcc`, `triviaqa`,
`hotpotqa`, 40 examples per task at `R = 128`, maximum input 4096 tokens (middle truncation),
examples with fewer than 1024 prompt tokens skipped. LCC uses the raw prompt; the QA tasks use
the Instruct chat template with the system instruction "Answer the question concisely with only
the short answer."

## Ablation and cross-family experiments

The standalone experiments in `experiments/` evaluate residual windows `R = 0` and `R = 128`.
Run the following commands from the repository root.

| experiment | models | evaluation |
|---|---|---|
| `experiments/exp1_ablation_recal_bench.py` | `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` | Validation-based recalibration on WikiText-2 and C4, orthogonal ablation of endpoint shrinkage and tail weighting, and a packed-cache benchmark on NVIDIA T4 |
| `experiments/exp2_cross_family_gen.py` | `Llama-3.2-3B-Instruct` (`unsloth/Llama-3.2-3B-Instruct`) | WikiText-2 and C4 perplexity, LongBench, needle retrieval, GSM8K, and autoregressive generation drift relative to FP16 |
| `experiments/colab_exp3_third_family.ipynb` | Ministral-3-3B-Instruct-2512 (`mistralai/Ministral-3-3B-Instruct-2512-BF16`) | Perplexity, cross-domain calibration between WikiText-2 and C4, LongBench, and autoregressive generation drift |

The first two scripts were run on Kaggle with GPU T4 x2 and Internet enabled. The 7B phase
requires two GPUs and starts when at least 25 minutes of the default 110-minute budget remain;
`--skip-7b` omits it. Results are saved incrementally, and rerunning with the same output
directory resumes from saved checkpoints.

```bash
python experiments/exp1_ablation_recal_bench.py --out results/rerun_exp1
python experiments/exp2_cross_family_gen.py --out results/rerun_exp2
```

For the third experiment, open `experiments/colab_exp3_third_family.ipynb` in Google Colab,
select a T4 GPU runtime, and run all cells. The notebook installs its dependencies and saves
`/content/exp3_third_family_results.json`; set `AUTO_DOWNLOAD = True` in the last cell to download it.

### T4 packed-cache benchmark

The benchmark in `exp1_ablation_recal_bench.py` compares FP16, KIVI-INT2, and Soft-Endpoint
on a synthetic cache with the Qwen2.5-3B KV-cache dimensions, at context lengths 2048, 4096,
8192, and 16384. It measures actual packed storage, peak memory, packing time, unpacking time,
and attention-step latency. Soft-Endpoint and KIVI-INT2 use the same storage layout:
2.25 bits/element and 7.11x compression relative to FP16 at `R = 0`.
The benchmark uses eager PyTorch rather than a fused kernel. Accuracy experiments use
simulated quantization; only this benchmark stores actual packed uint8 codes.

### Saved results and figures

- `results/exp1/results.json`, `results/exp1/results.csv`
- `results/exp2/results.json`, `results/exp2/results.csv`
- `results/exp3/exp3_third_family_results.json`

The JSON files retain the per-item measurements and calibration records. The saved exp1
`rows` list and CSV omit 16 reused evaluations of identical codebooks; these remain in
`records` and `jobs`, and the figure script reconstructs them automatically.

```bash
pip install matplotlib
python experiments/make_figures.py --input results --output figures
```

This writes four vector PDFs to `figures/`: codebook geometry, orthogonal ablation,
cross-family evaluation, and packed memory and latency. `--fig1-only` generates only the
codebook geometry figure.

## License

MIT
