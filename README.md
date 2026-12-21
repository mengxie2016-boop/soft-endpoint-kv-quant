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

## License

MIT
