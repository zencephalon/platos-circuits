# platos-circuits

Experiments testing whether reasoning directions, multi-step code execution state, and procedural coding fixes rotate and imprint cleanly across unrelated LLM families—with zero gradients and zero text supervision.

Built on the intersection of:
- **Language Models Can Rewrite Their Own Weights** (Fan et al., Nov 2026) — rank-1 hidden-state direction ablation and paired-test verification.
- **Plato's Imprint** (Vernij / Divergent Labs, Nov 2026) — multi-layer centered/whitened Orthogonal Procrustes alignment and sequential Woodbury null-space updates.

## Default Model Pair (Colab T4 / A100, Ungated)
- **3B T4 pair (verified results in [`results/`](results/)):** `Qwen/Qwen2.5-Coder-3B-Instruct` ($d = 2048$, 36 layers) $\to$ `unsloth/Llama-3.2-3B-Instruct` ($d = 3072$, 28 layers) in `float16`.
- **7B/8B A100/L4 pair (notebooks default):** `Qwen/Qwen2.5-Coder-7B-Instruct` ($d = 3584$, 28 layers) $\leftrightarrow$ `allenai/Llama-3.1-Tulu-3-8B` ($d = 4096$, 32 layers) in `bfloat16`.

Every script and notebook loads **one model at a time**, extracts states to disk, calls `lm.free()`, and then loads the partner model.

## Verified Results (`Qwen2.5-Coder-3B-Instruct` $\to$ `Llama-3.2-3B-Instruct`, Colab T4)

All numbers below come directly from the committed JSON logs in [`results/`](results/):

- **Phase 0 — Baseline & Attention-Sink Check** ([`results/phase0_summary.json`](results/phase0_summary.json)):
  - Prepending `"\n"` (`nl_bos`) lifted Qwen-Coder-3B effective rank from `PR = 1.5` (`aniso = 47.9`) to `PR = 65.9` (`aniso = 6.0`); mid-depth `CKA = 0.8490` with Llama-3.2-3B (`PR = 64.9`).
  - Unseen-relation CounterFact entity swaps (`n = 146`): **63.0%** unwhitened / **62.3%** whitened vs. **3.4%** shuffled (McNemar $p = 6.62 \times 10^{-24}$, `88/2`).
- **Phase 1 — Control-Flow & Bug-Detection Directions** ([`results/phase1_summary.json`](results/phase1_summary.json)):
  - Entity rotation $R_{\text{entity}}$ sits nearly orthogonal to procedural space (`83.7°` mean principal angle, `frobenius_cosine = 0.0003`) and gave noise-level cosine (`0.034`) on bug-detection directions.
  - Task-fitted $R_{\text{proc}}$ reached `CKA = 0.9883` and aligned Qwen's `bug_detect` direction with Llama's native direction at **0.73–0.948 cosine across all 18 layers** (peak **0.948** vs. `0.028` shuffled / `0.012` random), with causal rank-1 ablation shifting verdicts where $R_{\text{entity}}$ and shuffled did nothing.
- **Phase 2B — Dynamic Python Execution State Tracking** ([`results/phase2b_and_3_summary.json`](results/phase2b_and_3_summary.json)):
  - $R_{\text{code}}$ fitted on 3-variable straight-line traces `(a,b,c),(x,y,z),(u,v,w)` and evaluated on **disjoint held-out variable names** `(p,q,r),(m,n,k),(d,e,f)` (`CKA = 0.5752`, `85.0°` from $R_{\text{entity}}$).
  - Counterfactual dynamic state swap (`n = 48`): whitened $R_{\text{code}}$ hit **75.0%** unmasked / **72.9%** KV-masked vs. **12.5%** shuffled (+62.5 pp, McNemar $p = 6.94 \times 10^{-8}$, `32/2`; whitening added +18.8 pp over unwhitened `56.2%`).
  - Missed-execution rescue (`n = 174` programs Qwen solved and Llama missed): whitened $R_{\text{code}}$ lifted Llama from **0.0%** to **45.4%** `[37.9, 52.9]` vs. **9.8%** shuffled (+35.6 pp, McNemar $p = 6.42 \times 10^{-14}$, `69/7`).
- **Phase 3 — Permanent Woodbury Null-Space Imprinting** (`m = 80` missed programs, donor unplugged; [`results/phase2b_and_3_summary.json`](results/phase2b_and_3_summary.json)):

| Ablation | Exact (`n=80`, base `0.0%`) | Variable-Renamed (`n=80`, base `65.0%`) | Held-Out Preserve (`n=74`, base `100%`) |
|---|---:|---:|---:|
| **`mlp_single_lam25`** (`W_down`, $\lambda=25$) | **45.0%** `[33.8, 56.2]` | **50.0%** `[38.8, 61.2]` | **60.8%** `[50.0, 71.6]` |
| `mlp_single_lam5` (`W_down`, $\lambda=5$) | 42.5% `[31.2, 53.8]` | 47.5% | 56.8% |
| `both_single_lam5` (`W_down + W_o`, $\lambda=5$) | 38.8% `[28.8, 50.0]` | 43.8% | 44.6% |
| `attn_single_lam5` (`W_o` only, $\lambda=5$) | 35.0% `[25.0, 46.2]` | 7.5% | 18.9% |
| `mlp_multivar_lam25` (5-variant averaged keys) | 0.0% | 10.0% | 0.0% |
| `mlp_shuffled_lam25` (control, $\lambda=25$) | **10.0%** `[3.8, 17.5]` | 12.5% | 16.2% |

  - `mlp_single_lam25` beats shuffled at McNemar $p = 1.94 \times 10^{-6}$ (`32/4`) and matches online donor-plugged-in transfer (`45.4%`) with the donor completely unplugged. Editing `W_o` damages shared routing and drops preservation to `18.9%`.

## Experiment Ladder

| Notebook | Phase | Colab | Core Test |
|---|---|---|---|
| [`00_baseline_and_sink.ipynb`](notebooks/00_baseline_and_sink.ipynb) | **Phase 0** | [Open in Colab](https://colab.research.google.com/github/zencephalon/platos-circuits/blob/main/notebooks/00_baseline_and_sink.ipynb) | CounterFact `no_bos` vs `nl_bos` sink check, PR/CKA diagnostics, online entity swap baseline, and cached $R_{\text{entity}}$ maps |
| [`01_control_flow_rotation.ipynb`](notebooks/01_control_flow_rotation.ipynb) | **Phase 1 (Rung 1)** | [Open in Colab](https://colab.research.google.com/github/zencephalon/platos-circuits/blob/main/notebooks/01_control_flow_rotation.ipynb) | Cosine alignment & causal rank-1 weight ablation (`W - alpha u u^T W`) of rotated bug-detection and backtracking-pivot directions under $R_{\text{entity}}$ vs $R_{\text{proc}}$ vs random/shuffled controls |
| [`02_code_state_tracking.ipynb`](notebooks/02_code_state_tracking.ipynb) | **Phase 2 (Rung 2)** | [Open in Colab](https://colab.research.google.com/github/zencephalon/platos-circuits/blob/main/notebooks/02_code_state_tracking.ipynb) | Counterfactual multi-step Python execution state swaps (unmasked vs KV-masked), OOD operator/branch transfer (`R_entity` vs `R_code`), and missed-execution rescue |
| [`03_procedural_imprint.ipynb`](notebooks/03_procedural_imprint.ipynb) | **Phase 3 (Rung 3)** | [Open in Colab](https://colab.research.google.com/github/zencephalon/platos-circuits/blob/main/notebooks/03_procedural_imprint.ipynb) | Permanent Woodbury null-space imprinting (`W_down` vs `W_o` vs joint `W_down + W_o`), single-phrasing vs variable-renamed key averaging, and unrelated preservation |

## Local CPU Setup & Unit Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## Running on Google Colab

1. Push this repo to GitHub (or upload it to Google Drive).
2. Open any notebook in Colab with an **A100** runtime.
3. Run the first setup cell (installs `platos-circuits` and mounts Drive to cache extracted states and $R_{\text{entity}}$ maps across phases).
