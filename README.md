# platos-circuits

Experiments testing whether reasoning directions, multi-step code execution state, and procedural coding fixes rotate and imprint cleanly across unrelated LLM families—with zero gradients and zero text supervision.

Built on the intersection of:
- **Language Models Can Rewrite Their Own Weights** (Fan et al., Nov 2026) — rank-1 hidden-state direction ablation and paired-test verification.
- **Plato's Imprint** (Vernij / Divergent Labs, Nov 2026) — multi-layer centered/whitened Orthogonal Procrustes alignment and sequential Woodbury null-space updates.

## Default Model Pair (Colab T4 / A100, Ungated)
- **3B T4 pair (verified results in [`results/`](results/)):** `Qwen/Qwen2.5-Coder-3B-Instruct` ($d = 2048$, 36 layers) $\to$ `unsloth/Llama-3.2-3B-Instruct` ($d = 3072$, 28 layers) in `float16`.
- **7B/8B A100/L4 pair (notebooks default):** `Qwen/Qwen2.5-Coder-7B-Instruct` ($d = 3584$, 28 layers) $\leftrightarrow$ `allenai/Llama-3.1-Tulu-3-8B` ($d = 4096$, 32 layers) in `bfloat16`.

Every script and notebook loads **one model at a time**, extracts states to disk, calls `lm.free()`, and then loads the partner model.

## Verified Results Across Scale (`3B` $\to$ `7B/8B` $\to$ `14B/13B`)

All numbers below come directly from the committed JSON logs in [`results/`](results/):
- **3B (Colab T4, `fp16`):** `Qwen/Qwen2.5-Coder-3B-Instruct` $\to$ `unsloth/Llama-3.2-3B-Instruct` ([`phase0_summary.json`](results/phase0_summary.json), [`phase1_summary.json`](results/phase1_summary.json), [`phase2b_and_3_summary.json`](results/phase2b_and_3_summary.json))
- **7B $\to$ 8B (RunPod A100 80GB, `bf16`):** `Qwen/Qwen2.5-Coder-7B-Instruct` $\to$ `allenai/Llama-3.1-Tulu-3-8B` ([`scale_7b_8b_summary.json`](results/scale_7b_8b_summary.json))
- **14B $\to$ 13B (RunPod A100 80GB, `bf16`):** `Qwen/Qwen2.5-Coder-14B-Instruct` $\to$ `allenai/OLMo-2-1124-13B-Instruct` ([`scale_14b_13b_summary.json`](results/scale_14b_13b_summary.json))

### Cross-Scale Summary

| Metric | 3B (`Qwen3B` $\to$ `Llama3.2-3B`) | 7B $\to$ 8B (`Qwen7B` $\to$ `Tulu3-8B`) | 14B $\to$ 13B (`Qwen14B` $\to$ `OLMo2-13B`) |
|---|---:|---:|---:|
| Recipient effective rank (`PR`) | `64.9` | `85.2` | **`99.8`** |
| **P0** CounterFact swap (`wh` vs `shuf`) | `62.3%` vs `3.4%` | `75.5%` vs `4.3%` | **`78.1%`** vs `2.7%` |
| **P1** Angle $R_{\text{entity}} \leftrightarrow R_{\text{proc}}$ | `83.7°` | `85.0°` | `86.0°` |
| **P1** `bug_detect` peak cos (`ent` / `proc`) | `0.034` / **`0.948`** | `0.027` / **`0.984`** | `0.029` / **`0.976`** |
| **P2A** Linear code `CKA` | `0.575` | `0.624` | **`0.697`** |
| **P2A** Linear CF swap (`wh_masked` vs `shuf`) | `72.9%` vs `12.5%` | `57.5%` vs `16.8%` | **`81.6%`** vs `14.6%` ($p{=}6.1{\times}10^{-20}$) |
| **P2A** Linear online rescue (`wh` vs `shuf`) | `45.4%` vs `9.8%` | `20.8%` vs `5.6%` | **`63.7%`** vs `14.2%` |
| **P2B** `if/else` branch rescue (best vs `shuf`) | floor (~10%) | `24.2%` vs `7.0%` (`R_branch`) | **`24.9%`** vs `3.5%` (`R_code` zero-shot!) |
| **P3A** Permanent `W_down` exact (`vs shuf`) | `45.0%` vs `10.0%` | `23.3%` vs `8.3%` (`W_o`: **`36.7%`**) | **`55.0%`** vs `8.3%` ($p{=}1.9{\times}10^{-6}$) |
| **P3A** Same-domain code preserve (`pres_code`) | `60.8%` | `70.8%` | **`82.5%`** |
| **P3A** General CounterFact preserve (`pres_cf`) | — | **`99.2%`** | **`99.2%`** |
| **P3A** Stacked multi-variant exact / `pres_cf` | blew up (`fp16` avg) | `23.3%` / `96.7%` | **`53.3%`** / **`98.3%`** ($p{=}3.5{\times}10^{-6}$) |

### Key Findings

1. **Subspace-local rotations hold across all three scales and families:** $R_{\text{entity}}$ sits `84°–87°` from $R_{\text{proc}}$ and $R_{\text{code}}$, failing on code/control-flow (`0.0%` transfer, `~0.03` cosine), while task-fitted whitened Procrustes aligns bug-detection vectors at `0.948–0.984` cosine and flips dynamic variable state on unseen variable names up to **81.6%**. Even within code, straight-line arithmetic sits `62°–66°` from conditional `if/else` branching.
2. **Recipient scale cleanly lifts both procedural imprinting and same-domain preservation:** As recipient capacity scales `3B -> 8B -> 13B`, same-domain code preservation rises monotonically (`60.8% -> 70.8% -> 82.5%`) while unrelated CounterFact knowledge stays at **97.5%–100.0%** across every ablation. At `14B -> 13B`, permanent `W_down` imprinting reaches **55.0%** exact (vs `8.3%` shuffled, $p = 1.94 \times 10^{-6}$) with the donor completely unplugged.
3. **`W_down` vs. `W_o`:** MLP `W_down` leads on preservation and renamed robustness across all three pairs (`80.8%` vs `67.5%` `pres_code` at 13B), though at `7B -> 8B` attention `W_o` (`attn_lam25`) beat `W_down` on exact imprinting (`36.7%` vs `23.3%`, $p = 7.63 \times 10^{-5}$) while preserving `95.0%` of CounterFact facts.
4. **Open boundaries:** Permanent Woodbury on conditional `if/else` branches stays modest (`16.7–21.7%` vs `6.7–10.0%` shuffled, $p = 0.11–0.34$), and stacking 3 `(key_variant, target_variant)` pairs fixes the 3B numerical blowup (`53.3%` exact at 13B) without yet improving held-out variable-renaming generalization over single-phrasing edits.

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
