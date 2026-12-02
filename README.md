# platos-circuits

Experiments testing whether reasoning directions, multi-step code execution state, and procedural coding fixes rotate and imprint cleanly across unrelated LLM families—with zero gradients and zero text supervision.

Built on the intersection of:
- **Language Models Can Rewrite Their Own Weights** (Fan et al., Nov 2026) — rank-1 hidden-state direction ablation and paired-test verification.
- **Plato's Imprint** (Vernij / Divergent Labs, Nov 2026) — multi-layer centered/whitened Orthogonal Procrustes alignment and sequential Woodbury null-space updates.

## Default Model Pair (Colab A100, Ungated)
- **Model A (Donor):** `Qwen/Qwen2.5-Coder-7B-Instruct` ($d = 3584$, 28 layers)
- **Model B (Recipient):** `allenai/Llama-3.1-Tulu-3-8B` ($d = 4096$, 32 layers)

Every notebook loads **one model at a time** in `bfloat16` (~15–16 GB VRAM), extracts states to disk/Drive, calls `lm.free()`, and then loads the partner model—running fast on Colab A100 (40GB/80GB) and fitting even on L4 (24GB).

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
