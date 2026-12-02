"""Headless Phase 0 runner for Colab A100: CounterFact sink ablation, PR/CKA, and R_entity cache."""

from __future__ import annotations

import json
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from platos_circuits.datasets import UNSEEN_CF_RELS, load_counterfact
from platos_circuits.geometry import (
    WhitenedProcrustesMap,
    linear_cka,
    paired_layers,
    representation_diagnostics,
    save_map_bank,
)
from platos_circuits.lm import LM
from platos_circuits.stats import bootstrap_ci, exact_mcnemar_p

MODEL_A = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_B = "allenai/Llama-3.1-Tulu-3-8B"
SEED = 20261202
WORK_DIR = Path("/content/platos_runs")
CACHE_DIR = WORK_DIR / "artifacts"


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Phase 0] GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    cf_path = WORK_DIR / "counterfact.json"
    if not cf_path.exists():
        print("[Phase 0] Downloading CounterFact...", flush=True)
        urllib.request.urlretrieve("https://rome.baulab.info/data/dsets/counterfact.json", cf_path)

    cf_all = load_counterfact(cf_path, max_items=6000)
    print(f"[Phase 0] Loaded {len(cf_all)} raw CounterFact prompts", flush=True)

    # 1. Model A alone: recall + no_bos vs nl_bos sink check
    t1 = time.time()
    lm_a = LM(MODEL_A, name="qwen_coder_7b", sink_mode="nl_bos")
    a_ids_all = [lm_a.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_all]
    valid_a = [i for i, aid in enumerate(a_ids_all) if aid >= 0]
    cf_a = [cf_all[i] for i in valid_a]
    ids_a = [a_ids_all[i] for i in valid_a]

    hits_a, _, _ = lm_a.eval_next_token([p.text for p in cf_a], ids_a, batch_size=64)
    print(
        f"[{lm_a.name}] single-token={len(cf_a)}, top-1 recall={hits_a.mean()*100:.1f}% "
        f"({int(hits_a.sum())}) in {time.time()-t1:.1f}s",
        flush=True,
    )

    recalled_a = np.where(hits_a)[0][:300]
    diag_texts = [cf_a[i].text for i in recalled_a]
    diag_spans = [cf_a[i].subject_char_span for i in recalled_a]
    mid_a = round((lm_a.n_layers - 1) * 0.5)

    sink_report = {}
    for sm in ("no_bos", "nl_bos"):
        lm_a.set_sink_mode(sm)
        H_mid = lm_a.extract_hidden_states(diag_texts, layers=[mid_a], char_spans=diag_spans, batch_size=32)[:, 0]
        sink_report[sm] = representation_diagnostics(H_mid)
        print(
            f"  {lm_a.name} [{sm:6s}] PR={sink_report[sm]['participation_ratio']:.1f} "
            f"aniso={sink_report[sm]['outlier_anisotropy']:.1f} "
            f"raw_interf={sink_report[sm]['raw_interference']:.3f}",
            flush=True,
        )

    n_layers_a, d_a = lm_a.n_layers, lm_a.d_model
    lm_a.free()

    # 2. Model B alone: shared intersection + extract B train anchor states
    t2 = time.time()
    lm_b = LM(MODEL_B, name="llama_tulu_8b", sink_mode="nl_bos")
    b_ids_all = [lm_b.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_a]
    valid_ab = [i for i, bid in enumerate(b_ids_all) if bid >= 0]
    cf_shared_cand = [cf_a[i] for i in valid_ab]
    hits_a_cand = hits_a[valid_ab]
    ids_b_cand = [b_ids_all[i] for i in valid_ab]

    hits_b_cand, _, _ = lm_b.eval_next_token([p.text for p in cf_shared_cand], ids_b_cand, batch_size=64)
    both_idx = np.where(hits_a_cand & hits_b_cand)[0].tolist()
    print(
        f"[{lm_b.name}] valid_ab={len(cf_shared_cand)}, B recall={hits_b_cand.mean()*100:.1f}%, "
        f"both={len(both_idx)} in {time.time()-t2:.1f}s",
        flush=True,
    )

    rng = random.Random(SEED)
    seen_pool = [i for i in both_idx if cf_shared_cand[i].rel not in UNSEEN_CF_RELS]
    unseen_pool = [i for i in both_idx if cf_shared_cand[i].rel in UNSEEN_CF_RELS]
    rng.shuffle(seen_pool)
    rng.shuffle(unseen_pool)

    train_idx = seen_pool[: min(700, len(seen_pool))]
    test_unseen_idx = unseen_pool[: min(200, len(unseen_pool))]

    by_rel = defaultdict(list)
    for i in test_unseen_idx:
        by_rel[cf_shared_cand[i].rel].append(i)
    unseen_pairs = []
    for _rel, idxs in sorted(by_rel.items()):
        if len(idxs) < 2:
            continue
        for j in range(len(idxs)):
            a_i, b_i = idxs[j], idxs[(j + 1) % len(idxs)]
            if cf_shared_cand[a_i].answer != cf_shared_cand[b_i].answer:
                unseen_pairs.append((a_i, b_i))
    unseen_pairs = unseen_pairs[:150]
    print(f"[Phase 0] train_anchors={len(train_idx)}, unseen_swap_pairs={len(unseen_pairs)}", flush=True)

    n_layers_b, d_b = lm_b.n_layers, lm_b.d_model
    lp = paired_layers(n_layers_a, n_layers_b, frac_low=0.20, frac_high=0.80)
    layers_a_needed = sorted({la for la, _ in lp})
    layers_b_needed = sorted({lb for _, lb in lp})

    train_prompts = [cf_shared_cand[i] for i in train_idx]
    H_B_tr = lm_b.extract_hidden_states(
        [p.text for p in train_prompts],
        layers=layers_b_needed,
        char_spans=[p.subject_char_span for p in train_prompts],
        batch_size=32,
    )
    mid_b_slot = len(layers_b_needed) // 2
    diag_b = representation_diagnostics(H_B_tr[:, mid_b_slot])
    print(
        f"[{lm_b.name}] PR={diag_b['participation_ratio']:.1f}, "
        f"aniso={diag_b['outlier_anisotropy']:.1f}, "
        f"raw_interf={diag_b['raw_interference']:.3f}",
        flush=True,
    )
    lm_b.free()

    # 3. Model A: extract train anchor & unseen donor states, fit maps
    lm_a = LM(MODEL_A, name="qwen_coder_7b", sink_mode="nl_bos")
    donor_prompts = [cf_shared_cand[a_i] for a_i, _ in unseen_pairs]
    H_A_tr = lm_a.extract_hidden_states(
        [p.text for p in train_prompts],
        layers=layers_a_needed,
        char_spans=[p.subject_char_span for p in train_prompts],
        batch_size=32,
    )
    H_A_unseen_don = lm_a.extract_hidden_states(
        [p.text for p in donor_prompts],
        layers=layers_a_needed,
        char_spans=[p.subject_char_span for p in donor_prompts],
        batch_size=32,
    )
    lm_a.free()

    mid_a_slot = len(layers_a_needed) // 2
    cka_mid = linear_cka(H_A_tr[:, mid_a_slot], H_B_tr[:, mid_b_slot])
    print(f"[Phase 0] Mid-depth Linear CKA (A <-> B): {cka_mid:.4f}", flush=True)

    slot_a = {l: idx for idx, l in enumerate(layers_a_needed)}
    slot_b = {l: idx for idx, l in enumerate(layers_b_needed)}
    maps_unw, maps_wh, maps_shuf = {}, {}, {}
    for la, lb in lp:
        Xa = H_A_tr[:, slot_a[la]]
        Yb = H_B_tr[:, slot_b[lb]]
        maps_unw[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0)
        maps_wh[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.5, gamma_frac=0.05)
        maps_shuf[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0, shuffle=True, seed=SEED + lb)

    save_map_bank(maps_unw, CACHE_DIR / "maps_entity_unw_a2b.pt")
    save_map_bank(maps_wh, CACHE_DIR / "maps_entity_wh_a2b.pt")
    save_map_bank(maps_shuf, CACHE_DIR / "maps_entity_shuf_a2b.pt")
    torch.save(
        {"lp": lp, "n_layers_a": n_layers_a, "n_layers_b": n_layers_b, "d_a": d_a, "d_b": d_b},
        CACHE_DIR / "layer_pairing.pt",
    )

    # 4. Model B: evaluate unseen counterfactual entity swap
    lm_b = LM(MODEL_B, name="llama_tulu_8b", sink_mode="nl_bos")
    rec_prompts = [cf_shared_cand[b_i] for _, b_i in unseen_pairs]
    rec_texts = [p.text for p in rec_prompts]
    rec_spans = [p.subject_char_span for p in rec_prompts]
    tgt_ids = [
        lm_b.answer_token_id(rec_prompts[k].text, donor_prompts[k].answer, prepend_space=True)
        for k in range(len(unseen_pairs))
    ]
    keep = [k for k, tid in enumerate(tgt_ids) if tid >= 0]
    rec_texts = [rec_texts[k] for k in keep]
    rec_spans = [rec_spans[k] for k in keep]
    tgt_ids = [tgt_ids[k] for k in keep]
    H_A_eval = H_A_unseen_don[keep]

    results = {}
    for tag, bank in [("unwhitened", maps_unw), ("whitened_0.5", maps_wh), ("shuffled", maps_shuf)]:
        ops = {lb: bank[lb].map_states(H_A_eval[:, slot_a[la]]) for la, lb in lp}
        hits, _ = lm_b.eval_patched(
            rec_texts, tgt_ids, ops, char_spans=rec_spans, mask_subject_prefix=True, batch_size=16
        )
        results[tag] = {"ci": bootstrap_ci(hits), "hits": hits.astype(int).tolist()}
        ci = results[tag]["ci"]
        print(
            f"  [{tag:13s}] unseen entity swap = {ci['mean']*100:.1f}% "
            f"[{ci['lo']*100:.1f}, {ci['hi']*100:.1f}] (n={ci['n']})",
            flush=True,
        )

    p_val, n10, n01 = exact_mcnemar_p(results["whitened_0.5"]["hits"], results["shuffled"]["hits"])
    print(f"[Phase 0] Whitened vs Shuffled McNemar p={p_val:.2e} (win={n10}, lose={n01})", flush=True)

    go = (cka_mid > 0.70) and (results["whitened_0.5"]["ci"]["mean"] > 0.65)
    elapsed = round(time.time() - t0, 1)
    print(f"[Phase 0] GATE={'GO' if go else 'CHECK'} | elapsed={elapsed}s", flush=True)

    summary = {
        "model_a": MODEL_A,
        "model_b": MODEL_B,
        "n_layers_a": n_layers_a,
        "n_layers_b": n_layers_b,
        "d_a": d_a,
        "d_b": d_b,
        "n_train_anchors": len(train_idx),
        "n_unseen_pairs": len(keep),
        "sink_report_a": sink_report,
        "diag_b": diag_b,
        "cka_mid": cka_mid,
        "swap_results": {k: v["ci"] for k, v in results.items()},
        "mcnemar_p": p_val,
        "mcnemar_win_lose": [n10, n01],
        "gate_go": go,
        "elapsed_sec": elapsed,
    }
    (CACHE_DIR / "phase0_summary.json").write_text(json.dumps(summary, indent=2))
    lm_b.free()


if __name__ == "__main__":
    main()
