"""Headless Phases 0-3 runner for Colab T4/L4/A100.

Default pair (T4-friendly, ungated, fp16, ~6.2 GB each):
    Model A: Qwen/Qwen2.5-Coder-3B-Instruct (d=2048, 36 layers)
    Model B: unsloth/Llama-3.2-3B-Instruct  (d=3072, 28 layers)
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from platos_circuits.datasets import (
    UNSEEN_CF_RELS,
    generate_backtracking_dataset,
    generate_bug_detection_dataset,
    generate_code_execution_suite,
    load_counterfact,
    rename_code_variants,
)
from platos_circuits.geometry import (
    WhitenedProcrustesMap,
    linear_cka,
    load_map_bank,
    paired_layers,
    principal_angles,
    random_orthogonal_map,
    representation_diagnostics,
    save_map_bank,
)
from platos_circuits.lm import LM
from platos_circuits.stats import bootstrap_ci, exact_mcnemar_p
from platos_circuits.woodbury import apply_direction_ablation, restore_weights, woodbury_consolidate

SEED = 20261202
DEFAULT_MODEL_A = "Qwen/Qwen2.5-Coder-3B-Instruct"
DEFAULT_MODEL_B = "unsloth/Llama-3.2-3B-Instruct"


def _dtype_from_str(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------------
# Phase 0: CounterFact attention-sink check, PR/CKA, & cached R_entity
# ---------------------------------------------------------------------------
def run_phase0(model_a: str, model_b: str, dtype: torch.dtype, work_dir: Path) -> dict:
    t0 = time.time()
    cache = work_dir / "artifacts"
    cache.mkdir(parents=True, exist_ok=True)
    print(f"\n================ PHASE 0: BASELINE & SINK CHECK ================", flush=True)

    cf_path = work_dir / "counterfact.json"
    if not cf_path.exists():
        print("[P0] Downloading CounterFact...", flush=True)
        urllib.request.urlretrieve("https://rome.baulab.info/data/dsets/counterfact.json", cf_path)
    cf_all = load_counterfact(cf_path, max_items=6000)

    # 1. Model A recall + no_bos vs nl_bos sink check
    lm_a = LM(model_a, name="model_a", sink_mode="nl_bos", dtype=dtype)
    a_ids_all = [lm_a.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_all]
    valid_a = [i for i, aid in enumerate(a_ids_all) if aid >= 0]
    cf_a = [cf_all[i] for i in valid_a]
    ids_a = [a_ids_all[i] for i in valid_a]

    hits_a, _, _ = lm_a.eval_next_token([p.text for p in cf_a], ids_a, batch_size=32)
    print(f"[P0] Model A ({model_a}): valid={len(cf_a)}, recall={hits_a.mean()*100:.1f}% ({int(hits_a.sum())})", flush=True)

    recalled_a = np.where(hits_a)[0][:300]
    diag_texts = [cf_a[i].text for i in recalled_a]
    diag_spans = [cf_a[i].subject_char_span for i in recalled_a]
    mid_a = round((lm_a.n_layers - 1) * 0.5)

    sink_report_a = {}
    for sm in ("no_bos", "nl_bos"):
        lm_a.set_sink_mode(sm)
        H_mid = lm_a.extract_hidden_states(diag_texts, layers=[mid_a], char_spans=diag_spans, batch_size=32)[:, 0]
        finite_ok = bool(torch.isfinite(H_mid).all().item())
        sink_report_a[sm] = {**representation_diagnostics(H_mid), "all_finite": finite_ok}
        print(
            f"  A [{sm:6s}] PR={sink_report_a[sm]['participation_ratio']:.1f} "
            f"aniso={sink_report_a[sm]['outlier_anisotropy']:.1f} finite={finite_ok}",
            flush=True,
        )

    n_layers_a, d_a = lm_a.n_layers, lm_a.d_model
    lm_a.free()

    # 2. Model B shared intersection & train states
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=dtype)
    b_ids_all = [lm_b.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_a]
    valid_ab = [i for i, bid in enumerate(b_ids_all) if bid >= 0]
    cf_shared = [cf_a[i] for i in valid_ab]
    hits_a_c = hits_a[valid_ab]
    ids_b_c = [b_ids_all[i] for i in valid_ab]

    hits_b_c, _, _ = lm_b.eval_next_token([p.text for p in cf_shared], ids_b_c, batch_size=32)
    both_idx = np.where(hits_a_c & hits_b_c)[0].tolist()
    print(
        f"[P0] Model B ({model_b}): valid_ab={len(cf_shared)}, recall={hits_b_c.mean()*100:.1f}%, both={len(both_idx)}",
        flush=True,
    )

    rng = random.Random(SEED)
    seen_pool = [i for i in both_idx if cf_shared[i].rel not in UNSEEN_CF_RELS]
    unseen_pool = [i for i in both_idx if cf_shared[i].rel in UNSEEN_CF_RELS]
    rng.shuffle(seen_pool)
    rng.shuffle(unseen_pool)

    train_idx = seen_pool[: min(700, len(seen_pool))]
    test_unseen_idx = unseen_pool[: min(200, len(unseen_pool))]

    by_rel = defaultdict(list)
    for i in test_unseen_idx:
        by_rel[cf_shared[i].rel].append(i)
    unseen_pairs = []
    for _rel, idxs in sorted(by_rel.items()):
        if len(idxs) < 2:
            continue
        for j in range(len(idxs)):
            a_i, b_i = idxs[j], idxs[(j + 1) % len(idxs)]
            if cf_shared[a_i].answer != cf_shared[b_i].answer:
                unseen_pairs.append((a_i, b_i))
    unseen_pairs = unseen_pairs[:150]

    n_layers_b, d_b = lm_b.n_layers, lm_b.d_model
    lp = paired_layers(n_layers_a, n_layers_b, frac_low=0.20, frac_high=0.80)
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})

    train_prompts = [cf_shared[i] for i in train_idx]
    H_B_tr = lm_b.extract_hidden_states(
        [p.text for p in train_prompts],
        layers=layers_b,
        char_spans=[p.subject_char_span for p in train_prompts],
        batch_size=32,
    )
    mid_b_slot = len(layers_b) // 2
    diag_b = representation_diagnostics(H_B_tr[:, mid_b_slot])
    print(f"  B [nl_bos] PR={diag_b['participation_ratio']:.1f} aniso={diag_b['outlier_anisotropy']:.1f}", flush=True)
    lm_b.free()

    # 3. Model A train & unseen donor states -> fit R_entity
    lm_a = LM(model_a, name="model_a", sink_mode="nl_bos", dtype=dtype)
    donor_prompts = [cf_shared[a_i] for a_i, _ in unseen_pairs]
    H_A_tr = lm_a.extract_hidden_states(
        [p.text for p in train_prompts],
        layers=layers_a,
        char_spans=[p.subject_char_span for p in train_prompts],
        batch_size=32,
    )
    H_A_don = lm_a.extract_hidden_states(
        [p.text for p in donor_prompts],
        layers=layers_a,
        char_spans=[p.subject_char_span for p in donor_prompts],
        batch_size=32,
    )
    lm_a.free()

    mid_a_slot = len(layers_a) // 2
    cka_mid = linear_cka(H_A_tr[:, mid_a_slot], H_B_tr[:, mid_b_slot])
    print(f"[P0] Mid-depth Linear CKA (A <-> B): {cka_mid:.4f}", flush=True)

    slot_a = {l: idx for idx, l in enumerate(layers_a)}
    slot_b = {l: idx for idx, l in enumerate(layers_b)}
    maps_unw, maps_wh, maps_shuf = {}, {}, {}
    for la, lb in lp:
        Xa = H_A_tr[:, slot_a[la]]
        Yb = H_B_tr[:, slot_b[lb]]
        maps_unw[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0)
        maps_wh[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.5, gamma_frac=0.05)
        maps_shuf[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0, shuffle=True, seed=SEED + lb)

    save_map_bank(maps_unw, cache / "maps_entity_unw_a2b.pt")
    save_map_bank(maps_wh, cache / "maps_entity_wh_a2b.pt")
    save_map_bank(maps_shuf, cache / "maps_entity_shuf_a2b.pt")
    torch.save(
        {"lp": lp, "n_layers_a": n_layers_a, "n_layers_b": n_layers_b, "d_a": d_a, "d_b": d_b},
        cache / "layer_pairing.pt",
    )

    # 4. Model B unseen counterfactual entity swap
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=dtype)
    rec_prompts = [cf_shared[b_i] for _, b_i in unseen_pairs]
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
    H_A_eval = H_A_don[keep]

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
    lm_b.free()

    p_val, n10, n01 = exact_mcnemar_p(results["whitened_0.5"]["hits"], results["shuffled"]["hits"])
    best_swap = max(results["unwhitened"]["ci"]["mean"], results["whitened_0.5"]["ci"]["mean"])
    go = (cka_mid > 0.65) and (best_swap > 0.50)
    elapsed = round(time.time() - t0, 1)
    print(f"[P0] McNemar p={p_val:.2e} ({n10}/{n01}) | GATE={'GO' if go else 'CHECK'} | {elapsed}s", flush=True)

    summary = {
        "model_a": model_a,
        "model_b": model_b,
        "dtype": str(dtype),
        "n_layers_a": n_layers_a,
        "n_layers_b": n_layers_b,
        "d_a": d_a,
        "d_b": d_b,
        "n_train_anchors": len(train_idx),
        "n_unseen_pairs": len(keep),
        "sink_report_a": sink_report_a,
        "diag_b": diag_b,
        "cka_mid": cka_mid,
        "swap_results": {k: v["ci"] for k, v in results.items()},
        "mcnemar_p": p_val,
        "mcnemar_win_lose": [n10, n01],
        "gate_go": go,
        "elapsed_sec": elapsed,
    }
    _save_json(cache / "phase0_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 1 (Rung 1): Control-flow & bug-detection direction rotation
# ---------------------------------------------------------------------------
def run_phase1(model_a: str, model_b: str, dtype: torch.dtype, work_dir: Path) -> dict:
    t0 = time.time()
    cache = work_dir / "artifacts"
    print(f"\n================ PHASE 1 (RUNG 1): CONTROL-FLOW ROTATION ================", flush=True)

    meta = torch.load(cache / "layer_pairing.pt", weights_only=False)
    lp = meta["lp"]
    d_a, d_b = meta["d_a"], meta["d_b"]
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})
    slot_a = {l: i for i, l in enumerate(layers_a)}
    slot_b = {l: i for i, l in enumerate(layers_b)}

    maps_entity = load_map_bank(cache / "maps_entity_wh_a2b.pt")
    maps_shuf = load_map_bank(cache / "maps_entity_shuf_a2b.pt")

    tasks = {
        "bug_detect": generate_bug_detection_dataset(seed=SEED, n_train_pairs=120, n_test_pairs=80),
        "backtrack_pivot": generate_backtracking_dataset(seed=SEED, n_train_pairs=120, n_test_pairs=80),
    }

    # 1. Model A states & contrast vectors
    lm_a = LM(model_a, name="model_a", sink_mode="nl_bos", dtype=dtype)
    states_a, test_states_a, dirs_a, acc_a = {}, {}, {}, {}
    for tname, items in tasks.items():
        tr = [x for x in items if x.split == "train"]
        te = [x for x in items if x.split == "test"]
        H_tr = lm_a.extract_hidden_states([x.prompt for x in tr], layers=layers_a, batch_size=16)
        H_te = lm_a.extract_hidden_states([x.prompt for x in te], layers=layers_a, batch_size=16)
        labels = np.array([x.label for x in tr])
        states_a[tname] = (H_tr, labels)
        test_states_a[tname] = H_te

        u_by_l = {}
        for la in layers_a:
            hl = H_tr[:, slot_a[la]]
            diff = hl[labels == 1].mean(0) - hl[labels == 0].mean(0)
            u_by_l[la] = diff / (diff.norm() + 1e-12)
        dirs_a[tname] = u_by_l

        t_ids = [lm_a.answer_token_id(x.prompt, x.answer_token, prepend_space=False) for x in te]
        assert all(tid >= 0 for tid in t_ids), f"Non-single-token verdict in A for {tname}"
        hits, _, _ = lm_a.eval_next_token([x.prompt for x in te], t_ids, batch_size=16)
        acc_a[tname] = float(hits.mean())
        print(f"[P1] Model A {tname:16s} test acc = {acc_a[tname]*100:.1f}%", flush=True)
    lm_a.free()

    # 2. Model B states, geometric cosine alignment, causal ablation, & online counterfactual flip
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=dtype)
    states_b, dirs_b, base_b_hits, test_data_b = {}, {}, {}, {}
    for tname, items in tasks.items():
        tr = [x for x in items if x.split == "train"]
        te = [x for x in items if x.split == "test"]
        H_tr = lm_b.extract_hidden_states([x.prompt for x in tr], layers=layers_b, batch_size=16)
        labels = np.array([x.label for x in tr])
        states_b[tname] = (H_tr, labels)

        u_by_l = {}
        for lb in layers_b:
            hl = H_tr[:, slot_b[lb]]
            diff = hl[labels == 1].mean(0) - hl[labels == 0].mean(0)
            u_by_l[lb] = diff / (diff.norm() + 1e-12)
        dirs_b[tname] = u_by_l

        t_ids = [lm_b.answer_token_id(x.prompt, x.answer_token, prepend_space=False) for x in te]
        assert all(tid >= 0 for tid in t_ids), f"Non-single-token verdict in B for {tname}"
        hits, _, _ = lm_b.eval_next_token([x.prompt for x in te], t_ids, batch_size=16)
        base_b_hits[tname] = hits
        test_data_b[tname] = (te, t_ids)
        print(f"[P1] Model B {tname:16s} base test acc = {hits.mean()*100:.1f}%", flush=True)

    rand_maps = {lb: random_orthogonal_map(d_a, d_b, seed=SEED + lb) for _, lb in lp}
    H_proc_a = torch.cat([states_a["bug_detect"][0], states_a["backtrack_pivot"][0]], dim=0)
    H_proc_b = torch.cat([states_b["bug_detect"][0], states_b["backtrack_pivot"][0]], dim=0)
    maps_proc = {
        lb: WhitenedProcrustesMap(H_proc_a[:, slot_a[la]], H_proc_b[:, slot_b[lb]], alpha=0.5)
        for la, lb in lp
    }
    cka_proc = linear_cka(H_proc_a[:, len(layers_a) // 2], H_proc_b[:, len(layers_b) // 2])
    mid_lb = lp[len(lp) // 2][1]
    pa_stats = principal_angles(maps_entity[mid_lb].M, maps_proc[mid_lb].M, k=32)
    print(f"[P1] cka_proc={cka_proc:.4f} | principal_angles(R_entity, R_proc)={pa_stats}", flush=True)

    geom_summary = {}
    for tname in tasks:
        cos_ent, cos_proc, cos_shuf, cos_rand = [], [], [], []
        for la, lb in lp:
            ua = dirs_a[tname][la]
            ub = dirs_b[tname][lb]
            u_ent = maps_entity[lb].map_direction(ua)
            u_proc = maps_proc[lb].map_direction(ua)
            u_sh = maps_shuf[lb].map_direction(ua)
            u_rn = ua @ rand_maps[lb]
            u_rn = u_rn / (u_rn.norm() + 1e-12)
            cos_ent.append(float((u_ent @ ub).item()))
            cos_proc.append(float((u_proc @ ub).item()))
            cos_shuf.append(float((u_sh @ ub).item()))
            cos_rand.append(float((u_rn @ ub).item()))
        geom_summary[tname] = {
            "layers_b": [lb for _, lb in lp],
            "cos_entity": cos_ent,
            "cos_proc": cos_proc,
            "cos_shuf": cos_shuf,
            "cos_rand": cos_rand,
            "peak_entity": max(cos_ent),
            "peak_proc": max(cos_proc),
            "peak_shuf": max(cos_shuf),
            "peak_rand": max(cos_rand),
        }
        print(
            f"  [Cos {tname:16s}] peak entity={max(cos_ent):.3f} | proc={max(cos_proc):.3f} "
            f"| shuf={max(cos_shuf):.3f} | rand={max(cos_rand):.3f}",
            flush=True,
        )

    # 3. Causal rank-1 ablation & online counterfactual verdict flip
    causal_ablation = {}
    cf_flip_results = {}
    mid_band = lp[len(lp) // 4 : 3 * len(lp) // 4]
    alphas = [0.25, 0.5, 1.0]

    for tname in tasks:
        te, t_ids = test_data_b[tname]
        te_texts = [x.prompt for x in te]
        pos_mask = np.array([x.label == 1 for x in te])
        base_hits = base_b_hits[tname]
        causal_ablation[tname] = {
            "base_all": float(base_hits.mean()),
            "base_pos": float(base_hits[pos_mask].mean()),
            "base_neg": float(base_hits[~pos_mask].mean()),
            "ablations": {},
        }
        dir_banks = {
            "native_uB": {lb: dirs_b[tname][lb] for _, lb in mid_band},
            "rotated_entity": {lb: maps_entity[lb].map_direction(dirs_a[tname][la]) for la, lb in mid_band},
            "rotated_proc": {lb: maps_proc[lb].map_direction(dirs_a[tname][la]) for la, lb in mid_band},
            "shuffled": {lb: maps_shuf[lb].map_direction(dirs_a[tname][la]) for la, lb in mid_band},
        }
        for bname, dbank in dir_banks.items():
            causal_ablation[tname]["ablations"][bname] = {}
            for alpha in alphas:
                snap = apply_direction_ablation(lm_b, dbank, alpha=alpha, targets=("mlp", "attn"))
                try:
                    hits, _, _ = lm_b.eval_next_token(te_texts, t_ids, batch_size=16)
                finally:
                    restore_weights(lm_b, snap)
                causal_ablation[tname]["ablations"][bname][str(alpha)] = {
                    "all": float(hits.mean()),
                    "pos": float(hits[pos_mask].mean()),
                    "neg": float(hits[~pos_mask].mean()),
                }

        # Online counterfactual verdict flip: test items come in (clean, buggy) pairs at indices (2k, 2k+1)
        # Patch Model A's hidden state from index 2k+1 (buggy) into Model B reading 2k (clean) & vice versa
        partner_idx = [i + 1 if i % 2 == 0 else i - 1 for i in range(len(te))]
        cf_tgt_ids = [t_ids[j] for j in partner_idx]
        H_te_partner = test_states_a[tname][partner_idx]
        cf_flip_results[tname] = {}
        for mname, bank in [("R_entity", maps_entity), ("R_proc", maps_proc), ("R_shuf", maps_shuf)]:
            ops = {lb: bank[lb].map_states(H_te_partner[:, slot_a[la]]) for la, lb in lp}
            hits_cf, _ = lm_b.eval_patched(te_texts, cf_tgt_ids, ops, batch_size=16)
            ci = bootstrap_ci(hits_cf)
            cf_flip_results[tname][mname] = ci
            print(
                f"  [CF flip {tname:15s} | {mname:8s}] = {ci['mean']*100:.1f}% "
                f"[{ci['lo']*100:.1f}, {ci['hi']*100:.1f}]",
                flush=True,
            )

    lm_b.free()
    elapsed = round(time.time() - t0, 1)
    summary = {
        "acc_a": acc_a,
        "acc_b_base": {k: float(v.mean()) for k, v in base_b_hits.items()},
        "cka_proc": cka_proc,
        "principal_angles_entity_vs_proc": pa_stats,
        "geom": geom_summary,
        "causal_ablation": causal_ablation,
        "cf_flip": cf_flip_results,
        "elapsed_sec": elapsed,
    }
    _save_json(cache / "phase1_summary.json", summary)
    print(f"[P1] Done in {elapsed}s", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 2 (Rung 2): Counterfactual State Tracking in Python Execution
# ---------------------------------------------------------------------------
def run_phase2(model_a: str, model_b: str, dtype: torch.dtype, work_dir: Path) -> dict:
    t0 = time.time()
    cache = work_dir / "artifacts"
    print(f"\n================ PHASE 2 (RUNG 2): CODE STATE TRACKING ================", flush=True)

    meta = torch.load(cache / "layer_pairing.pt", weights_only=False)
    lp = meta["lp"]
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})
    slot_a = {l: i for i, l in enumerate(layers_a)}
    slot_b = {l: i for i, l in enumerate(layers_b)}

    maps_entity = load_map_bank(cache / "maps_entity_wh_a2b.pt")
    suite = generate_code_execution_suite(seed=SEED, n_train=250, n_ood=200, n_hard=250)

    def eval_split_lm(lm: LM, pairs):
        pa = [x.prompt_a for x in pairs]
        pb = [x.prompt_b for x in pairs]
        ta = [lm.answer_token_id(x.prompt_a, x.answer_a, prepend_space=False) for x in pairs]
        tb = [lm.answer_token_id(x.prompt_b, x.answer_b, prepend_space=False) for x in pairs]
        assert all(t >= 0 for t in ta) and all(t >= 0 for t in tb), "Non-single-token digit!"
        ha, ra, _ = lm.eval_next_token(pa, ta, batch_size=16)
        hb, rb, _ = lm.eval_next_token(pb, tb, batch_size=16)
        return ha, hb, ta, tb, ra, rb

    # 1. Model A evaluation + state extraction
    lm_a = LM(model_a, name="model_a", sink_mode="nl_bos", dtype=dtype)
    eval_a, H_a, acc_a_summary = {}, {}, {}
    for sname, pairs in suite.items():
        ha, hb, _, _, _, _ = eval_split_lm(lm_a, pairs)
        eval_a[sname] = (ha, hb)
        acc_a_summary[sname] = {"a": float(ha.mean()), "b": float(hb.mean()), "both": float((ha & hb).mean())}
        print(
            f"[P2] Model A {sname:15s}: A={ha.mean()*100:.1f}% B={hb.mean()*100:.1f}% both={(ha&hb).mean()*100:.1f}%",
            flush=True,
        )
        H_a[f"{sname}_a"] = lm_a.extract_hidden_states([x.prompt_a for x in pairs], layers=layers_a, batch_size=16)
        H_a[f"{sname}_b"] = lm_a.extract_hidden_states([x.prompt_b for x in pairs], layers=layers_a, batch_size=16)
    lm_a.free()

    # 2. Model B evaluation, fit R_code on train_linear, OOD branch flip, & missed-execution rescue
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=dtype)
    eval_b, tok_b, acc_b_summary = {}, {}, {}
    for sname, pairs in suite.items():
        ha, hb, ta, tb, ra, rb = eval_split_lm(lm_b, pairs)
        eval_b[sname] = (ha, hb, ra, rb)
        tok_b[sname] = (ta, tb)
        acc_b_summary[sname] = {"a": float(ha.mean()), "b": float(hb.mean()), "both": float((ha & hb).mean())}
        print(
            f"[P2] Model B {sname:15s}: A={ha.mean()*100:.1f}% B={hb.mean()*100:.1f}% both={(ha&hb).mean()*100:.1f}%",
            flush=True,
        )

    tr_idx_a = np.where(eval_a["train_linear"][0] & eval_b["train_linear"][0])[0].tolist()
    tr_idx_b = np.where(eval_a["train_linear"][1] & eval_b["train_linear"][1])[0].tolist()
    # Fallback: if shared-correct count is small on 3B, anchor on all train_linear prompts where A is right
    if len(tr_idx_a) + len(tr_idx_b) < 80:
        tr_idx_a = np.where(eval_a["train_linear"][0])[0].tolist()
        tr_idx_b = np.where(eval_a["train_linear"][1])[0].tolist()
    print(f"[P2] Fitting R_code on {len(tr_idx_a) + len(tr_idx_b)} train_linear anchors", flush=True)

    H_b_tr_a = lm_b.extract_hidden_states([suite["train_linear"][i].prompt_a for i in tr_idx_a], layers=layers_b, batch_size=16)
    H_b_tr_b = lm_b.extract_hidden_states([suite["train_linear"][i].prompt_b for i in tr_idx_b], layers=layers_b, batch_size=16)
    X_code = torch.cat([H_a["train_linear_a"][tr_idx_a], H_a["train_linear_b"][tr_idx_b]], dim=0)
    Y_code = torch.cat([H_b_tr_a, H_b_tr_b], dim=0)

    cka_code = linear_cka(X_code[:, len(layers_a) // 2], Y_code[:, len(layers_b) // 2])
    maps_code, maps_code_shuf = {}, {}
    for la, lb in lp:
        maps_code[lb] = WhitenedProcrustesMap(X_code[:, slot_a[la]], Y_code[:, slot_b[lb]], alpha=0.5)
        maps_code_shuf[lb] = WhitenedProcrustesMap(
            X_code[:, slot_a[la]], Y_code[:, slot_b[lb]], alpha=0.5, shuffle=True, seed=SEED + lb
        )
    save_map_bank(maps_code, cache / "maps_code_wh_a2b.pt")

    mid_lb = lp[len(lp) // 2][1]
    pa_code = principal_angles(maps_entity[mid_lb].M, maps_code[mid_lb].M, k=32)
    print(f"[P2] cka_code={cka_code:.4f} | principal_angles(R_entity, R_code)={pa_code}", flush=True)

    # OOD counterfactual branch flip
    ood_both = np.where(
        eval_a["ood_branch"][0] & eval_a["ood_branch"][1] &
        eval_b["ood_branch"][0] & eval_b["ood_branch"][1]
    )[0].tolist()
    # If few pairs have both A & B right on both sides, evaluate on pairs where Model A gets both right
    ood_mode = "shared_both"
    if len(ood_both) < 25:
        ood_both = np.where(eval_a["ood_branch"][0] & eval_a["ood_branch"][1])[0].tolist()
        ood_mode = "donor_both"
    print(f"[P2] OOD branch flip eval ({ood_mode}): n={len(ood_both)}", flush=True)

    ood_texts = [suite["ood_branch"][i].prompt_a for i in ood_both]
    ood_mut_spans = [suite["ood_branch"][i].mut_span_a for i in ood_both]
    ood_cf_tgts = [tok_b["ood_branch"][1][i] for i in ood_both]
    H_a_ood_cf = H_a["ood_branch_b"][ood_both]

    ood_results = {}
    for mname, bank in [("R_entity", maps_entity), ("R_code", maps_code), ("R_code_shuf", maps_code_shuf)]:
        ops = {lb: bank[lb].map_states(H_a_ood_cf[:, slot_a[la]]) for la, lb in lp}
        for use_mask in (False, True):
            key = f"{mname}_{'masked' if use_mask else 'unmasked'}"
            hits, _ = lm_b.eval_patched(
                ood_texts,
                ood_cf_tgts,
                ops,
                mask_char_spans=ood_mut_spans if use_mask else None,
                batch_size=16,
            )
            ci = bootstrap_ci(hits)
            ood_results[key] = {"ci": ci, "hits": hits.astype(int).tolist()}
            print(f"  [OOD {key:21s}] flip = {ci['mean']*100:.1f}% [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}]", flush=True)

    p_ood, w_ood, l_ood = exact_mcnemar_p(
        ood_results["R_code_masked"]["hits"], ood_results["R_code_shuf_masked"]["hits"]
    )
    print(f"[P2] OOD R_code_masked vs shuffled: p={p_ood:.2e} ({w_ood}/{l_ood})", flush=True)

    # Missed-execution rescue pooled across ood_branch + hard_multistep where A succeeds & B fails!
    rescue_items = []
    rescue_H_list = []
    rescue_tgts = []
    for sname in ("ood_branch", "hard_multistep"):
        idx_a = np.where(eval_a[sname][0] & (~eval_b[sname][0]))[0].tolist()
        for i in idx_a:
            rescue_items.append((sname, "a", suite[sname][i]))
            rescue_H_list.append(H_a[f"{sname}_a"][i])
            rescue_tgts.append(tok_b[sname][0][i])
        idx_b = np.where(eval_a[sname][1] & (~eval_b[sname][1]))[0].tolist()
        for i in idx_b:
            rescue_items.append((sname, "b", suite[sname][i]))
            rescue_H_list.append(H_a[f"{sname}_b"][i])
            rescue_tgts.append(tok_b[sname][1][i])

    print(f"[P2] Pooled missed executions (A right, B wrong across ood+hard): n={len(rescue_items)}", flush=True)
    rescue_results = {}
    if len(rescue_items) >= 10:
        H_a_rescue = torch.stack(rescue_H_list, dim=0)
        r_texts = [p.prompt_a if side == "a" else p.prompt_b for _, side, p in rescue_items]
        for mname, bank in [("R_entity", maps_entity), ("R_code", maps_code), ("R_code_shuf", maps_code_shuf)]:
            ops = {lb: bank[lb].map_states(H_a_rescue[:, slot_a[la]]) for la, lb in lp}
            hits, _ = lm_b.eval_patched(r_texts, rescue_tgts, ops, batch_size=16)
            ci = bootstrap_ci(hits)
            rescue_results[mname] = {"ci": ci, "hits": hits.astype(int).tolist()}
            print(f"  [Rescue {mname:12s}] acc = {ci['mean']*100:.1f}% [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}]", flush=True)

        torch.save(
            {
                "items": rescue_items,
                "H_a_rescue": H_a_rescue,
            },
            cache / "phase2_rescue_pack.pt",
        )

    lm_b.free()
    best_ood_gain = max(
        ood_results["R_code_masked"]["ci"]["mean"] - ood_results["R_code_shuf_masked"]["ci"]["mean"],
        ood_results["R_code_unmasked"]["ci"]["mean"] - ood_results["R_code_shuf_unmasked"]["ci"]["mean"],
    )
    best_res_gain = (
        rescue_results["R_code"]["ci"]["mean"] - rescue_results["R_code_shuf"]["ci"]["mean"]
        if rescue_results
        else 0.0
    )
    gate_p3 = (best_ood_gain >= 0.15) or (best_res_gain >= 0.15)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[P2] GATE_P3={'GO' if gate_p3 else 'STOP'} "
        f"(ood_gain={best_ood_gain*100:+.1f}pp, rescue_gain={best_res_gain*100:+.1f}pp) | {elapsed}s",
        flush=True,
    )

    summary = {
        "acc_a": acc_a_summary,
        "acc_b": acc_b_summary,
        "cka_code": cka_code,
        "principal_angles_entity_vs_code": pa_code,
        "ood_mode": ood_mode,
        "ood_n": len(ood_both),
        "ood_results": {k: v["ci"] for k, v in ood_results.items()},
        "ood_mcnemar_p": p_ood,
        "rescue_n": len(rescue_items),
        "rescue_results": {k: v["ci"] for k, v in rescue_results.items()},
        "gate_phase3": gate_p3,
        "elapsed_sec": elapsed,
    }
    _save_json(cache / "phase2_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Phase 3 (Rung 3): Permanent Woodbury Imprinting (W_down vs W_o vs Joint)
# ---------------------------------------------------------------------------
def run_phase3(model_b: str, dtype: torch.dtype, work_dir: Path, force: bool = False) -> dict:
    t0 = time.time()
    cache = work_dir / "artifacts"
    p2_path = cache / "phase2_summary.json"
    if p2_path.exists() and not force:
        p2 = json.loads(p2_path.read_text())
        if not p2.get("gate_phase3", False):
            print("[P3] Skipping Phase 3 because Phase 2 Go/No-Go gate did not clear.", flush=True)
            return {"skipped": True, "reason": "phase2_gate_not_cleared"}

    print(f"\n================ PHASE 3 (RUNG 3): PERMANENT PROCEDURAL IMPRINT ================", flush=True)
    meta = torch.load(cache / "layer_pairing.pt", weights_only=False)
    lp = meta["lp"]
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})
    slot_a = {l: i for i, l in enumerate(layers_a)}

    maps_code = load_map_bank(cache / "maps_code_wh_a2b.pt")
    pack = torch.load(cache / "phase2_rescue_pack.pt", weights_only=False)
    raw_items = pack["items"][:80]
    H_a_edit = pack["H_a_rescue"][: len(raw_items)]

    suite = generate_code_execution_suite(seed=SEED, n_train=250, n_ood=200, n_hard=250)
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=dtype)

    edit_texts = [p.prompt_a if side == "a" else p.prompt_b for _, side, p in raw_items]
    edit_answers = [p.answer_a if side == "a" else p.answer_b for _, side, p in raw_items]
    edit_vars = [p.var_names for _, _, p in raw_items]
    edit_tgts = [lm_b.answer_token_id(t, a, prepend_space=False) for t, a in zip(edit_texts, edit_answers)]

    renamed_test_texts = [
        rename_code_variants(t, vs, n_variants=1, seed=999 + i)[0]
        for i, (t, vs) in enumerate(zip(edit_texts, edit_vars))
    ]
    renamed_test_tgts = [
        lm_b.answer_token_id(t, a, prepend_space=False) for t, a in zip(renamed_test_texts, edit_answers)
    ]
    variant_groups = [
        [t] + rename_code_variants(t, vs, n_variants=4, seed=100 + i)
        for i, (t, vs) in enumerate(zip(edit_texts, edit_vars))
    ]

    # Preservation set from train_linear prompts Model B already answers right
    pres_cand = [x.prompt_a for x in suite["train_linear"]] + [x.prompt_b for x in suite["train_linear"][:100]]
    pres_ans = [x.answer_a for x in suite["train_linear"]] + [x.answer_b for x in suite["train_linear"][:100]]
    pres_tids = [lm_b.answer_token_id(t, a, prepend_space=False) for t, a in zip(pres_cand, pres_ans)]
    pres_base_hits, _, _ = lm_b.eval_next_token(pres_cand, pres_tids, batch_size=32)
    pres_keep = np.where(pres_base_hits)[0].tolist()[:180]
    pres_texts = [pres_cand[i] for i in pres_keep]
    pres_tgts = [pres_tids[i] for i in pres_keep]

    bg_texts = [x.prompt_b for x in suite["train_linear"][100:]] + [x.prompt_a for x in suite["ood_branch"][:150]]
    bg_texts = [t for t in bg_texts if t not in set(edit_texts)][:250]
    print(f"[P3] m={len(edit_texts)} edit items | preserve={len(pres_texts)} | bg={len(bg_texts)}", flush=True)

    K_bg_mlp, K_bg_attn = {}, {}
    for lb in layers_b:
        K_bg_mlp[lb], _ = lm_b.extract_layer_keys_and_resid(bg_texts, lb, target="mlp", batch_size=16)
        K_bg_attn[lb], _ = lm_b.extract_layer_keys_and_resid(bg_texts, lb, target="attn", batch_size=16)

    target_H = {lb: maps_code[lb].map_states(H_a_edit[:, slot_a[la]]) for la, lb in lp}
    rng = random.Random(SEED)
    perm = list(range(len(edit_texts)))
    rng.shuffle(perm)
    target_H_shuf = {lb: target_H[lb][perm] for lb in layers_b}

    base_exact, _, _ = lm_b.eval_next_token(edit_texts, edit_tgts, batch_size=16)
    base_ren, _, _ = lm_b.eval_next_token(renamed_test_texts, renamed_test_tgts, batch_size=16)
    print(f"[P3] Untouched Model B: exact={base_exact.mean()*100:.1f}%, renamed={base_ren.mean()*100:.1f}%", flush=True)

    configs = [
        ("mlp_single", "mlp", target_H, None),
        ("attn_single", "attn", target_H, None),
        ("both_single", "both", target_H, None),
        ("mlp_multivariant", "mlp", target_H, variant_groups),
        ("both_multivariant", "both", target_H, variant_groups),
        ("mlp_shuffled_ctrl", "mlp", target_H_shuf, None),
    ]

    ablation_out = {}
    for cname, mode, tgt_H, vgroups in configs:
        snap = woodbury_consolidate(
            lm_b,
            edit_texts=edit_texts,
            target_H_by_layer=tgt_H,
            K_bg_mlp_by_layer=K_bg_mlp,
            K_bg_attn_by_layer=K_bg_attn,
            edit_layers=layers_b,
            mode=mode,
            lam=5.0,
            beta=0.8,
            eye_frac=0.05,
            variant_text_groups=vgroups,
        )
        try:
            h_ex, _, _ = lm_b.eval_next_token(edit_texts, edit_tgts, batch_size=16)
            h_rn, _, _ = lm_b.eval_next_token(renamed_test_texts, renamed_test_tgts, batch_size=16)
            h_pr, _, _ = lm_b.eval_next_token(pres_texts, pres_tgts, batch_size=16)
        finally:
            restore_weights(lm_b, snap)

        ablation_out[cname] = {
            "exact": bootstrap_ci(h_ex),
            "renamed": bootstrap_ci(h_rn),
            "preserve": bootstrap_ci(h_pr),
            "exact_hits": h_ex.astype(int).tolist(),
            "renamed_hits": h_rn.astype(int).tolist(),
        }
        print(
            f"  [{cname:18s}] exact={h_ex.mean()*100:5.1f}% | renamed={h_rn.mean()*100:5.1f}% "
            f"| preserve={h_pr.mean()*100:5.1f}%",
            flush=True,
        )

    p_mlp, w_mlp, l_mlp = exact_mcnemar_p(
        ablation_out["mlp_single"]["exact_hits"], ablation_out["mlp_shuffled_ctrl"]["exact_hits"]
    )
    p_both, w_both, l_both = exact_mcnemar_p(
        ablation_out["both_single"]["exact_hits"], ablation_out["mlp_single"]["exact_hits"]
    )
    lm_b.free()
    elapsed = round(time.time() - t0, 1)
    print(f"[P3] MLP vs Shuf p={p_mlp:.2e} ({w_mlp}/{l_mlp}) | Both vs MLP p={p_both:.2e} ({w_both}/{l_both}) | {elapsed}s", flush=True)

    summary = {
        "m_edits": len(edit_texts),
        "n_preserve": len(pres_texts),
        "n_bg": len(bg_texts),
        "base_exact": float(base_exact.mean()),
        "base_renamed": float(base_ren.mean()),
        "ablations": {k: {m: v[m] for m in ("exact", "renamed", "preserve")} for k, v in ablation_out.items()},
        "mcnemar_mlp_vs_shuf": {"p": p_mlp, "win": w_mlp, "lose": l_mlp},
        "mcnemar_both_vs_mlp": {"p": p_both, "win": w_both, "lose": l_both},
        "elapsed_sec": elapsed,
    }
    _save_json(cache / "phase3_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["0", "1", "2", "3", "all"])
    ap.add_argument("--model-a", default=DEFAULT_MODEL_A)
    ap.add_argument("--model-b", default=DEFAULT_MODEL_B)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--work-dir", default="/content/platos_runs")
    ap.add_argument("--force-p3", action="store_true")
    args = ap.parse_args()

    dtype = _dtype_from_str(args.dtype)
    work_dir = Path(args.work_dir)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} | dtype={dtype}", flush=True)

    if args.phase in ("0", "all"):
        p0 = run_phase0(args.model_a, args.model_b, dtype, work_dir)
        if args.phase == "all" and not p0["gate_go"]:
            print("[STOP] Phase 0 gate did not clear; halting before Phase 1.", flush=True)
            return
    if args.phase in ("1", "all"):
        run_phase1(args.model_a, args.model_b, dtype, work_dir)
    if args.phase in ("2", "all"):
        run_phase2(args.model_a, args.model_b, dtype, work_dir)
    if args.phase in ("3", "all"):
        run_phase3(args.model_b, dtype, work_dir, force=args.force_p3)


if __name__ == "__main__":
    main()
