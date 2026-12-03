"""Unified single-load-per-model scale suite for RunPod A100/L40S/H100 (bfloat16).

Runs all four phases (Phase 0 CounterFact, Phase 1 Bug-Detection Control Flow,
Phase 2A Linear Execution + Phase 2B OOD if/else Branching, and Phase 3 Woodbury
lambda-sweep + W_down vs W_o vs Joint + Stacked Multi-Variant Consolidation)
loading Model A ONCE and Model B ONCE per pair.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from platos_circuits.datasets import (
    UNSEEN_CF_RELS,
    _make_linear_pair,
    _make_ood_branch_pair,
    generate_bug_detection_dataset,
    load_counterfact,
    rename_code_variants,
)
from platos_circuits.geometry import (
    WhitenedProcrustesMap,
    linear_cka,
    paired_layers,
    principal_angles,
    random_orthogonal_map,
    representation_diagnostics,
)
from platos_circuits.lm import LM
from platos_circuits.stats import bootstrap_ci, exact_mcnemar_p
from platos_circuits.woodbury import apply_direction_ablation, restore_weights, woodbury_consolidate

SEED = 20261203

PRESETS = {
    "7b_8b": (
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "allenai/Llama-3.1-Tulu-3-8B",
    ),
    "14b_13b": (
        "Qwen/Qwen2.5-Coder-14B-Instruct",
        "allenai/OLMo-2-1124-13B-Instruct",
    ),
}


@torch.inference_mode()
def extract_multi_keys(
    lm: LM,
    texts: Sequence[str],
    layers: Sequence[int],
    target: str,
    batch_size: int = 32,
) -> Dict[int, torch.Tensor]:
    """Extract input keys to down_proj ('mlp') or o_proj ('attn') across all layers in ONE pass."""
    d_in = lm.d_ff if target == "mlp" else lm.d_attn_in
    out = {int(l): torch.empty((len(texts), d_in), dtype=torch.float32) for l in layers}
    for st in range(0, len(texts), batch_size):
        batch = texts[st : st + batch_size]
        bsz = len(batch)
        enc = lm.tok([lm.full_text(t) for t in batch], padding=True, return_tensors="pt").to(lm.device)
        pos_t = enc["attention_mask"].sum(dim=1) - 1
        rows_t = torch.arange(bsz, device=lm.device)
        handles = []

        def make_pre(l_idx: int):
            def pre(_m, inp):
                out[l_idx][st : st + bsz] = inp[0][rows_t, pos_t].float().cpu()

            return pre

        try:
            for l_idx in layers:
                mod = (
                    lm.blocks[l_idx].mlp.down_proj
                    if target == "mlp"
                    else lm.blocks[l_idx].self_attn.o_proj
                )
                handles.append(mod.register_forward_pre_hook(make_pre(int(l_idx))))
            lm.model.model(**enc, use_cache=False)
        finally:
            for hd in handles:
                hd.remove()
    return out


def eval_trace_pairs(lm: LM, pairs, batch_size: int = 32):
    pa, pb = [x.prompt_a for x in pairs], [x.prompt_b for x in pairs]
    ta = [lm.answer_token_id(x.prompt_a, x.answer_a, prepend_space=False) for x in pairs]
    tb = [lm.answer_token_id(x.prompt_b, x.answer_b, prepend_space=False) for x in pairs]
    assert all(t >= 0 for t in ta) and all(t >= 0 for t in tb), "Non-single-token digit!"
    ha, _, _ = lm.eval_next_token(pa, ta, batch_size=batch_size)
    hb, _, _ = lm.eval_next_token(pb, tb, batch_size=batch_size)
    return ha, hb, ta, tb


def run_pair(
    tag: str,
    model_a: str,
    model_b: str,
    out_dir: Path,
    cf_path: Path,
    batch_size: int = 32,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"\n============================================================", flush=True)
    print(f"SCALE SUITE [{tag}] | {model_a} -> {model_b} | {gpu_name}", flush=True)
    print(f"============================================================", flush=True)

    if not cf_path.exists():
        cf_path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading CounterFact...", flush=True)
        urllib.request.urlretrieve("https://rome.baulab.info/data/dsets/counterfact.json", cf_path)
    cf_all = load_counterfact(cf_path, max_items=5000)

    # Deterministic datasets shared across Model A and Model B
    rng = random.Random(SEED)
    tr_pools = [("a", "b", "c"), ("x", "y", "z"), ("u", "v", "w")]
    te_pools = [("p", "q", "r"), ("m", "n", "k"), ("d", "e", "f")]

    bug_items = generate_bug_detection_dataset(seed=SEED, n_train_pairs=120, n_test_pairs=80)
    bug_tr = [x for x in bug_items if x.split == "train"]
    bug_te = [x for x in bug_items if x.split == "test"]

    lin_tr = [_make_linear_pair(rng, i, rng.choice(tr_pools)) for i in range(180)]
    lin_te = [_make_linear_pair(rng, 1000 + i, rng.choice(te_pools)) for i in range(180)]

    br_tr = [_make_ood_branch_pair(rng, 2000 + i, rng.choice(tr_pools)) for i in range(180)]
    br_te = [_make_ood_branch_pair(rng, 3000 + i, rng.choice(te_pools)) for i in range(180)]

    # Pre-generate 2 variable-renamed variants per held-out linear prompt for stacked multi-variant Phase 3
    lin_te_a_v1 = [rename_code_variants(x.prompt_a, x.var_names, n_variants=2, seed=100 + i)[0] for i, x in enumerate(lin_te)]
    lin_te_a_v2 = [rename_code_variants(x.prompt_a, x.var_names, n_variants=2, seed=100 + i)[1] for i, x in enumerate(lin_te)]
    lin_te_b_v1 = [rename_code_variants(x.prompt_b, x.var_names, n_variants=2, seed=500 + i)[0] for i, x in enumerate(lin_te)]
    lin_te_b_v2 = [rename_code_variants(x.prompt_b, x.var_names, n_variants=2, seed=500 + i)[1] for i, x in enumerate(lin_te)]

    # Probe Model B config for layer count without loading weights yet
    from transformers import AutoConfig

    cfg_b = AutoConfig.from_pretrained(model_b)
    n_layers_b_expected = int(cfg_b.num_hidden_layers)

    # =========================================================================
    # PASS 1: MODEL A ALONE (all extractions in one load!)
    # =========================================================================
    print(f"\n--- PASS 1: Loading Model A ({model_a}) ---", flush=True)
    lm_a = LM(model_a, name="model_a", sink_mode="nl_bos", dtype=torch.bfloat16)
    n_layers_a, d_a, d_ff_a = lm_a.n_layers, lm_a.d_model, lm_a.d_ff
    lp = paired_layers(n_layers_a, n_layers_b_expected, frac_low=0.20, frac_high=0.80)
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})
    slot_a = {l: i for i, l in enumerate(layers_a)}
    slot_b = {l: i for i, l in enumerate(layers_b)}

    # P0: CounterFact recall + sink check + extract all recalled states
    a_cf_ids = [lm_a.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_all]
    valid_a = [i for i, aid in enumerate(a_cf_ids) if aid >= 0]
    cf_a = [cf_all[i] for i in valid_a]
    ids_a = [a_cf_ids[i] for i in valid_a]
    hits_a_cf, _, _ = lm_a.eval_next_token([p.text for p in cf_a], ids_a, batch_size=batch_size * 2)
    rec_a_idx = np.where(hits_a_cf)[0].tolist()
    print(f"[A][P0] CounterFact valid={len(cf_a)}, recall={hits_a_cf.mean()*100:.1f}% ({len(rec_a_idx)})", flush=True)

    mid_a = round((n_layers_a - 1) * 0.5)
    diag_cf = [cf_a[i] for i in rec_a_idx[:300]]
    sink_report_a = {}
    for sm in ("no_bos", "nl_bos"):
        lm_a.set_sink_mode(sm)
        Hm = lm_a.extract_hidden_states(
            [p.text for p in diag_cf],
            layers=[mid_a],
            char_spans=[p.subject_char_span for p in diag_cf],
            batch_size=batch_size,
        )[:, 0]
        sink_report_a[sm] = representation_diagnostics(Hm)
        print(
            f"  A [{sm:6s}] PR={sink_report_a[sm]['participation_ratio']:.1f} "
            f"aniso={sink_report_a[sm]['outlier_anisotropy']:.1f}",
            flush=True,
        )
    lm_a.set_sink_mode("nl_bos")

    # Extract Model A hidden states on all recalled CounterFact items (cap 2000 for speed)
    cf_rec_pool = [cf_a[i] for i in rec_a_idx[:2000]]
    H_a_cf = lm_a.extract_hidden_states(
        [p.text for p in cf_rec_pool],
        layers=layers_a,
        char_spans=[p.subject_char_span for p in cf_rec_pool],
        batch_size=batch_size,
    )

    # P1: bug_detect
    bug_a_tids = [lm_a.answer_token_id(x.prompt, x.answer_token, prepend_space=False) for x in bug_te]
    hits_a_bug, _, _ = lm_a.eval_next_token([x.prompt for x in bug_te], bug_a_tids, batch_size=batch_size)
    acc_a_bug = float(hits_a_bug.mean())
    print(f"[A][P1] bug_detect test acc = {acc_a_bug*100:.1f}%", flush=True)
    H_a_bug_tr = lm_a.extract_hidden_states([x.prompt for x in bug_tr], layers=layers_a, batch_size=batch_size)
    H_a_bug_te = lm_a.extract_hidden_states([x.prompt for x in bug_te], layers=layers_a, batch_size=batch_size)
    bug_tr_labels = np.array([x.label for x in bug_tr])
    u_a_bug = {}
    for la in layers_a:
        hl = H_a_bug_tr[:, slot_a[la]]
        d = hl[bug_tr_labels == 1].mean(0) - hl[bug_tr_labels == 0].mean(0)
        u_a_bug[la] = d / (d.norm() + 1e-12)

    # P2A: linear execution + 2 renamed variants of held-out prompts
    ha_lin_tr, hb_lin_tr, _, _ = eval_trace_pairs(lm_a, lin_tr, batch_size=batch_size)
    ha_lin_te, hb_lin_te, _, _ = eval_trace_pairs(lm_a, lin_te, batch_size=batch_size)
    print(
        f"[A][P2A] linear train={ha_lin_tr.mean()*100:.1f}%/{hb_lin_tr.mean()*100:.1f}% | "
        f"test={ha_lin_te.mean()*100:.1f}%/{hb_lin_te.mean()*100:.1f}%",
        flush=True,
    )
    H_a_lin_tr_a = lm_a.extract_hidden_states([x.prompt_a for x in lin_tr], layers=layers_a, batch_size=batch_size)
    H_a_lin_tr_b = lm_a.extract_hidden_states([x.prompt_b for x in lin_tr], layers=layers_a, batch_size=batch_size)
    H_a_lin_te_a = lm_a.extract_hidden_states([x.prompt_a for x in lin_te], layers=layers_a, batch_size=batch_size)
    H_a_lin_te_b = lm_a.extract_hidden_states([x.prompt_b for x in lin_te], layers=layers_a, batch_size=batch_size)
    H_a_lin_te_a_v1 = lm_a.extract_hidden_states(lin_te_a_v1, layers=layers_a, batch_size=batch_size)
    H_a_lin_te_a_v2 = lm_a.extract_hidden_states(lin_te_a_v2, layers=layers_a, batch_size=batch_size)
    H_a_lin_te_b_v1 = lm_a.extract_hidden_states(lin_te_b_v1, layers=layers_a, batch_size=batch_size)
    H_a_lin_te_b_v2 = lm_a.extract_hidden_states(lin_te_b_v2, layers=layers_a, batch_size=batch_size)

    # P2B: ood_branch (if/else + * / %)
    ha_br_tr, hb_br_tr, _, _ = eval_trace_pairs(lm_a, br_tr, batch_size=batch_size)
    ha_br_te, hb_br_te, _, _ = eval_trace_pairs(lm_a, br_te, batch_size=batch_size)
    print(
        f"[A][P2B] branch train={ha_br_tr.mean()*100:.1f}%/{hb_br_tr.mean()*100:.1f}% | "
        f"test={ha_br_te.mean()*100:.1f}%/{hb_br_te.mean()*100:.1f}%",
        flush=True,
    )
    H_a_br_tr_a = lm_a.extract_hidden_states([x.prompt_a for x in br_tr], layers=layers_a, batch_size=batch_size)
    H_a_br_tr_b = lm_a.extract_hidden_states([x.prompt_b for x in br_tr], layers=layers_a, batch_size=batch_size)
    H_a_br_te_a = lm_a.extract_hidden_states([x.prompt_a for x in br_te], layers=layers_a, batch_size=batch_size)
    H_a_br_te_b = lm_a.extract_hidden_states([x.prompt_b for x in br_te], layers=layers_a, batch_size=batch_size)

    lm_a.free()
    print(f"--- PASS 1 complete ({time.time()-t0:.1f}s) ---", flush=True)

    # =========================================================================
    # PASS 2: MODEL B ALONE (Phases 0, 1, 2A, 2B, 3A, 3B!)
    # =========================================================================
    print(f"\n--- PASS 2: Loading Model B ({model_b}) ---", flush=True)
    lm_b = LM(model_b, name="model_b", sink_mode="nl_bos", dtype=torch.bfloat16)
    n_layers_b, d_b, d_ff_b = lm_b.n_layers, lm_b.d_model, lm_b.d_ff
    assert n_layers_b == n_layers_b_expected

    # --- PHASE 0 ---
    b_cf_ids = [lm_b.answer_token_id(p.text, p.answer, prepend_space=True) for p in cf_rec_pool]
    valid_b = [i for i, bid in enumerate(b_cf_ids) if bid >= 0]
    cf_ab = [cf_rec_pool[i] for i in valid_b]
    H_a_cf_ab = H_a_cf[valid_b]
    ids_b_cf = [b_cf_ids[i] for i in valid_b]
    hits_b_cf, _, _ = lm_b.eval_next_token([p.text for p in cf_ab], ids_b_cf, batch_size=batch_size * 2)
    both_cf_idx = np.where(hits_b_cf)[0].tolist()
    print(f"[B][P0] CounterFact shared both={len(both_cf_idx)} / {len(cf_ab)}", flush=True)

    rng0 = random.Random(SEED)
    seen_cf = [i for i in both_cf_idx if cf_ab[i].rel not in UNSEEN_CF_RELS]
    unseen_cf = [i for i in both_cf_idx if cf_ab[i].rel in UNSEEN_CF_RELS]
    rng0.shuffle(seen_cf)
    rng0.shuffle(unseen_cf)

    cf_train_idx = seen_cf[: min(700, len(seen_cf))]
    cf_pres_idx = seen_cf[min(700, len(seen_cf)) : min(850, len(seen_cf))]
    if len(cf_pres_idx) < 80:
        cf_pres_idx = seen_cf[-min(120, len(seen_cf)) :]
    cf_pres_texts = [cf_ab[i].text for i in cf_pres_idx]
    cf_pres_tids = [ids_b_cf[i] for i in cf_pres_idx]

    by_rel = defaultdict(list)
    for i in unseen_cf[:200]:
        by_rel[cf_ab[i].rel].append(i)
    unseen_pairs = []
    for _rel, idxs in sorted(by_rel.items()):
        if len(idxs) < 2:
            continue
        for j in range(len(idxs)):
            ai, bi = idxs[j], idxs[(j + 1) % len(idxs)]
            if cf_ab[ai].answer != cf_ab[bi].answer:
                unseen_pairs.append((ai, bi))
    unseen_pairs = unseen_pairs[:150]

    H_b_cf_tr = lm_b.extract_hidden_states(
        [cf_ab[i].text for i in cf_train_idx],
        layers=layers_b,
        char_spans=[cf_ab[i].subject_char_span for i in cf_train_idx],
        batch_size=batch_size,
    )
    diag_b_cf = representation_diagnostics(H_b_cf_tr[:, len(layers_b) // 2])
    cka_entity = linear_cka(H_a_cf_ab[cf_train_idx][:, len(layers_a) // 2], H_b_cf_tr[:, len(layers_b) // 2])
    print(f"[P0] B PR={diag_b_cf['participation_ratio']:.1f} | CKA_entity={cka_entity:.4f}", flush=True)

    maps_ent_unw, maps_ent_wh, maps_ent_shuf = {}, {}, {}
    for la, lb in lp:
        Xa = H_a_cf_ab[cf_train_idx][:, slot_a[la]]
        Yb = H_b_cf_tr[:, slot_b[lb]]
        maps_ent_unw[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0)
        maps_ent_wh[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.5, gamma_frac=0.05)
        maps_ent_shuf[lb] = WhitenedProcrustesMap(Xa, Yb, alpha=0.0, shuffle=True, seed=SEED + lb)

    p0_swaps = {}
    don_idx = [a_i for a_i, _ in unseen_pairs]
    rec_idx = [b_i for _, b_i in unseen_pairs]
    tgt_cf = [
        lm_b.answer_token_id(cf_ab[bi].text, cf_ab[ai].answer, prepend_space=True)
        for ai, bi in unseen_pairs
    ]
    keep0 = [k for k, t in enumerate(tgt_cf) if t >= 0]
    for mname, bank in [("unwhitened", maps_ent_unw), ("whitened_0.5", maps_ent_wh), ("shuffled", maps_ent_shuf)]:
        H_don_k = H_a_cf_ab[[don_idx[k] for k in keep0]]
        ops = {lb: bank[lb].map_states(H_don_k[:, slot_a[la]]) for la, lb in lp}
        hits, _ = lm_b.eval_patched(
            [cf_ab[rec_idx[k]].text for k in keep0],
            [tgt_cf[k] for k in keep0],
            ops,
            char_spans=[cf_ab[rec_idx[k]].subject_char_span for k in keep0],
            mask_subject_prefix=True,
            batch_size=16,
        )
        p0_swaps[mname] = {"ci": bootstrap_ci(hits), "hits": hits.astype(int).tolist()}
        ci = p0_swaps[mname]["ci"]
        print(f"  [P0 {mname:13s}] unseen entity swap = {ci['mean']*100:.1f}% [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}] (n={ci['n']})", flush=True)
    p0_p, p0_w, p0_l = exact_mcnemar_p(p0_swaps["whitened_0.5"]["hits"], p0_swaps["shuffled"]["hits"])

    # --- PHASE 1: BUG DETECTION CONTROL-FLOW ---
    bug_b_tids = [lm_b.answer_token_id(x.prompt, x.answer_token, prepend_space=False) for x in bug_te]
    hits_b_bug, _, _ = lm_b.eval_next_token([x.prompt for x in bug_te], bug_b_tids, batch_size=batch_size)
    acc_b_bug = float(hits_b_bug.mean())
    pos_bug = np.array([x.label == 1 for x in bug_te])
    print(
        f"[B][P1] bug_detect base acc={acc_b_bug*100:.1f}% "
        f"(pos={hits_b_bug[pos_bug].mean()*100:.1f}%, neg={hits_b_bug[~pos_bug].mean()*100:.1f}%)",
        flush=True,
    )
    H_b_bug_tr = lm_b.extract_hidden_states([x.prompt for x in bug_tr], layers=layers_b, batch_size=batch_size)
    u_b_bug = {}
    for lb in layers_b:
        hl = H_b_bug_tr[:, slot_b[lb]]
        d = hl[bug_tr_labels == 1].mean(0) - hl[bug_tr_labels == 0].mean(0)
        u_b_bug[lb] = d / (d.norm() + 1e-12)

    maps_proc = {
        lb: WhitenedProcrustesMap(H_a_bug_tr[:, slot_a[la]], H_b_bug_tr[:, slot_b[lb]], alpha=0.5)
        for la, lb in lp
    }
    cka_proc = linear_cka(H_a_bug_tr[:, len(layers_a) // 2], H_b_bug_tr[:, len(layers_b) // 2])
    mid_lb = lp[len(lp) // 2][1]
    pa_ent_proc = principal_angles(maps_ent_wh[mid_lb].M, maps_proc[mid_lb].M, k=32)
    rand_maps = {lb: random_orthogonal_map(d_a, d_b, seed=SEED + lb) for _, lb in lp}

    cos_ent, cos_proc, cos_shuf, cos_rand = [], [], [], []
    for la, lb in lp:
        ua, ub = u_a_bug[la], u_b_bug[lb]
        u_rn = ua @ rand_maps[lb]
        u_rn = u_rn / (u_rn.norm() + 1e-12)
        cos_ent.append(float((maps_ent_wh[lb].map_direction(ua) @ ub).item()))
        cos_proc.append(float((maps_proc[lb].map_direction(ua) @ ub).item()))
        cos_shuf.append(float((maps_ent_shuf[lb].map_direction(ua) @ ub).item()))
        cos_rand.append(float((u_rn @ ub).item()))
    print(
        f"[P1] cka_proc={cka_proc:.4f} | pa_ent_vs_proc={pa_ent_proc['mean_principal_angle_deg']:.1f} deg | "
        f"peak cos: ent={max(cos_ent):.3f} proc={max(cos_proc):.3f} shuf={max(cos_shuf):.3f} rand={max(cos_rand):.3f}",
        flush=True,
    )

    # Online counterfactual verdict flip on bug_detect
    partner_bug = [i + 1 if i % 2 == 0 else i - 1 for i in range(len(bug_te))]
    cf_bug_tids = [bug_b_tids[j] for j in partner_bug]
    H_a_bug_cf = H_a_bug_te[partner_bug]
    p1_cf = {}
    for mname, bank in [("R_entity", maps_ent_wh), ("R_proc", maps_proc), ("R_shuf", maps_ent_shuf)]:
        ops = {lb: bank[lb].map_states(H_a_bug_cf[:, slot_a[la]]) for la, lb in lp}
        h_cf, _ = lm_b.eval_patched([x.prompt for x in bug_te], cf_bug_tids, ops, batch_size=16)
        p1_cf[mname] = bootstrap_ci(h_cf)
        print(f"  [P1 CF flip {mname:8s}] = {p1_cf[mname]['mean']*100:.1f}%", flush=True)

    # Causal rank-1 ablation on bug_detect
    mid_band = lp[len(lp) // 4 : 3 * len(lp) // 4]
    p1_ablation = {}
    for bname, dbank in [
        ("native_uB", {lb: u_b_bug[lb] for _, lb in mid_band}),
        ("rotated_entity", {lb: maps_ent_wh[lb].map_direction(u_a_bug[la]) for la, lb in mid_band}),
        ("rotated_proc", {lb: maps_proc[lb].map_direction(u_a_bug[la]) for la, lb in mid_band}),
        ("shuffled", {lb: maps_ent_shuf[lb].map_direction(u_a_bug[la]) for la, lb in mid_band}),
    ]:
        p1_ablation[bname] = {}
        for alpha in (0.5, 1.0):
            snap = apply_direction_ablation(lm_b, dbank, alpha=alpha, targets=("mlp", "attn"))
            try:
                h_ab, _, _ = lm_b.eval_next_token([x.prompt for x in bug_te], bug_b_tids, batch_size=batch_size)
            finally:
                restore_weights(lm_b, snap)
            p1_ablation[bname][str(alpha)] = {
                "all": float(h_ab.mean()),
                "pos": float(h_ab[pos_bug].mean()),
                "neg": float(h_ab[~pos_bug].mean()),
            }

    # --- PHASE 2A: DISJOINT-VAR LINEAR EXECUTION ---
    ba_lin_tr, bb_lin_tr, _, _ = eval_trace_pairs(lm_b, lin_tr, batch_size=batch_size)
    ba_lin_te, bb_lin_te, bta_lin_te, btb_lin_te = eval_trace_pairs(lm_b, lin_te, batch_size=batch_size)
    print(
        f"\n[B][P2A] linear train={ba_lin_tr.mean()*100:.1f}%/{bb_lin_tr.mean()*100:.1f}% | "
        f"test={ba_lin_te.mean()*100:.1f}%/{bb_lin_te.mean()*100:.1f}%",
        flush=True,
    )

    tr_ok_a = np.where(ha_lin_tr & ba_lin_tr)[0].tolist()
    tr_ok_b = np.where(hb_lin_tr & bb_lin_tr)[0].tolist()
    H_b_lin_tr_a = lm_b.extract_hidden_states([lin_tr[i].prompt_a for i in tr_ok_a], layers=layers_b, batch_size=batch_size)
    H_b_lin_tr_b = lm_b.extract_hidden_states([lin_tr[i].prompt_b for i in tr_ok_b], layers=layers_b, batch_size=batch_size)
    X_lin = torch.cat([H_a_lin_tr_a[tr_ok_a], H_a_lin_tr_b[tr_ok_b]], dim=0)
    Y_lin = torch.cat([H_b_lin_tr_a, H_b_lin_tr_b], dim=0)
    cka_lin = linear_cka(X_lin[:, len(layers_a) // 2], Y_lin[:, len(layers_b) // 2])

    maps_code_unw, maps_code_wh, maps_code_shuf = {}, {}, {}
    for la, lb in lp:
        maps_code_unw[lb] = WhitenedProcrustesMap(X_lin[:, slot_a[la]], Y_lin[:, slot_b[lb]], alpha=0.0)
        maps_code_wh[lb] = WhitenedProcrustesMap(X_lin[:, slot_a[la]], Y_lin[:, slot_b[lb]], alpha=0.5)
        maps_code_shuf[lb] = WhitenedProcrustesMap(
            X_lin[:, slot_a[la]], Y_lin[:, slot_b[lb]], alpha=0.5, shuffle=True, seed=SEED + lb
        )
    pa_ent_code = principal_angles(maps_ent_wh[mid_lb].M, maps_code_wh[mid_lb].M, k=32)
    print(f"[P2A] anchors={len(X_lin)} | CKA_lin={cka_lin:.4f} | pa_ent_vs_code={pa_ent_code['mean_principal_angle_deg']:.1f} deg", flush=True)

    # Counterfactual linear swap (shared both)
    cf_lin_idx = np.where(ha_lin_te & hb_lin_te & ba_lin_te & bb_lin_te)[0].tolist()
    p2a_cf = {}
    for mname, bank in [("R_entity", maps_ent_wh), ("R_code_unw", maps_code_unw), ("R_code_wh", maps_code_wh), ("R_shuf", maps_code_shuf)]:
        ops = {lb: bank[lb].map_states(H_a_lin_te_b[cf_lin_idx][:, slot_a[la]]) for la, lb in lp}
        for mask in (False, True):
            key = f"{mname}_{'masked' if mask else 'unmasked'}"
            h, _ = lm_b.eval_patched(
                [lin_te[i].prompt_a for i in cf_lin_idx],
                [btb_lin_te[i] for i in cf_lin_idx],
                ops,
                mask_char_spans=[lin_te[i].mut_span_a for i in cf_lin_idx] if mask else None,
                batch_size=16,
            )
            p2a_cf[key] = {"ci": bootstrap_ci(h), "hits": h.astype(int).tolist()}
            print(f"  [P2A CF {key:20s}] = {p2a_cf[key]['ci']['mean']*100:5.1f}% (n={len(cf_lin_idx)})", flush=True)
    p2a_cf_p, p2a_cf_w, p2a_cf_l = exact_mcnemar_p(p2a_cf["R_code_wh_masked"]["hits"], p2a_cf["R_shuf_masked"]["hits"])

    # Linear missed-execution rescue (A right, B wrong) + track variant states for Phase 3 stacking
    lin_res_meta = []  # (side, idx, prompt, ans, vars, tid, H_orig, v1_txt, H_v1, v2_txt, H_v2)
    for i in np.where(ha_lin_te & (~ba_lin_te))[0].tolist():
        p = lin_te[i]
        lin_res_meta.append(
            ("a", i, p.prompt_a, p.answer_a, p.var_names, bta_lin_te[i], H_a_lin_te_a[i], lin_te_a_v1[i], H_a_lin_te_a_v1[i], lin_te_a_v2[i], H_a_lin_te_a_v2[i])
        )
    for i in np.where(hb_lin_te & (~bb_lin_te))[0].tolist():
        p = lin_te[i]
        lin_res_meta.append(
            ("b", i, p.prompt_b, p.answer_b, p.var_names, btb_lin_te[i], H_a_lin_te_b[i], lin_te_b_v1[i], H_a_lin_te_b_v1[i], lin_te_b_v2[i], H_a_lin_te_b_v2[i])
        )
    print(f"[P2A] linear missed-execution rescue (A right, B wrong): n={len(lin_res_meta)}", flush=True)
    p2a_res = {}
    if len(lin_res_meta) >= 10:
        H_res_lin = torch.stack([x[6] for x in lin_res_meta], dim=0)
        for mname, bank in [("R_entity", maps_ent_wh), ("R_code_unw", maps_code_unw), ("R_code_wh", maps_code_wh), ("R_shuf", maps_code_shuf)]:
            ops = {lb: bank[lb].map_states(H_res_lin[:, slot_a[la]]) for la, lb in lp}
            h, _ = lm_b.eval_patched([x[2] for x in lin_res_meta], [x[5] for x in lin_res_meta], ops, batch_size=16)
            p2a_res[mname] = {"ci": bootstrap_ci(h), "hits": h.astype(int).tolist()}
            print(f"  [P2A Rescue {mname:11s}] = {p2a_res[mname]['ci']['mean']*100:5.1f}%", flush=True)

    # --- PHASE 2B: OOD IF/ELSE BRANCHING ---
    ba_br_tr, bb_br_tr, _, _ = eval_trace_pairs(lm_b, br_tr, batch_size=batch_size)
    ba_br_te, bb_br_te, bta_br_te, btb_br_te = eval_trace_pairs(lm_b, br_te, batch_size=batch_size)
    print(
        f"\n[B][P2B] branch train={ba_br_tr.mean()*100:.1f}%/{bb_br_tr.mean()*100:.1f}% | "
        f"test={ba_br_te.mean()*100:.1f}%/{bb_br_te.mean()*100:.1f}%",
        flush=True,
    )

    br_ok_a = np.where(ha_br_tr & ba_br_tr)[0].tolist()
    br_ok_b = np.where(hb_br_tr & bb_br_tr)[0].tolist()
    if len(br_ok_a) + len(br_ok_b) < 40:
        br_ok_a = np.where(ha_br_tr)[0].tolist()
        br_ok_b = np.where(hb_br_tr)[0].tolist()

    p2b_summary = {"n_branch_anchors": len(br_ok_a) + len(br_ok_b)}
    maps_br_wh, maps_br_shuf = None, None
    br_res_meta = []
    if len(br_ok_a) + len(br_ok_b) >= 20:
        H_b_br_tr_a = lm_b.extract_hidden_states([br_tr[i].prompt_a for i in br_ok_a], layers=layers_b, batch_size=batch_size)
        H_b_br_tr_b = lm_b.extract_hidden_states([br_tr[i].prompt_b for i in br_ok_b], layers=layers_b, batch_size=batch_size)
        X_br = torch.cat([H_a_br_tr_a[br_ok_a], H_a_br_tr_b[br_ok_b]], dim=0)
        Y_br = torch.cat([H_b_br_tr_a, H_b_br_tr_b], dim=0)
        cka_br = linear_cka(X_br[:, len(layers_a) // 2], Y_br[:, len(layers_b) // 2])
        maps_br_wh, maps_br_shuf = {}, {}
        for la, lb in lp:
            maps_br_wh[lb] = WhitenedProcrustesMap(X_br[:, slot_a[la]], Y_br[:, slot_b[lb]], alpha=0.5)
            maps_br_shuf[lb] = WhitenedProcrustesMap(
                X_br[:, slot_a[la]], Y_br[:, slot_b[lb]], alpha=0.5, shuffle=True, seed=SEED + 7 + lb
            )
        pa_code_br = principal_angles(maps_code_wh[mid_lb].M, maps_br_wh[mid_lb].M, k=32)
        print(f"[P2B] branch anchors={len(X_br)} | CKA_branch={cka_br:.4f} | pa_code_vs_branch={pa_code_br['mean_principal_angle_deg']:.1f} deg", flush=True)

        cf_br_idx = np.where(ha_br_te & hb_br_te & ba_br_te & bb_br_te)[0].tolist()
        br_cf_mode = "shared_both"
        if len(cf_br_idx) < 20:
            cf_br_idx = np.where(ha_br_te & hb_br_te)[0].tolist()
            br_cf_mode = "donor_both"

        br_cf = {}
        if len(cf_br_idx) >= 10:
            for mname, bank in [("R_code_zeroshot", maps_code_wh), ("R_branch_wh", maps_br_wh), ("R_branch_shuf", maps_br_shuf)]:
                ops = {lb: bank[lb].map_states(H_a_br_te_b[cf_br_idx][:, slot_a[la]]) for la, lb in lp}
                for mask in (False, True):
                    key = f"{mname}_{'masked' if mask else 'unmasked'}"
                    h, _ = lm_b.eval_patched(
                        [br_te[i].prompt_a for i in cf_br_idx],
                        [btb_br_te[i] for i in cf_br_idx],
                        ops,
                        mask_char_spans=[br_te[i].mut_span_a for i in cf_br_idx] if mask else None,
                        batch_size=16,
                    )
                    br_cf[key] = {"ci": bootstrap_ci(h), "hits": h.astype(int).tolist()}
                    print(f"  [P2B CF {key:24s}] = {br_cf[key]['ci']['mean']*100:5.1f}% (n={len(cf_br_idx)}, {br_cf_mode})", flush=True)

        for i in np.where(ha_br_te & (~ba_br_te))[0].tolist():
            p = br_te[i]
            br_res_meta.append(("a", i, p.prompt_a, p.answer_a, p.var_names, bta_br_te[i], H_a_br_te_a[i]))
        for i in np.where(hb_br_te & (~bb_br_te))[0].tolist():
            p = br_te[i]
            br_res_meta.append(("b", i, p.prompt_b, p.answer_b, p.var_names, btb_br_te[i], H_a_br_te_b[i]))
        print(f"[P2B] branch missed-execution rescue (A right, B wrong): n={len(br_res_meta)}", flush=True)

        br_res = {}
        if len(br_res_meta) >= 10:
            H_res_br = torch.stack([x[6] for x in br_res_meta], dim=0)
            for mname, bank in [("R_code_zeroshot", maps_code_wh), ("R_branch_wh", maps_br_wh), ("R_branch_shuf", maps_br_shuf)]:
                ops = {lb: bank[lb].map_states(H_res_br[:, slot_a[la]]) for la, lb in lp}
                h, _ = lm_b.eval_patched([x[2] for x in br_res_meta], [x[5] for x in br_res_meta], ops, batch_size=16)
                br_res[mname] = {"ci": bootstrap_ci(h), "hits": h.astype(int).tolist()}
                print(f"  [P2B Rescue {mname:15s}] = {br_res[mname]['ci']['mean']*100:5.1f}%", flush=True)

        p2b_summary.update(
            {
                "cka_branch": cka_br,
                "principal_angles_code_vs_branch": pa_code_br,
                "cf_mode": br_cf_mode,
                "cf_n": len(cf_br_idx),
                "cf_results": {k: v["ci"] for k, v in br_cf.items()},
                "rescue_n": len(br_res_meta),
                "rescue_results": {k: v["ci"] for k, v in br_res.items()},
            }
        )

    # --- PHASE 3: PERMANENT WOODBURY IMPRINTING (lambda sweep + W_down vs W_o + stacked multi-variant) ---
    def run_phase3_block(block_name: str, items_meta, maps_bank, pres_code_texts, pres_code_tids, bg_texts, allow_stacked: bool):
        m = min(60, len(items_meta))
        if m < 15:
            return {"skipped": True, "reason": f"only {len(items_meta)} missed items"}
        print(f"\n=== PHASE 3 [{block_name}] (m={m}, pres_code={len(pres_code_texts)}, pres_cf={len(cf_pres_texts)}, bg={len(bg_texts)}) ===", flush=True)
        sub = items_meta[:m]
        ed_texts = [x[2] for x in sub]
        ed_ans = [x[3] for x in sub]
        ed_vars = [x[4] for x in sub]
        ed_tids = [x[5] for x in sub]
        H_ed = torch.stack([x[6] for x in sub], dim=0)

        ren_texts = [rename_code_variants(t, vs, n_variants=1, seed=999 + i)[0] for i, (t, vs) in enumerate(zip(ed_texts, ed_vars))]
        ren_tids = [lm_b.answer_token_id(t, a, prepend_space=False) for t, a in zip(ren_texts, ed_ans)]

        K_bg_mlp = extract_multi_keys(lm_b, bg_texts, layers_b, target="mlp", batch_size=batch_size)
        K_bg_attn = extract_multi_keys(lm_b, bg_texts, layers_b, target="attn", batch_size=batch_size)

        tgt_H = {lb: maps_bank[lb].map_states(H_ed[:, slot_a[la]]) for la, lb in lp}
        perm = list(range(m))
        random.Random(SEED).shuffle(perm)
        tgt_H_shuf = {lb: tgt_H[lb][perm] for lb in layers_b}

        # Stacked multi-variant: stack (orig, v1, v2) -> 3*m rows, each paired with its own rotated donor state!
        stacked_texts, stacked_tgt_H = None, None
        if allow_stacked:
            stacked_texts = ed_texts + [x[7] for x in sub] + [x[9] for x in sub]
            H_st = torch.cat(
                [H_ed, torch.stack([x[8] for x in sub], dim=0), torch.stack([x[10] for x in sub], dim=0)],
                dim=0,
            )
            stacked_tgt_H = {lb: maps_bank[lb].map_states(H_st[:, slot_a[la]]) for la, lb in lp}

        base_ex, _, _ = lm_b.eval_next_token(ed_texts, ed_tids, batch_size=batch_size)
        base_rn, _, _ = lm_b.eval_next_token(ren_texts, ren_tids, batch_size=batch_size)
        print(f"  [Untouched B] exact={base_ex.mean()*100:.1f}%, renamed={base_rn.mean()*100:.1f}%", flush=True)

        configs = [
            ("mlp_lam5", "mlp", ed_texts, tgt_H, 5.0, 0.8),
            ("mlp_lam25", "mlp", ed_texts, tgt_H, 25.0, 0.8),
            ("mlp_lam100", "mlp", ed_texts, tgt_H, 100.0, 0.8),
            ("mlp_lam250", "mlp", ed_texts, tgt_H, 250.0, 0.8),
            ("attn_lam25", "attn", ed_texts, tgt_H, 25.0, 0.8),
            ("both_lam25", "both", ed_texts, tgt_H, 25.0, 0.8),
            ("shuf_lam25", "mlp", ed_texts, tgt_H_shuf, 25.0, 0.8),
            ("shuf_lam100", "mlp", ed_texts, tgt_H_shuf, 100.0, 0.8),
        ]
        if allow_stacked and stacked_texts is not None:
            configs.insert(4, ("mlp_stacked_lam25", "mlp", stacked_texts, stacked_tgt_H, 25.0, 0.8))
            configs.insert(5, ("mlp_stacked_lam100", "mlp", stacked_texts, stacked_tgt_H, 100.0, 0.8))

        abls = {}
        for cname, mode, e_txt, t_H, lam_v, beta_v in configs:
            snap = None
            try:
                snap = woodbury_consolidate(
                    lm_b,
                    edit_texts=e_txt,
                    target_H_by_layer=t_H,
                    K_bg_mlp_by_layer=K_bg_mlp,
                    K_bg_attn_by_layer=K_bg_attn,
                    edit_layers=layers_b,
                    mode=mode,
                    lam=lam_v,
                    beta=beta_v,
                    eye_frac=0.05,
                )
                h_ex, _, _ = lm_b.eval_next_token(ed_texts, ed_tids, batch_size=batch_size)
                h_rn, _, _ = lm_b.eval_next_token(ren_texts, ren_tids, batch_size=batch_size)
                h_pc, _, _ = lm_b.eval_next_token(pres_code_texts, pres_code_tids, batch_size=batch_size)
                h_cf, _, _ = lm_b.eval_next_token(cf_pres_texts, cf_pres_tids, batch_size=batch_size * 2)
                abls[cname] = {
                    "exact": bootstrap_ci(h_ex),
                    "renamed": bootstrap_ci(h_rn),
                    "preserve_code": bootstrap_ci(h_pc),
                    "preserve_cf": bootstrap_ci(h_cf),
                    "exact_hits": h_ex.astype(int).tolist(),
                }
                print(
                    f"  [{cname:19s}] exact={h_ex.mean()*100:5.1f}% | ren={h_rn.mean()*100:5.1f}% | "
                    f"pres_code={h_pc.mean()*100:5.1f}% | pres_cf={h_cf.mean()*100:5.1f}%",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [{cname:19s}] FAILED: {exc}", flush=True)
                abls[cname] = {"error": str(exc)}
            finally:
                if snap is not None:
                    restore_weights(lm_b, snap)

        mcn = {}
        for ka, kb, lbl in [
            ("mlp_lam25", "shuf_lam25", "mlp25_vs_shuf25"),
            ("mlp_lam100", "shuf_lam100", "mlp100_vs_shuf100"),
            ("attn_lam25", "shuf_lam25", "attn25_vs_shuf25"),
            ("mlp_stacked_lam100", "shuf_lam100", "stacked100_vs_shuf100"),
        ]:
            if "exact_hits" in abls.get(ka, {}) and "exact_hits" in abls.get(kb, {}):
                p, w, l = exact_mcnemar_p(abls[ka]["exact_hits"], abls[kb]["exact_hits"])
                mcn[lbl] = {"p": p, "win": w, "lose": l}
                print(f"  [McNemar {lbl:22s}] p={p:.2e} ({w}/{l})", flush=True)

        return {
            "skipped": False,
            "m": m,
            "base_exact": float(base_ex.mean()),
            "base_renamed": float(base_rn.mean()),
            "ablations": {
                k: ({mk: v[mk] for mk in ("exact", "renamed", "preserve_code", "preserve_cf")} if "exact" in v else v)
                for k, v in abls.items()
            },
            "mcnemar": mcn,
        }

    # Background pool: 200 linear train + 200 CounterFact train (protects BOTH code and general knowledge!)
    bg_lin = [lin_tr[i].prompt_a for i in range(180)] + [cf_ab[i].text for i in cf_train_idx[:200]]
    pres_lin_idx = np.where(ba_lin_te)[0].tolist()[:120]
    p3_lin = run_phase3_block(
        "linear",
        lin_res_meta,
        maps_code_wh,
        [lin_te[i].prompt_a for i in pres_lin_idx],
        [bta_lin_te[i] for i in pres_lin_idx],
        bg_lin,
        allow_stacked=True,
    )

    p3_br = {"skipped": True}
    if maps_br_wh is not None and len(br_res_meta) >= 20:
        bg_br = [br_tr[i].prompt_a for i in range(180)] + [cf_ab[i].text for i in cf_train_idx[:200]]
        pres_br_idx = np.where(ba_br_te)[0].tolist()[:120]
        if len(pres_br_idx) < 20:
            pres_br_idx = pres_lin_idx
            pres_br_txts = [lin_te[i].prompt_a for i in pres_br_idx]
            pres_br_tids = [bta_lin_te[i] for i in pres_br_idx]
        else:
            pres_br_txts = [br_te[i].prompt_a for i in pres_br_idx]
            pres_br_tids = [bta_br_te[i] for i in pres_br_idx]
        p3_br = run_phase3_block(
            "ood_branch",
            br_res_meta,
            maps_br_wh,
            pres_br_txts,
            pres_br_tids,
            bg_br,
            allow_stacked=False,
        )

    lm_b.free()
    elapsed = round(time.time() - t0, 1)
    summary = {
        "tag": tag,
        "gpu": gpu_name,
        "model_a": model_a,
        "model_b": model_b,
        "dims": {"d_a": d_a, "d_ff_a": d_ff_a, "L_a": n_layers_a, "d_b": d_b, "d_ff_b": d_ff_b, "L_b": n_layers_b},
        "phase0": {
            "sink_report_a": sink_report_a,
            "diag_b": diag_b_cf,
            "cka_entity": cka_entity,
            "n_shared": len(both_cf_idx),
            "swaps": {k: v["ci"] for k, v in p0_swaps.items()},
            "mcnemar_wh_vs_shuf": {"p": p0_p, "win": p0_w, "lose": p0_l},
        },
        "phase1": {
            "acc_a_bug": acc_a_bug,
            "acc_b_bug": acc_b_bug,
            "cka_proc": cka_proc,
            "principal_angles_entity_vs_proc": pa_ent_proc,
            "peak_cos": {"entity": max(cos_ent), "proc": max(cos_proc), "shuf": max(cos_shuf), "rand": max(cos_rand)},
            "cos_by_layer": {"layers_b": layers_b, "entity": cos_ent, "proc": cos_proc, "shuf": cos_shuf, "rand": cos_rand},
            "cf_flip": p1_cf,
            "causal_ablation": p1_ablation,
        },
        "phase2a_linear": {
            "acc_a": {"train": [float(ha_lin_tr.mean()), float(hb_lin_tr.mean())], "test": [float(ha_lin_te.mean()), float(hb_lin_te.mean())]},
            "acc_b": {"train": [float(ba_lin_tr.mean()), float(bb_lin_tr.mean())], "test": [float(ba_lin_te.mean()), float(bb_lin_te.mean())]},
            "cka_lin": cka_lin,
            "principal_angles_entity_vs_code": pa_ent_code,
            "cf_n": len(cf_lin_idx),
            "cf_results": {k: v["ci"] for k, v in p2a_cf.items()},
            "cf_mcnemar_masked": {"p": p2a_cf_p, "win": p2a_cf_w, "lose": p2a_cf_l},
            "rescue_n": len(lin_res_meta),
            "rescue_results": {k: v["ci"] for k, v in p2a_res.items()},
        },
        "phase2b_branch": {
            "acc_a": {"train": [float(ha_br_tr.mean()), float(hb_br_tr.mean())], "test": [float(ha_br_te.mean()), float(hb_br_te.mean())]},
            "acc_b": {"train": [float(ba_br_tr.mean()), float(bb_br_tr.mean())], "test": [float(ba_br_te.mean()), float(bb_br_te.mean())]},
            **p2b_summary,
        },
        "phase3_linear": p3_lin,
        "phase3_branch": p3_br,
        "elapsed_sec": elapsed,
    }
    out_file = out_dir / f"scale_{tag}_summary.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSAVED {out_file} in {elapsed}s", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="both", choices=["7b_8b", "14b_13b", "both"])
    ap.add_argument("--out-dir", default="/workspace/results")
    ap.add_argument("--cf-path", default="/workspace/counterfact.json")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--clear-hf-cache", action="store_true")
    args = ap.parse_args()

    pairs_to_run = ["7b_8b", "14b_13b"] if args.pair == "both" else [args.pair]
    for tag in pairs_to_run:
        ma, mb = PRESETS[tag]
        bsz = args.batch_size if tag == "7b_8b" else min(args.batch_size, 16)
        run_pair(tag, ma, mb, Path(args.out_dir), Path(args.cf_path), batch_size=bsz)
        if args.clear_hf_cache:
            import shutil

            hf_hub = Path.home() / ".cache/huggingface/hub"
            if hf_hub.exists():
                print(f"Clearing HF cache at {hf_hub} before next pair...", flush=True)
                shutil.rmtree(hf_hub, ignore_errors=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
