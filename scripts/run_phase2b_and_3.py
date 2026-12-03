"""Standalone Phase 2B + Phase 3 runner: disjoint-variable Python execution tracking & Woodbury imprinting.

Tests on Qwen2.5-Coder-3B-Instruct -> Llama-3.2-3B-Instruct (3-variable straight-line execution
where Model A hits ~97% and Model B hits ~60%):
  1. Counterfactual state swap on held-out disjoint-variable pairs (both models solve both sides),
     unmasked vs KV-masked, R_code (unwhitened & whitened) vs shuffled control.
  2. Online missed-execution rescue on held-out disjoint-variable programs Model A solves and B misses.
  3. Permanent Woodbury null-space imprinting (donor completely unplugged) comparing:
     W_down only (MLP) vs W_o only (Attention) vs Joint (W_down + W_o), plus single-phrasing vs
     5-variant variable-renamed key averaging, and unrelated held-out preservation.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from platos_circuits.datasets import _make_linear_pair, rename_code_variants
from platos_circuits.geometry import WhitenedProcrustesMap, linear_cka, paired_layers
from platos_circuits.lm import LM
from platos_circuits.stats import bootstrap_ci, exact_mcnemar_p
from platos_circuits.woodbury import restore_weights, woodbury_consolidate

MODEL_A = "Qwen/Qwen2.5-Coder-3B-Instruct"
MODEL_B = "unsloth/Llama-3.2-3B-Instruct"
SEED = 20261203


def eval_pairs(lm: LM, pairs):
    pa, pb = [x.prompt_a for x in pairs], [x.prompt_b for x in pairs]
    ta = [lm.answer_token_id(x.prompt_a, x.answer_a, prepend_space=False) for x in pairs]
    tb = [lm.answer_token_id(x.prompt_b, x.answer_b, prepend_space=False) for x in pairs]
    assert all(t >= 0 for t in ta) and all(t >= 0 for t in tb), "Non-single-token digit!"
    ha, _, _ = lm.eval_next_token(pa, ta, batch_size=32)
    hb, _, _ = lm.eval_next_token(pb, tb, batch_size=32)
    return ha, hb, ta, tb


def main(out_path: Path = Path("/content/phase2b_and_3_summary.json")) -> dict:
    t0 = time.time()
    print(f"=== PHASE 2B + 3 STANDALONE | GPU={torch.cuda.get_device_name(0)} ===", flush=True)

    rng = random.Random(SEED)
    tr_pools = [("a", "b", "c"), ("x", "y", "z"), ("u", "v", "w")]
    te_pools = [("p", "q", "r"), ("m", "n", "k"), ("d", "e", "f")]
    tr_pairs = [_make_linear_pair(rng, i, rng.choice(tr_pools)) for i in range(180)]
    te_pairs = [_make_linear_pair(rng, 1000 + i, rng.choice(te_pools)) for i in range(180)]

    # 1. Model A
    lm_a = LM(MODEL_A, name="qwen_coder_3b", sink_mode="nl_bos", dtype=torch.float16)
    n_layers_a = lm_a.n_layers
    ha_tr, hb_tr, _, _ = eval_pairs(lm_a, tr_pairs)
    ha_te, hb_te, _, _ = eval_pairs(lm_a, te_pairs)
    print(
        f"[A] train={ha_tr.mean()*100:.1f}%/{hb_tr.mean()*100:.1f}% | "
        f"test={ha_te.mean()*100:.1f}%/{hb_te.mean()*100:.1f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )
    # Extract all needed layers for Model B (28 layers) depth-matched to A (36 layers)
    lp = paired_layers(n_layers_a, 28, frac_low=0.20, frac_high=0.80)
    layers_a = sorted({la for la, _ in lp})
    layers_b = sorted({lb for _, lb in lp})
    slot_a = {l: i for i, l in enumerate(layers_a)}
    slot_b = {l: i for i, l in enumerate(layers_b)}

    H_a_tr_a = lm_a.extract_hidden_states([x.prompt_a for x in tr_pairs], layers=layers_a, batch_size=32)
    H_a_tr_b = lm_a.extract_hidden_states([x.prompt_b for x in tr_pairs], layers=layers_a, batch_size=32)
    H_a_te_a = lm_a.extract_hidden_states([x.prompt_a for x in te_pairs], layers=layers_a, batch_size=32)
    H_a_te_b = lm_a.extract_hidden_states([x.prompt_b for x in te_pairs], layers=layers_a, batch_size=32)
    lm_a.free()
    print(f"[A] Extracted hidden states & freed VRAM ({time.time()-t0:.1f}s)", flush=True)

    # 2. Model B
    lm_b = LM(MODEL_B, name="llama_3b", sink_mode="nl_bos", dtype=torch.float16)
    assert lm_b.n_layers == 28
    ba_tr, bb_tr, _, _ = eval_pairs(lm_b, tr_pairs)
    ba_te, bb_te, bta_te, btb_te = eval_pairs(lm_b, te_pairs)
    print(
        f"[B] train={ba_tr.mean()*100:.1f}%/{bb_tr.mean()*100:.1f}% | "
        f"test={ba_te.mean()*100:.1f}%/{bb_te.mean()*100:.1f}% ({time.time()-t0:.1f}s)",
        flush=True,
    )

    tr_ok_a = np.where(ha_tr & ba_tr)[0].tolist()
    tr_ok_b = np.where(hb_tr & bb_tr)[0].tolist()
    H_b_tr_a = lm_b.extract_hidden_states([tr_pairs[i].prompt_a for i in tr_ok_a], layers=layers_b, batch_size=32)
    H_b_tr_b = lm_b.extract_hidden_states([tr_pairs[i].prompt_b for i in tr_ok_b], layers=layers_b, batch_size=32)

    X_code = torch.cat([H_a_tr_a[tr_ok_a], H_a_tr_b[tr_ok_b]], dim=0)
    Y_code = torch.cat([H_b_tr_a, H_b_tr_b], dim=0)
    cka_lin = linear_cka(X_code[:, len(layers_a) // 2], Y_code[:, len(layers_b) // 2])
    print(f"[P2B] Anchors={len(X_code)}, CKA={cka_lin:.4f}", flush=True)

    maps_unw, maps_wh, maps_shuf = {}, {}, {}
    for la, lb in lp:
        maps_unw[lb] = WhitenedProcrustesMap(X_code[:, slot_a[la]], Y_code[:, slot_b[lb]], alpha=0.0)
        maps_wh[lb] = WhitenedProcrustesMap(X_code[:, slot_a[la]], Y_code[:, slot_b[lb]], alpha=0.5)
        maps_shuf[lb] = WhitenedProcrustesMap(
            X_code[:, slot_a[la]], Y_code[:, slot_b[lb]], alpha=0.5, shuffle=True, seed=42 + lb
        )

    # 2a. Held-out counterfactual state swap (both A & B right on both sides)
    cf_idx = np.where(ha_te & hb_te & ba_te & bb_te)[0].tolist()
    print(f"[P2B] Held-out counterfactual swap pairs: n={len(cf_idx)}", flush=True)
    cf_texts = [te_pairs[i].prompt_a for i in cf_idx]
    cf_spans = [te_pairs[i].mut_span_a for i in cf_idx]
    cf_tgts = [btb_te[i] for i in cf_idx]
    H_a_cf = H_a_te_b[cf_idx]

    cf_out = {}
    for mname, bank in [("R_code_unw", maps_unw), ("R_code_wh", maps_wh), ("R_shuf", maps_shuf)]:
        ops = {lb: bank[lb].map_states(H_a_cf[:, slot_a[la]]) for la, lb in lp}
        for mask in (False, True):
            key = f"{mname}_{'masked' if mask else 'unmasked'}"
            hits, _ = lm_b.eval_patched(
                cf_texts, cf_tgts, ops, mask_char_spans=cf_spans if mask else None, batch_size=16
            )
            ci = bootstrap_ci(hits)
            cf_out[key] = {"ci": ci, "hits": hits.astype(int).tolist()}
            print(f"  [CF {key:19s}] flip = {ci['mean']*100:5.1f}% [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}]", flush=True)

    p_cf_m, w_cf_m, l_cf_m = exact_mcnemar_p(cf_out["R_code_wh_masked"]["hits"], cf_out["R_shuf_masked"]["hits"])
    p_cf_u, w_cf_u, l_cf_u = exact_mcnemar_p(cf_out["R_code_wh_unmasked"]["hits"], cf_out["R_shuf_unmasked"]["hits"])
    print(f"[P2B] CF McNemar masked p={p_cf_m:.2e} ({w_cf_m}/{l_cf_m}) | unmasked p={p_cf_u:.2e} ({w_cf_u}/{l_cf_u})", flush=True)

    # 2b. Held-out missed-execution rescue (A right, B wrong)
    res_items, res_H, res_tgts = [], [], []
    for i in np.where(ha_te & (~ba_te))[0].tolist():
        res_items.append(("a", te_pairs[i]))
        res_H.append(H_a_te_a[i])
        res_tgts.append(bta_te[i])
    for i in np.where(hb_te & (~bb_te))[0].tolist():
        res_items.append(("b", te_pairs[i]))
        res_H.append(H_a_te_b[i])
        res_tgts.append(btb_te[i])

    H_a_res = torch.stack(res_H, dim=0)
    res_texts = [p.prompt_a if s == "a" else p.prompt_b for s, p in res_items]
    print(f"[P2B] Held-out missed-execution rescue (A right, B wrong): n={len(res_items)}", flush=True)

    res_out = {}
    for mname, bank in [("R_code_unw", maps_unw), ("R_code_wh", maps_wh), ("R_shuf", maps_shuf)]:
        ops = {lb: bank[lb].map_states(H_a_res[:, slot_a[la]]) for la, lb in lp}
        hits, _ = lm_b.eval_patched(res_texts, res_tgts, ops, batch_size=16)
        ci = bootstrap_ci(hits)
        res_out[mname] = {"ci": ci, "hits": hits.astype(int).tolist()}
        print(f"  [Rescue {mname:11s}] acc = {ci['mean']*100:5.1f}% [{ci['lo']*100:.1f}, {ci['hi']*100:.1f}]", flush=True)

    p_res, w_res, l_res = exact_mcnemar_p(res_out["R_code_wh"]["hits"], res_out["R_shuf"]["hits"])
    print(f"[P2B] Rescue McNemar R_code_wh vs R_shuf: p={p_res:.2e} ({w_res}/{l_res})", flush=True)

    # 3. Phase 3: Permanent Woodbury null-space imprinting (W_down vs W_o vs Joint + variable renaming)
    cf_gain = max(
        cf_out["R_code_wh_masked"]["ci"]["mean"] - cf_out["R_shuf_masked"]["ci"]["mean"],
        cf_out["R_code_wh_unmasked"]["ci"]["mean"] - cf_out["R_shuf_unmasked"]["ci"]["mean"],
    )
    res_gain = res_out["R_code_wh"]["ci"]["mean"] - res_out["R_shuf"]["ci"]["mean"]
    p3_out = {"skipped": True, "cf_gain": cf_gain, "res_gain": res_gain}

    if (cf_gain >= 0.15 or res_gain >= 0.15) and len(res_items) >= 20:
        print(f"\n=== PHASE 3: PERMANENT WOODBURY IMPRINT (cf_gain={cf_gain*100:+.1f}pp, res_gain={res_gain*100:+.1f}pp) ===", flush=True)
        m = min(80, len(res_items))
        edit_items = res_items[:m]
        edit_texts = [p.prompt_a if s == "a" else p.prompt_b for s, p in edit_items]
        edit_answers = [p.answer_a if s == "a" else p.answer_b for s, p in edit_items]
        edit_vars = [p.var_names for _, p in edit_items]
        edit_tgts = res_tgts[:m]
        H_a_ed = H_a_res[:m]

        ren_texts = [
            rename_code_variants(t, vs, n_variants=1, seed=999 + i)[0]
            for i, (t, vs) in enumerate(zip(edit_texts, edit_vars))
        ]
        ren_tgts = [lm_b.answer_token_id(t, a, prepend_space=False) for t, a in zip(ren_texts, edit_answers)]
        vgroups = [
            [t] + rename_code_variants(t, vs, n_variants=4, seed=100 + i)
            for i, (t, vs) in enumerate(zip(edit_texts, edit_vars))
        ]

        pres_idx = np.where(ba_te)[0].tolist()
        pres_texts = [te_pairs[i].prompt_a for i in pres_idx]
        pres_tgts = [bta_te[i] for i in pres_idx]
        bg_texts = [tr_pairs[i].prompt_a for i in range(180)] + [tr_pairs[i].prompt_b for i in range(70)]

        # Extract background keys for all layers in ONE pass per target (18x faster than per-layer loops)
        def extract_multi_keys(lm: LM, texts, layers, target: str, batch_size: int = 32):
            d_in = lm.d_ff if target == "mlp" else lm.d_attn_in
            out = {l: torch.empty((len(texts), d_in), dtype=torch.float32) for l in layers}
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
                        mod = lm.blocks[l_idx].mlp.down_proj if target == "mlp" else lm.blocks[l_idx].self_attn.o_proj
                        handles.append(mod.register_forward_pre_hook(make_pre(l_idx)))
                    with torch.inference_mode():
                        lm.model.model(**enc, use_cache=False)
                finally:
                    for hd in handles:
                        hd.remove()
            return out

        print("[P3] Extracting background keys (MLP + Attn, 1 pass each)...", flush=True)
        K_bg_mlp = extract_multi_keys(lm_b, bg_texts, layers_b, target="mlp", batch_size=32)
        K_bg_attn = extract_multi_keys(lm_b, bg_texts, layers_b, target="attn", batch_size=32)
        print(f"[P3] Background keys ready ({time.time()-t0:.1f}s)", flush=True)

        target_H = {lb: maps_wh[lb].map_states(H_a_ed[:, slot_a[la]]) for la, lb in lp}
        perm = list(range(m))
        random.Random(42).shuffle(perm)
        target_H_shuf = {lb: target_H[lb][perm] for lb in layers_b}

        base_ex, _, _ = lm_b.eval_next_token(edit_texts, edit_tgts, batch_size=32)
        base_rn, _, _ = lm_b.eval_next_token(ren_texts, ren_tgts, batch_size=32)
        print(
            f"[P3] Untouched B: m={m}, exact={base_ex.mean()*100:.1f}%, "
            f"renamed={base_rn.mean()*100:.1f}%, pres_n={len(pres_texts)}",
            flush=True,
        )

        abls = {}
        for cname, mode, tgt_H, vg, lam_v, beta_v in [
            ("mlp_single_lam5",   "mlp",  target_H,      None,    5.0,  0.8),
            ("mlp_single_lam25",  "mlp",  target_H,      None,    25.0, 0.8),
            ("attn_single_lam5",  "attn", target_H,      None,    5.0,  0.8),
            ("both_single_lam5",  "both", target_H,      None,    5.0,  0.8),
            ("mlp_multivar_lam25","mlp",  target_H,      vgroups, 25.0, 0.5),
            ("mlp_shuffled_lam5", "mlp",  target_H_shuf, None,    5.0,  0.8),
            ("mlp_shuffled_lam25","mlp",  target_H_shuf, None,    25.0, 0.8),
        ]:
            print(f"[P3] Running ablation: {cname} (mode={mode}, lam={lam_v}, beta={beta_v})...", flush=True)
            snap = None
            try:
                snap = woodbury_consolidate(
                    lm_b,
                    edit_texts=edit_texts,
                    target_H_by_layer=tgt_H,
                    K_bg_mlp_by_layer=K_bg_mlp,
                    K_bg_attn_by_layer=K_bg_attn,
                    edit_layers=layers_b,
                    mode=mode,
                    lam=lam_v,
                    beta=beta_v,
                    eye_frac=0.05,
                    variant_text_groups=vg,
                )
                h_ex, _, _ = lm_b.eval_next_token(edit_texts, edit_tgts, batch_size=32)
                h_rn, _, _ = lm_b.eval_next_token(ren_texts, ren_tgts, batch_size=32)
                h_pr, _, _ = lm_b.eval_next_token(pres_texts, pres_tgts, batch_size=32)
                abls[cname] = {
                    "exact": bootstrap_ci(h_ex),
                    "renamed": bootstrap_ci(h_rn),
                    "preserve": bootstrap_ci(h_pr),
                    "exact_hits": h_ex.astype(int).tolist(),
                    "renamed_hits": h_rn.astype(int).tolist(),
                }
                print(
                    f"  [{cname:19s}] exact={h_ex.mean()*100:5.1f}% | "
                    f"renamed={h_rn.mean()*100:5.1f}% | preserve={h_pr.mean()*100:5.1f}%",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [{cname:19s}] FAILED: {exc}", flush=True)
                abls[cname] = {"error": str(exc)}
            finally:
                if snap is not None:
                    restore_weights(lm_b, snap)

        mcn = {}
        for k_a, k_b, label in [
            ("mlp_single_lam5", "mlp_shuffled_lam5", "mlp5_vs_shuf5"),
            ("mlp_single_lam25", "mlp_shuffled_lam25", "mlp25_vs_shuf25"),
            ("attn_single_lam5", "mlp_shuffled_lam5", "attn5_vs_shuf5"),
            ("both_single_lam5", "mlp_single_lam5", "both5_vs_mlp5"),
        ]:
            if "exact_hits" in abls.get(k_a, {}) and "exact_hits" in abls.get(k_b, {}):
                p, w, l = exact_mcnemar_p(abls[k_a]["exact_hits"], abls[k_b]["exact_hits"])
                mcn[label] = {"p": p, "win": w, "lose": l}
                print(f"[P3] McNemar {label:16s}: p={p:.2e} ({w}/{l})", flush=True)
        p3_out = {
            "skipped": False,
            "m": m,
            "n_preserve": len(pres_texts),
            "n_bg": len(bg_texts),
            "base_exact": float(base_ex.mean()),
            "base_renamed": float(base_rn.mean()),
            "ablations": {
                k: ({mk: v[mk] for mk in ("exact", "renamed", "preserve")} if "exact" in v else v)
                for k, v in abls.items()
            },
            "mcnemar": mcn,
        }

    lm_b.free()
    summary = {
        "model_a": MODEL_A,
        "model_b": MODEL_B,
        "acc_a": {"train": [float(ha_tr.mean()), float(hb_tr.mean())], "test": [float(ha_te.mean()), float(hb_te.mean())]},
        "acc_b": {"train": [float(ba_tr.mean()), float(bb_tr.mean())], "test": [float(ba_te.mean()), float(bb_te.mean())]},
        "cka_lin": cka_lin,
        "cf_n": len(cf_idx),
        "cf_results": {k: v["ci"] for k, v in cf_out.items()},
        "cf_mcnemar_masked": {"p": p_cf_m, "win": w_cf_m, "lose": l_cf_m},
        "cf_mcnemar_unmasked": {"p": p_cf_u, "win": w_cf_u, "lose": l_cf_u},
        "rescue_n": len(res_items),
        "rescue_results": {k: v["ci"] for k, v in res_out.items()},
        "rescue_mcnemar": {"p": p_res, "win": w_res, "lose": l_res},
        "phase3": p3_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"SAVED {out_path} in {summary['elapsed_sec']}s", flush=True)
    return summary


if __name__ == "__main__":
    main()
