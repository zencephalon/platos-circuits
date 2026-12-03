"""Closed-form weight editors: rank-1 direction ablation and Woodbury null-space imprinting."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


@torch.inference_mode()
def remove_direction(W: torch.Tensor, u: torch.Tensor, alpha: float = 0.05) -> torch.Tensor:
    """Rank-1 direction ablation from Fan et al. (2026): W <- W - alpha * u u^T W.

    W has shape [d_out, d_in]; u has shape [d_out].
    """
    orig_dtype = W.dtype
    Wf = W.float()
    uf = u.to(device=W.device, dtype=torch.float32)
    uf = uf / (uf.norm() + 1e-12)
    proj = uf @ Wf  # [d_in]
    out = Wf - float(alpha) * torch.outer(uf, proj)
    return out.to(dtype=orig_dtype)


@torch.inference_mode()
def solve_woodbury_update(
    K_edit: torch.Tensor,
    residual_gap: torch.Tensor,
    K_bg: torch.Tensor,
    lam: float = 5.0,
    eye_frac: float = 0.05,
    device: Optional[str] = None,
) -> torch.Tensor:
    """Exact closed-form Woodbury push-through null-space solver.

    Minimizes:
        ||dW K_edit^T - R||_F^2 + lam ||dW B_bg||_F^2 + mu ||dW||_F^2

    Args:
        K_edit: [m, d_in] edit keys (row per example).
        residual_gap: [m, d_out] desired residual delta (typically beta * (H_tgt - H_curr)).
        K_bg: [N_bg, d_in] unrelated background keys to keep in the approximate null space.
        lam: Null-space preservation weight.
        eye_frac: Scale-invariant ridge fraction relative to mean background energy.

    Returns:
        dW: [d_out, d_in] weight update tensor in float32 on CPU.
    """
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    Ke = K_edit.to(device=dev, dtype=torch.float64).T          # [d_in, m]
    R = residual_gap.to(device=dev, dtype=torch.float64).T     # [d_out, m]
    Kbg = K_bg.to(device=dev, dtype=torch.float64).T           # [d_in, N_bg]

    if not (torch.isfinite(Ke).all() and torch.isfinite(R).all() and torch.isfinite(Kbg).all()):
        raise ValueError("Non-finite values in Woodbury inputs (likely fp16 activation overflow)")

    n_bg = max(1, Kbg.shape[1])
    B_mat = Kbg / np.sqrt(float(n_bg))                         # [d_in, N_bg]
    bg_energy = float((B_mat.pow(2).sum() / B_mat.shape[0]).item()) + 1e-6
    mu = max(1e-4, float(lam) * bg_energy * float(eye_frac))

    A = torch.cat([Ke, np.sqrt(float(lam)) * B_mat], dim=1)    # [d_in, m + N_bg]
    G = A.T @ A                                                # [m + N_bg, m + N_bg]
    G.diagonal().add_(mu)
    rhs = A.T @ Ke                                             # [m + N_bg, m]
    X = torch.linalg.solve(G, rhs)                             # [m + N_bg, m]
    Z = (Ke - A @ X) / mu                                      # [d_in, m]
    dW = (R @ Z.T).float()                                     # [d_out, d_in]
    return dW.cpu()


def _target_module(block: torch.nn.Module, target: str) -> torch.nn.Linear:
    if target == "mlp":
        return block.mlp.down_proj
    if target == "attn":
        return block.self_attn.o_proj
    raise ValueError(f"Unknown target={target!r}; expected 'mlp' or 'attn'")


@torch.inference_mode()
def snapshot_weights(
    lm,
    layers: Sequence[int],
    targets: Sequence[str] = ("mlp", "attn"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Copy targeted weight tensors to CPU for exact rollback."""
    snap: Dict[Tuple[int, str], torch.Tensor] = {}
    for l_idx in layers:
        block = lm.blocks[l_idx]
        for tgt in targets:
            w = _target_module(block, tgt).weight
            snap[(int(l_idx), tgt)] = w.detach().cpu().clone()
    return snap


@torch.inference_mode()
def restore_weights(lm, snapshot: Dict[Tuple[int, str], torch.Tensor]) -> None:
    """Restore weight tensors from a snapshot in place."""
    for (l_idx, tgt), w_cpu in snapshot.items():
        w_param = _target_module(lm.blocks[l_idx], tgt).weight
        w_param.data.copy_(w_cpu.to(device=w_param.device, dtype=w_param.dtype))


@torch.inference_mode()
def apply_direction_ablation(
    lm,
    directions_by_layer: Dict[int, torch.Tensor],
    alpha: float = 0.05,
    targets: Sequence[str] = ("mlp", "attn"),
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Apply rank-1 direction ablation across chosen layers & output matrices; returns rollback snapshot."""
    layers = sorted(directions_by_layer.keys())
    snap = snapshot_weights(lm, layers, targets=targets)
    for l_idx in layers:
        u = directions_by_layer[l_idx]
        block = lm.blocks[l_idx]
        for tgt in targets:
            w_param = _target_module(block, tgt).weight
            edited = remove_direction(w_param.data, u, alpha=alpha)
            w_param.data.copy_(edited)
    return snap


@torch.inference_mode()
def woodbury_consolidate(
    lm,
    edit_texts: Sequence[str],
    target_H_by_layer: Dict[int, torch.Tensor],
    K_bg_mlp_by_layer: Optional[Dict[int, torch.Tensor]],
    edit_layers: Sequence[int],
    mode: str = "mlp",
    K_bg_attn_by_layer: Optional[Dict[int, torch.Tensor]] = None,
    lam: float = 5.0,
    beta: float = 0.8,
    eye_frac: float = 0.05,
    positions: Optional[Sequence[int]] = None,
    variant_text_groups: Optional[Sequence[Sequence[str]]] = None,
    attn_share: float = 0.5,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Sequential closed-form Woodbury null-space imprinting for MLP, attention, or joint modes.

    Modes:
        - 'mlp': updates mlp.down_proj only (Plato's Imprint verbatim).
        - 'attn': updates self_attn.o_proj only.
        - 'both': splits residual gap between self_attn.o_proj (attn_share) and mlp.down_proj.

    When variant_text_groups is provided (a list of K prompt paraphrases / variable renamings
    per edit target), keys are averaged across variants before solving to improve generalization.
    """
    if mode not in {"mlp", "attn", "both"}:
        raise ValueError(f"Unknown mode={mode!r}; expected 'mlp', 'attn', or 'both'")

    active_targets: Tuple[str, ...] = (
        ("mlp",) if mode == "mlp" else ("attn",) if mode == "attn" else ("attn", "mlp")
    )
    snap = snapshot_weights(lm, edit_layers, targets=active_targets)

    try:
        for l_idx in edit_layers:
            H_tgt = target_H_by_layer[l_idx].float()

            for tgt in active_targets:
                if variant_text_groups is not None:
                    # Average keys over prompt/variable variants for paraphrase-robust imprinting
                    flat_texts: List[str] = []
                    group_sizes: List[int] = []
                    for grp in variant_text_groups:
                        flat_texts.extend(grp)
                        group_sizes.append(len(grp))
                    K_flat, _ = lm.extract_layer_keys_and_resid(flat_texts, l_idx, target=tgt)
                    K_list = []
                    cursor = 0
                    for gsz in group_sizes:
                        K_list.append(K_flat[cursor : cursor + gsz].mean(dim=0))
                        cursor += gsz
                    K_edit = torch.stack(K_list, dim=0)
                    _, H_curr = lm.extract_layer_keys_and_resid(
                        edit_texts, l_idx, target=tgt, positions=positions
                    )
                else:
                    K_edit, H_curr = lm.extract_layer_keys_and_resid(
                        edit_texts, l_idx, target=tgt, positions=positions
                    )

                scale_beta = beta
                if mode == "both":
                    scale_beta = beta * (attn_share if tgt == "attn" else 1.0)

                gap = scale_beta * (H_tgt - H_curr)
                K_bg = K_bg_mlp_by_layer[l_idx] if tgt == "mlp" else K_bg_attn_by_layer[l_idx]
                dW = solve_woodbury_update(
                    K_edit=K_edit,
                    residual_gap=gap,
                    K_bg=K_bg,
                    lam=lam,
                    eye_frac=eye_frac,
                )
                w_param = _target_module(lm.blocks[l_idx], tgt).weight
                w_param.data.add_(dW.to(device=w_param.device, dtype=w_param.dtype))
    except Exception:
        restore_weights(lm, snap)
        raise

    return snap
