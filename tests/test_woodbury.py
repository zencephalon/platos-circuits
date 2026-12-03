"""CPU unit tests for Woodbury push-through solver, direction ablation, and stats."""

import numpy as np
import torch

from platos_circuits.stats import bootstrap_ci, exact_mcnemar_p, permutation_test_paired
from platos_circuits.woodbury import remove_direction, solve_woodbury_update


def test_woodbury_matches_dense_normal_equation():
    g = torch.Generator().manual_seed(42)
    m, n_bg, d_in, d_out = 12, 40, 64, 32
    K_edit = torch.randn((m, d_in), generator=g)
    R_gap = torch.randn((m, d_out), generator=g)
    K_bg = torch.randn((n_bg, d_in), generator=g)

    lam, eye_frac = 5.0, 0.05
    dW_woodbury = solve_woodbury_update(
        K_edit, R_gap, K_bg, lam=lam, eye_frac=eye_frac, device="cpu"
    )

    # Brute-force dense normal equation: dW = R K_e^T (K_e K_e^T + lam B B^T + mu I)^{-1}
    Ke = K_edit.T
    R = R_gap.T
    B_mat = K_bg.T / np.sqrt(float(n_bg))
    bg_energy = float((B_mat.pow(2).sum() / d_in).item()) + 1e-6
    mu = max(1e-4, lam * bg_energy * eye_frac)
    lhs = Ke @ Ke.T + lam * (B_mat @ B_mat.T) + mu * torch.eye(d_in)
    dW_dense = (R @ Ke.T) @ torch.linalg.inv(lhs)

    rel_err = (dW_woodbury - dW_dense).norm() / dW_dense.norm()
    assert rel_err < 1e-4


def test_woodbury_preserves_background_null_space():
    g = torch.Generator().manual_seed(99)
    m, n_bg, d_in, d_out = 8, 30, 128, 32
    # Give edit and background keys shared subspace overlap (realistic neural activations)
    shared = torch.randn((4, d_in), generator=g)
    K_edit = torch.randn((m, d_in), generator=g) + torch.randn((m, 4), generator=g) @ shared
    K_bg = torch.randn((n_bg, d_in), generator=g) + torch.randn((n_bg, 4), generator=g) @ shared
    R_gap = torch.randn((m, d_out), generator=g)

    dW_unconstrained = solve_woodbury_update(K_edit, R_gap, K_bg, lam=0.0, eye_frac=0.05, device="cpu")
    dW_protected = solve_woodbury_update(K_edit, R_gap, K_bg, lam=20.0, eye_frac=0.01, device="cpu")

    # Background drift drops sharply with null-space protection enabled
    bg_drift_uncon = (dW_unconstrained @ K_bg.T).norm()
    bg_drift_prot = (dW_protected @ K_bg.T).norm()
    assert bg_drift_prot < 0.25 * bg_drift_uncon

    # Edit residual still tracks target gap accurately
    edit_err = ((dW_protected @ K_edit.T) - R_gap.T).norm() / R_gap.T.norm()
    assert edit_err < 0.20


def test_woodbury_stacked_multivariant_hits_all_variants():
    g = torch.Generator().manual_seed(123)
    m, k_vars, n_bg, d_in, d_out = 6, 3, 25, 128, 32
    K_stacked = torch.randn((m * k_vars, d_in), generator=g)
    R_stacked = torch.randn((m * k_vars, d_out), generator=g)
    K_bg = torch.randn((n_bg, d_in), generator=g)

    dW = solve_woodbury_update(K_stacked, R_stacked, K_bg, lam=10.0, eye_frac=0.01, device="cpu")
    rel_err = ((dW @ K_stacked.T) - R_stacked.T).norm() / R_stacked.T.norm()
    assert rel_err < 0.20


def test_remove_direction_rank1_ablation():
    g = torch.Generator().manual_seed(7)
    W = torch.randn((32, 64), generator=g)
    u = torch.randn((32,), generator=g)
    u = u / u.norm()

    # Create orthogonal vector v perp u
    v = torch.randn((32,), generator=g)
    v = v - (v @ u) * u
    v = v / v.norm()

    W_ab = remove_direction(W, u, alpha=1.0)
    assert (u @ W_ab).norm() < 1e-5
    assert torch.allclose(v @ W_ab, v @ W, atol=1e-5)

    W_half = remove_direction(W, u, alpha=0.5)
    assert torch.allclose(u @ W_half, 0.5 * (u @ W), atol=1e-5)


def test_stats_helpers():
    ci = bootstrap_ci([1, 1, 1, 0, 1, 0, 1, 1], n_boot=1000, seed=0)
    assert 0.0 <= ci["lo"] <= ci["mean"] <= ci["hi"] <= 1.0

    # 20 wins vs 0 losses -> p = 2 * 2^{-20}
    a = [1] * 20 + [0] * 10
    b = [0] * 20 + [0] * 10
    p, n10, n01 = exact_mcnemar_p(a, b)
    assert (n10, n01) == (20, 0)
    assert abs(p - 2.0 * (2.0 ** -20)) < 1e-9

    p_perm = permutation_test_paired([0.2, 0.3, 0.1, 0.4, 0.25, 0.35], n_flips=5000, seed=0)
    assert p_perm < 0.05
