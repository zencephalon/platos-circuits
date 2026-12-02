"""CPU unit tests for cross-family geometry, whitening, and diagnostics."""

import torch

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


def test_procrustes_exact_recovery_mismatched_dims():
    g = torch.Generator().manual_seed(0)
    n, d_a, d_b = 120, 24, 32
    X = torch.randn((n, d_a), generator=g)
    Q = random_orthogonal_map(d_a, d_b, seed=7)  # [24, 32] with Q Q^T = I_24
    true_scale = 2.3
    true_shift = torch.randn((d_b,), generator=g) * 5.0
    Y = true_scale * (X @ Q) + true_shift

    mp = WhitenedProcrustesMap(X[:80], Y[:80], alpha=0.0, device="cpu")
    Y_hat = mp.map_states(X[80:], device="cpu")
    rel_err = (Y_hat - Y[80:]).norm() / Y[80:].norm()
    assert rel_err < 1e-4

    # Direction transport: contrast vector u_A -> u_B
    u_a = torch.randn((d_a,), generator=g)
    u_a = u_a / u_a.norm()
    u_b_true = u_a @ Q
    u_b_true = u_b_true / u_b_true.norm()
    u_b_hat = mp.map_direction(u_a)
    cos = float((u_b_hat @ u_b_true).item())
    assert cos > 0.9999


def test_whitened_procrustes_handles_sink_outlier():
    g = torch.Generator().manual_seed(11)
    n, d = 160, 20
    X_clean = torch.randn((n, d), generator=g)
    Q = random_orthogonal_map(d, d, seed=19)
    Y = X_clean @ Q

    # Inject a huge rank-1 spike (simulating an attention sink outlier on one axis)
    spike_dir = torch.zeros(d)
    spike_dir[0] = 1.0
    X_spiked = X_clean + torch.outer(torch.randn((n,), generator=g) * 80.0, spike_dir)

    diag_spiked = representation_diagnostics(X_spiked, device="cpu")
    assert diag_spiked["participation_ratio"] < 2.0
    assert diag_spiked["outlier_anisotropy"] > 20.0

    # Whitened map should still align clean dimensions far better than shuffled control
    mp_wh = WhitenedProcrustesMap(X_spiked[:120], Y[:120], alpha=0.5, gamma_frac=0.02, device="cpu")
    mp_sh = WhitenedProcrustesMap(X_spiked[:120], Y[:120], alpha=0.5, shuffle=True, seed=3, device="cpu")
    err_wh = (mp_wh.map_states(X_spiked[120:], device="cpu") - Y[120:]).norm()
    err_sh = (mp_sh.map_states(X_spiked[120:], device="cpu") - Y[120:]).norm()
    assert err_wh < err_sh


def test_cka_and_principal_angles_and_roundtrip(tmp_path):
    g = torch.Generator().manual_seed(5)
    X = torch.randn((80, 16), generator=g)
    Q = random_orthogonal_map(16, 20, seed=9)
    Y = 1.7 * (X @ Q) - 3.0

    assert linear_cka(X, Y, device="cpu") > 0.9999
    assert linear_cka(X, Y[torch.randperm(80, generator=g)], device="cpu") < 0.35

    mp = WhitenedProcrustesMap(X, Y, alpha=0.0, device="cpu")
    pa_same = principal_angles(mp.M, mp.M, k=8)
    assert pa_same["frobenius_cosine"] > 0.9999
    assert pa_same["mean_principal_angle_deg"] < 1e-2

    p = tmp_path / "maps.pt"
    save_map_bank({10: mp}, p)
    loaded = load_map_bank(p)
    assert torch.allclose(loaded[10].M, mp.M)
    assert torch.allclose(loaded[10].mu_a, mp.mu_a)


def test_paired_layers_bounds():
    lp = paired_layers(28, 32, 0.20, 0.80)
    assert len(lp) > 10
    for la, lb in lp:
        assert 0 <= la < 28
        assert 0 <= lb < 32
    assert all(lp[i][0] <= lp[i + 1][0] for i in range(len(lp) - 1))
    assert all(lp[i][1] < lp[i + 1][1] for i in range(len(lp) - 1))
