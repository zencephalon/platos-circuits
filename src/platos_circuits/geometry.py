"""Cross-family geometric alignment, whitening, and diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _default_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def paired_layers(
    n_layers_a: int,
    n_layers_b: int,
    frac_low: float = 0.20,
    frac_high: float = 0.80,
) -> List[Tuple[int, int]]:
    """Map each recipient layer in [frac_low, frac_high] to its nearest relative donor layer."""
    lo_b = round((n_layers_b - 1) * frac_low)
    hi_b = round((n_layers_b - 1) * frac_high)
    pairs: List[Tuple[int, int]] = []
    for lb in range(lo_b, hi_b + 1):
        frac = lb / max(1, n_layers_b - 1)
        la = round(frac * (n_layers_a - 1))
        pairs.append((la, lb))
    return pairs


class WhitenedProcrustesMap:
    """Closed-form Centered / Spectrally Whitened Orthogonal Procrustes map.

    Supports mismatched hidden widths (d_A != d_B) via thin SVD partial isometry.
    Follows Vernij (2026), Plato's Imprint.
    """

    def __init__(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        rank: Optional[int] = None,
        alpha: float = 0.0,
        gamma_frac: float = 0.05,
        shuffle: bool = False,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        dev = _default_device(device)
        Xt = X.to(device=dev, dtype=torch.float32)
        Yt = Y.to(device=dev, dtype=torch.float32)

        self.alpha = float(alpha)
        self.gamma_frac = float(gamma_frac)
        self.shuffle = bool(shuffle)
        self.d_a = int(Xt.shape[1])
        self.d_b = int(Yt.shape[1])

        mu_a = Xt.mean(0)
        mu_b = Yt.mean(0)
        Xc = Xt - mu_a
        Yc = Yt - mu_b

        if shuffle:
            g = torch.Generator(device=dev).manual_seed(seed)
            Yc = Yc[torch.randperm(len(Yc), generator=g, device=dev)]

        max_r = min(Xc.shape[0] - 1, Xc.shape[1], Yc.shape[1])
        if max_r < 1:
            raise ValueError(f"Need at least 2 anchor points; got shape {tuple(X.shape)}")
        r = max_r if (rank is None or rank >= max_r) else int(rank)
        self.rank = r

        _, sA, VtA = torch.linalg.svd(Xc, full_matrices=False)
        _, sB, VtB = torch.linalg.svd(Yc, full_matrices=False)
        VA = VtA[:r].T.contiguous()
        VB = VtB[:r].T.contiguous()
        sA_r = sA[:r]
        sB_r = sB[:r]

        if alpha == 0.0:
            A = Xc @ VA
            B = Yc @ VB
            U, _, Vt = torch.linalg.svd(A.T @ B, full_matrices=False)
            R = U @ Vt
            scale = float((B.norm() / (A.norm() + 1e-8)).item())
            M = (scale * (VA @ R)) @ VB.T
            fit_err = float(((B - scale * (A @ R)).norm() / (B.norm() + 1e-8)).item())
        else:
            gA = gamma_frac * sA_r.pow(2).mean()
            gB = gamma_frac * sB_r.pow(2).mean()
            wA = (sA_r.pow(2) + gA).pow(-alpha / 2.0)
            wB_inv = (sB_r.pow(2) + gB).pow(-alpha / 2.0)
            wB_fwd = (sB_r.pow(2) + gB).pow(+alpha / 2.0)
            Aw = (Xc @ VA) * wA
            Bw = (Yc @ VB) * wB_inv
            U, _, Vt = torch.linalg.svd(Aw.T @ Bw, full_matrices=False)
            R = U @ Vt
            M_raw = ((VA * wA) @ R) @ (VB * wB_fwd).T
            pred_tr = Xc @ M_raw
            scale = float((Yc.norm() / (pred_tr.norm() + 1e-8)).item())
            M = scale * M_raw
            fit_err = float(((Bw - Aw @ R).norm() / (Bw.norm() + 1e-8)).item())

        self.mu_a = mu_a.cpu()
        self.mu_b = mu_b.cpu()
        self.M = M.cpu()
        self.scale = scale
        self.fit_err = fit_err

    @classmethod
    def from_state_dict(cls, state: Dict[str, object]) -> "WhitenedProcrustesMap":
        obj = cls.__new__(cls)
        obj.mu_a = state["mu_a"].float().cpu()
        obj.mu_b = state["mu_b"].float().cpu()
        obj.M = state["M"].float().cpu()
        obj.alpha = float(state["alpha"])
        obj.gamma_frac = float(state["gamma_frac"])
        obj.shuffle = bool(state["shuffle"])
        obj.rank = int(state["rank"])
        obj.scale = float(state["scale"])
        obj.fit_err = float(state["fit_err"])
        obj.d_a = int(obj.M.shape[0])
        obj.d_b = int(obj.M.shape[1])
        return obj

    def state_dict(self) -> Dict[str, object]:
        return {
            "mu_a": self.mu_a,
            "mu_b": self.mu_b,
            "M": self.M,
            "alpha": self.alpha,
            "gamma_frac": self.gamma_frac,
            "shuffle": self.shuffle,
            "rank": self.rank,
            "scale": self.scale,
            "fit_err": self.fit_err,
        }

    def map_states(self, H_a: torch.Tensor, device: Optional[str] = None) -> torch.Tensor:
        """Map donor hidden states [N, d_A] -> recipient space [N, d_B]."""
        dev = _default_device(device)
        H = H_a.to(device=dev, dtype=torch.float32)
        out = self.mu_b.to(dev) + (H - self.mu_a.to(dev)) @ self.M.to(dev)
        return out.cpu()

    def map_direction(self, u_a: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Map a donor difference vector [d_A] or [K, d_A] linearly into recipient space."""
        u = u_a.float().cpu()
        out = u @ self.M
        if normalize:
            out = out / (out.norm(dim=-1, keepdim=True) + 1e-12)
        return out


def save_map_bank(maps: Dict[int, WhitenedProcrustesMap], path: str | Path) -> None:
    payload = {int(k): v.state_dict() for k, v in maps.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_map_bank(path: str | Path) -> Dict[int, WhitenedProcrustesMap]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {int(k): WhitenedProcrustesMap.from_state_dict(v) for k, v in payload.items()}


def random_orthogonal_map(
    d_a: int,
    d_b: int,
    seed: int = 42,
    device: Optional[str] = None,
) -> torch.Tensor:
    """Return a random semi-orthogonal matrix [d_A, d_B] for control baselines."""
    dev = _default_device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    m = torch.randn((d_a, d_b), generator=g, dtype=torch.float32, device=dev)
    u, _, vt = torch.linalg.svd(m, full_matrices=False)
    return (u @ vt).cpu()


@torch.inference_mode()
def linear_cka(X: torch.Tensor, Y: torch.Tensor, device: Optional[str] = None) -> float:
    """Linear Centered Kernel Alignment between two [N, D] point clouds."""
    dev = _default_device(device)
    Xt = X.to(device=dev, dtype=torch.float32)
    Yt = Y.to(device=dev, dtype=torch.float32)
    Xc = Xt - Xt.mean(0, keepdim=True)
    Yc = Yt - Yt.mean(0, keepdim=True)
    hsic_xy = (Xc.T @ Yc).pow(2).sum()
    hsic_xx = (Xc.T @ Xc).pow(2).sum()
    hsic_yy = (Yc.T @ Yc).pow(2).sum()
    return float((hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + 1e-12)).item())


@torch.inference_mode()
def representation_diagnostics(
    H: torch.Tensor,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Compute effective rank (PR), outlier anisotropy, and pairwise interference for [N, D]."""
    dev = _default_device(device)
    X = H.to(device=dev, dtype=torch.float32)
    Xc = X - X.mean(0, keepdim=True)
    _, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
    s2 = s.pow(2)
    pr = float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12)).item())
    med = float(s[: min(256, len(s))].median().item()) + 1e-8
    aniso = float(s[0].item() / med)

    Xn = torch.nn.functional.normalize(Xc, dim=-1)
    C = (Xn @ Xn.T).abs()
    n = C.shape[0]
    raw_interf = float(((C.sum() - n) / max(1, n * (n - 1))).item())

    r = min(256, len(s))
    g = 0.05 * s[:r].pow(2).mean()
    Xw = (Xc @ Vt[:r].T) * (s[:r].pow(2) + g).pow(-0.5)
    Xwn = torch.nn.functional.normalize(Xw, dim=-1)
    Cw = (Xwn @ Xwn.T).abs()
    wh_interf = float(((Cw.sum() - n) / max(1, n * (n - 1))).item())

    return {
        "participation_ratio": pr,
        "outlier_anisotropy": aniso,
        "raw_interference": raw_interf,
        "whitened_interference": wh_interf,
    }


@torch.inference_mode()
def principal_angles(
    M1: torch.Tensor,
    M2: torch.Tensor,
    k: int = 32,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Compare alignment between two linear maps [d_A, d_B] via cosine similarity & top-k principal angles."""
    dev = _default_device(device)
    A = M1.to(device=dev, dtype=torch.float64)
    B = M2.to(device=dev, dtype=torch.float64)
    frob_cos = float(((A * B).sum() / (A.norm() * B.norm() + 1e-12)).item())

    # Compare right singular subspaces (recipient-side image of top-k modes)
    _, _, vt1 = torch.linalg.svd(A, full_matrices=False)
    _, _, vt2 = torch.linalg.svd(B, full_matrices=False)
    kk = min(k, vt1.shape[0], vt2.shape[0])
    q1 = vt1[:kk].T
    q2 = vt2[:kk].T
    sv = torch.linalg.svdvals(q1.T @ q2).clamp(-1.0, 1.0)
    angles_deg = torch.rad2deg(torch.acos(sv)).cpu().numpy()

    return {
        "frobenius_cosine": frob_cos,
        "mean_principal_angle_deg": float(np.mean(angles_deg)),
        "median_principal_angle_deg": float(np.median(angles_deg)),
        "min_principal_angle_deg": float(np.min(angles_deg)),
    }
