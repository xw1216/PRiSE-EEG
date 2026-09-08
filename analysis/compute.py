"""Model-agnostic gradient computation utilities for gradient analysis.

This module only contains *data structures and math*:
- seeding & run-dir helpers
- per-axis GradStore (with optional norm tracking)
- cosine / PCA / subspace affinity helpers
- 2D embedding computation (optionally carrying per-point norms)
- higher-level axis-wise shared/orth analyses (r-sweep, bars)

Visualisation lives in `analysis.grad.plot`.
"""

import math
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

from analysis.utils import cosine


# -----------------------------
# Gradient storage & metrics
# -----------------------------


class GradStore:
    """Per-axis gradient vectors per group with optional norm tracking.

    The logical meaning of an *axis* is intentionally left open
    (dataset, task, condition, ...). Callers are responsible for
    choosing human-readable axis names and keeping the ordering
    consistent between storage and plotting.
    """

    def __init__(self, groups: Iterable[str], axes: Iterable[str], track_norm: bool = True):
        self.groups: List[str] = list(groups)
        self.axes: List[str] = list(axes)
        self.data: Dict[str, Dict[str, List[torch.Tensor]]] = {
            g: {a: [] for a in self.axes} for g in self.groups
        }
        self.norms: Dict[str, Dict[str, List[float]]] = (
            {g: {a: [] for a in self.axes} for g in self.groups} if track_norm else {}
        )

    def add(self, axis: str, group: str, v: torch.Tensor):
        if group in self.data and axis in self.data[group]:
            vt = v.detach().flatten().to(torch.float32).cpu()
            self.data[group][axis].append(vt)
            if self.norms:
                n = float(torch.norm(vt).item())
                self.norms[group][axis].append(n)

    def get_groups(self) -> List[str]:
        return list(self.groups)

    def get_axes(self) -> List[str]:
        return list(self.axes)

    def mean_vectors(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Return per-group, per-axis *unit* mean vectors."""
        means: Dict[str, Dict[str, torch.Tensor]] = {}
        for g in self.groups:
            means[g] = {}
            for a in self.axes:
                xs = self.data[g][a]
                if not xs:
                    continue
                x = torch.stack(xs, dim=0)
                m = x.mean(dim=0)
                m = m / (torch.norm(m) + 1e-12)
                means[g][a] = m
        return means


def compute_axis_heatmap(store: GradStore) -> Dict[str, np.ndarray]:
    """Per-group cosine matrix [A,A] across axes using mean vectors."""
    means = store.mean_vectors()
    result: Dict[str, np.ndarray] = {}
    axes = store.get_axes()

    for g in store.get_groups():
        m = np.zeros((len(axes), len(axes)), dtype=np.float32)
        for i, ai in enumerate(axes):
            vi = means[g].get(ai)
            for j, aj in enumerate(axes):
                vj = means[g].get(aj)
                if vi is None or vj is None:
                    m[i, j] = np.nan
                else:
                    m[i, j] = cosine(vi, vj)
        result[g] = m
    return result


def compute_axis_heatmap_pairwise_stats(
    store: GradStore,
    eps: float = 1e-12,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-group cosine mean/std matrices [A,A] via ordered, time-aligned pairing.

    Key requirement: samples in GradStore are accumulated in time order (step order).
    For each group and each axis pair (i,j), we align samples by index and compute:

        cos_t = cosine(x_i[t], x_j[t])  for t = 0..T-1,  T = min(len_i, len_j)

    We then report mean/std over all aligned time steps.

    Returns: {group: {"mean": [A,A], "std": [A,A]}}
    """

    axes = store.get_axes()
    out: Dict[str, Dict[str, np.ndarray]] = {}

    for g in store.get_groups():
        mean_mat = np.full((len(axes), len(axes)), np.nan, dtype=np.float32)
        std_mat = np.full((len(axes), len(axes)), np.nan, dtype=np.float32)

        # Normalize per-axis vectors once for efficiency.
        axis_vecs: Dict[str, torch.Tensor] = {}
        for a in axes:
            xs = store.data[g][a]
            if not xs:
                continue

            x = torch.stack([v.to(torch.float32).flatten() for v in xs], dim=0)
            x = x / (torch.linalg.norm(x, dim=1, keepdim=True) + float(eps))
            axis_vecs[a] = x

        for i, ai in enumerate(axes):
            xi = axis_vecs.get(ai)
            if xi is None:
                continue
            for j, aj in enumerate(axes):
                if i == j:
                    mean_mat[i, j] = 1.0
                    std_mat[i, j] = 0.0
                    continue

                xj = axis_vecs.get(aj)
                if xj is None:
                    continue

                si = xi.shape[0]
                sj = xj.shape[0]

                t = min(si, sj)
                if t <= 0:
                    continue
                cos_vals = (xi[:t] * xj[:t]).sum(dim=1).clamp(-1.0, 1.0)

                mean_mat[i, j] = float(cos_vals.mean().item())
                std_mat[i, j] = float(cos_vals.std(unbiased=False).item())

        out[g] = {"mean": mean_mat, "std": std_mat}

    return out


def compute_axis_heatmap_pairwise_mean(
    store: GradStore,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Per-group cosine mean matrices [A,A] via ordered, time-aligned pairing.

    This is the per-seed *point-estimate* version used for across-seed aggregation.
    For each group and each axis pair (i,j), we align samples by index and compute:

        cos_t = cosine(x_i[t], x_j[t])  for t = 0..T-1,  T = min(len_i, len_j)

    We then report the mean over aligned time steps.

    Returns: {group: mean_mat[A,A]}
    """

    axes = store.get_axes()
    out: Dict[str, np.ndarray] = {}

    for g in store.get_groups():
        mean_mat = np.full((len(axes), len(axes)), np.nan, dtype=np.float32)

        axis_vecs: Dict[str, torch.Tensor] = {}
        for a in axes:
            xs = store.data[g][a]
            if not xs:
                continue

            x = torch.stack([v.to(torch.float32).flatten() for v in xs], dim=0)
            x = x / (torch.linalg.norm(x, dim=1, keepdim=True) + float(eps))
            axis_vecs[a] = x

        for i, ai in enumerate(axes):
            xi = axis_vecs.get(ai)
            if xi is None:
                continue
            for j, aj in enumerate(axes):
                if i == j:
                    mean_mat[i, j] = 1.0
                    continue

                xj = axis_vecs.get(aj)
                if xj is None:
                    continue

                t = min(int(xi.shape[0]), int(xj.shape[0]))
                if t <= 0:
                    continue
                cos_vals = (xi[:t] * xj[:t]).sum(dim=1).clamp(-1.0, 1.0)
                mean_mat[i, j] = float(cos_vals.mean().item())

        out[g] = mean_mat

    return out


def pca_basis(x: torch.Tensor, k: int) -> torch.Tensor:
    x = x.to(torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    k = max(1, min(k, x.shape[0], x.shape[1]))
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    b = vh[:k, :].T
    q, _ = torch.linalg.qr(b, mode='reduced')
    return q[:, :k]


def compute_subspace_affinity(store: GradStore, k: int = 3, max_samples: int = 512) -> Dict[str, np.ndarray]:
    """Per group, average top-k singular values between axis subspaces."""
    axes = store.get_axes()
    out: Dict[str, np.ndarray] = {}

    for g in store.get_groups():
        mats: Dict[str, torch.Tensor] = {}
        for a in axes:
            xs = store.data[g][a]
            if not xs:
                continue
            x = torch.stack(xs[:max_samples], dim=0)

            # noinspection PyBroadException
            try:
                ui = pca_basis(x, k)
            except Exception:
                raise RuntimeError("PCA error in calculating affinity")

            mats[a] = ui

        a_mat = np.zeros((len(axes), len(axes)), dtype=np.float32)
        for i, ai in enumerate(axes):
            ui = mats.get(ai)
            for j, aj in enumerate(axes):
                uj = mats.get(aj)
                if ui is None or uj is None:
                    a_mat[i, j] = np.nan
                else:
                    s = torch.linalg.svdvals(ui.T @ uj)
                    a_mat[i, j] = float(s[: min(k, s.numel())].mean().item())

        out[g] = a_mat
    return out


def compute_2d_embeddings(store: GradStore, max_points: int = 2000) -> Dict[str, Dict[str, Any]]:
    """Per group, PCA to 2D across all axes.

    Returns {group: {"xy": [N,2], "labels": [N], "names": [axes...], "norms": [N]}}.
    Norms are the raw L2 norms of the original gradient vectors and
    can be used for point-size scaling in plots.
    """

    emb: Dict[str, Dict[str, Any]] = {}

    for g in store.get_groups():
        names = store.get_axes()
        x_list: List[torch.Tensor] = []
        y_list: List[int] = []
        n_list: List[float] = []

        for i, a in enumerate(names):
            xs = store.data[g][a]
            if not xs:
                continue

            per_axis = max(1, max_points // max(1, len(names)))
            sel = xs[:per_axis]
            x_list.extend(sel)
            y_list.extend([i] * len(sel))

            if store.norms:
                n_src = store.norms[g][a]
                n_list.extend(n_src[: len(sel)])
            else:
                n_list.extend([1.0] * len(sel))

        if not x_list:
            continue
        x = torch.stack(x_list, dim=0).to(torch.float32)
        mu = x.mean(dim=0, keepdim=True)
        xc = x - mu

        # noinspection PyBroadException
        try:
            _, _, vh = torch.linalg.svd(xc, full_matrices=False)
            v2 = vh[:2, :].T
        except Exception:
            d_dim = x.shape[1]
            v2 = torch.randn(d_dim, 2, dtype=torch.float32) / math.sqrt(2.0)

        xy = (xc @ v2).cpu().numpy()
        emb[g] = {
            'xy': xy,
            'labels': np.array(y_list, dtype=np.int32),
            'names': names,
            'norms': np.array(n_list, dtype=np.float32),
        }
    return emb


# -----------------------------
# Axis-wise shared / orth analyses
# -----------------------------


def bootstrap_ci(values: List[float], alpha: float = 0.05, n_boot: int = 512) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")

    v = torch.tensor(values, dtype=torch.float64)
    if v.numel() < 2:
        m = float(v.mean().item())
        return m, m

    idx = torch.randint(0, v.numel(), (n_boot, v.numel()))
    means = v[idx].mean(dim=1)
    lo = float(torch.quantile(means, alpha / 2))
    hi = float(torch.quantile(means, 1 - alpha / 2))
    return lo, hi


# noinspection PyBroadException
def compute_axis_shared_specific(
    store: GradStore,
    shared_rank: int = 1,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, List[str]]]:
    """Shared/orth decomposition treating each axis as a "task".

    For each encoder group we:
    - pool all per-step gradients across axes to fit a shared
      PCA subspace of rank `shared_rank`
    - for every axis, decompose its vectors into shared vs orth
      components and compute energy fractions with bootstrap CIs.
    """

    results: Dict[str, Dict[str, torch.Tensor]] = {}
    names_map: Dict[str, List[str]] = {}

    for g in store.get_groups():
        amap = store.data[g]
        axes = [a for a in store.get_axes() if len(amap[a]) > 0]
        if len(axes) < 2:
            continue

        pooled: List[torch.Tensor] = []
        for a in axes:
            pooled.extend(amap[a])
        if not pooled:
            continue

        x = torch.stack([v.to(torch.float32).flatten() for v in pooled], dim=0)
        try:
            q = max(1, int(shared_rank))
            _, _, v = torch.pca_lowrank(x, q=q, center=True)
            comps = v[:, :q]
        except Exception:
            x_c = x - x.mean(dim=0, keepdim=True)
            try:
                q = max(1, int(shared_rank))
                _, _, v = torch.svd_lowrank(x_c, q=q)
                comps = v[:, :q]
            except Exception:
                u1 = x.mean(dim=0)
                u1 = u1 / (u1.norm() + 1e-12)
                comps = u1[:, None]

        try:
            q_mat, _ = torch.linalg.qr(comps, mode='reduced')
            comps = q_mat
        except Exception:
            pass

        shared_energy_mean: List[float] = []
        shared_energy_lo: List[float] = []
        shared_energy_hi: List[float] = []
        orth_energy_mean: List[float] = []
        orth_energy_lo: List[float] = []
        orth_energy_hi: List[float] = []

        for a in axes:
            vectors = [v.to(torch.float32).flatten() for v in amap[a]]
            if not vectors:
                continue
            if comps.size(1) == 1:
                u1 = comps[:, 0]
                proj = torch.tensor([
                    float((v @ u1).clamp(-1.0, 1.0).item()) for v in vectors
                ], dtype=torch.float32)
                shared_e = proj ** 2
            else:
                all_proj = torch.stack([
                    torch.tensor([
                        float((v @ comps[:, i]).clamp(-1.0, 1.0).item()) for v in vectors
                    ], dtype=torch.float32)
                    for i in range(comps.size(1))
                ], dim=1)
                shared_e = (all_proj ** 2).sum(dim=1)
            orth_e = torch.clamp(1.0 - shared_e, min=0.0)

            se_vals = shared_e.tolist()
            oe_vals = orth_e.tolist()
            se_mu = float(shared_e.mean().item())
            oe_mu = float(orth_e.mean().item())
            se_lo, se_hi = bootstrap_ci(se_vals)
            oe_lo, oe_hi = bootstrap_ci(oe_vals)

            shared_energy_mean.append(se_mu)
            shared_energy_lo.append(se_lo)
            shared_energy_hi.append(se_hi)
            orth_energy_mean.append(oe_mu)
            orth_energy_lo.append(oe_lo)
            orth_energy_hi.append(oe_hi)

        results[g] = {
            'shared_energy_mean': torch.tensor(shared_energy_mean),
            'shared_energy_lo': torch.tensor(shared_energy_lo),
            'shared_energy_hi': torch.tensor(shared_energy_hi),
            'orth_energy_mean': torch.tensor(orth_energy_mean),
            'orth_energy_lo': torch.tensor(orth_energy_lo),
            'orth_energy_hi': torch.tensor(orth_energy_hi),
        }
        names_map[g] = axes

    return results, names_map


def r_sweep_shared_energy_axes(store: GradStore, ranks: Iterable[int]) -> Dict[str, torch.Tensor]:
    """Aggregate r-sweep of mean shared energy across all groups."""
    ranks_sorted = sorted({int(r) for r in ranks if int(r) > 0})
    if not ranks_sorted:
        return {}

    rs: List[int] = []
    ys: List[float] = []
    for r in ranks_sorted:
        stats, _ = compute_axis_shared_specific(store, shared_rank=r)
        if not stats:
            continue
        vals: List[float] = []
        for g_stats in stats.values():
            se = g_stats.get('shared_energy_mean')
            if se is None or se.numel() == 0:
                continue
            vals.append(float(se.mean().item()))
        if not vals:
            continue
        rs.append(int(r))
        ys.append(float(np.mean(vals)))

    if not rs:
        return {}
    return {
        'r': torch.tensor(rs, dtype=torch.int32),
        'mean_shared_energy': torch.tensor(ys, dtype=torch.float32),
    }

