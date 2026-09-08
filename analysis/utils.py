"""Shared utilities for gradient analysis (baseline + Allee).

This module centralizes generic helpers that were previously in
`baseline.labram.grad_utils` so that all gradient analysis code
can depend on `analysis.grad` only.
"""


import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


# -----------------------------
# Seeds & basic utils
# -----------------------------


def set_seeds(seed: int, deterministic: bool = False) -> None:
    import random

    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def ensure_dir(p: str | Path) -> None:
    d = Path(p)
    if d.is_dir():
        return
    d.mkdir(parents=True, exist_ok=True)


def ensure_dir_of(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def strip_all_suffixes(p: Path) -> str:
    name = p.name
    for suf in p.suffixes:
        if name.endswith(suf):
            name = name[: -len(suf)]
    return name


def make_run_base_dir(
    script_path: str | Path,
    out_dir: Optional[str],
    run_name: Optional[str],
    prefix: str,
) -> Path:
    script_dir = Path(script_path).resolve().parent
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(out_dir) if out_dir else (script_dir / "results")
    name = run_name or f"{prefix}_{ts}"
    run_dir = base_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def round_robin_batches(loaders: Sequence[Iterable[Any]]):
    iters = [iter(ld) for ld in loaders]
    idx = 0
    while True:
        if not iters:
            return
        it = iters[idx % len(iters)]
        try:
            yield next(it)
            idx += 1
        except StopIteration:
            iters.pop(idx % len(iters))
            if not iters:
                return
            idx = idx % len(iters)


# -----------------------------
# Hashing projector & vectors
# -----------------------------


class HashingProjector:
    """Count-Sketch style hashing projection with per-(key,L) cached buckets/signs.

    - Works on CPU/GPU tensors
    - Deterministic across runs for the same (seed, key, length)
    """

    def __init__(self, proj_dim: int, seed: int):
        self.proj_dim = int(proj_dim)
        self.seed = int(seed)
        self._cache: Dict[Tuple[str, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_hash(self, device: torch.device, key: str, L: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.proj_dim <= 0:
            raise ValueError("proj_dim must be > 0 to use HashingProjector")

        d = int(self.proj_dim)
        k = (str(device), str(key), int(L))
        cached = self._cache.get(k)

        if cached is not None and cached[0].device == device:
            return cached

        gen = torch.Generator(device="cpu")
        mix = abs(hash((self.seed, key, L))) % (1 << 30)
        gen.manual_seed(int(mix))
        buckets = torch.randint(low=0, high=max(1, d), size=(L,), dtype=torch.int64, generator=gen)
        s = torch.randint(low=0, high=2, size=(L,), dtype=torch.int8, generator=gen)

        signs = s.to(torch.float32) * 2.0 - 1.0
        buckets = buckets.to(device)
        signs = signs.to(device)
        self._cache[k] = (buckets, signs)

        return buckets, signs

    @torch.no_grad()
    def project_and_norm(self, v: torch.Tensor, key: str = "default") -> torch.Tensor:
        if self.proj_dim <= 0:
            return v / (torch.norm(v) + 1e-12)

        v = v.detach().to(torch.float32)
        device = v.device
        l = int(v.numel())

        if l == 0:
            return torch.zeros(self.proj_dim, dtype=torch.float32, device=device)

        buckets, signs = self._get_hash(device, key, l)
        out = torch.zeros(self.proj_dim, dtype=torch.float32, device=device)
        out.scatter_add_(0, buckets, signs * v)
        out = out / (torch.norm(out) + 1e-12)
        return out


def flatten_from_grads(
    grads: Sequence[Optional[torch.Tensor]],
    sizes: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    vectors: List[torch.Tensor] = []
    for g, sz in zip(grads, sizes):
        if g is None:
            vectors.append(torch.zeros(sz, dtype=torch.float32, device=device))
        else:
            vectors.append(g.detach().reshape(-1).to(torch.float32))

    return torch.cat(vectors)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.flatten().to(torch.float32)
    bf = b.flatten().to(torch.float32)
    return float(torch.dot(af, bf).clamp(-1.0, 1.0).item())


def ema_series(values: List[float], beta: float = 0.9) -> List[float]:
    out: List[float] = []
    m: Optional[float] = None
    b = float(beta)
    for v in values:
        m = (b * m + (1 - b) * float(v)) if m is not None else float(v)
        out.append(float(m))
    return out



# -----------------------------
# Plotting utilities
# -----------------------------


__all__ = [
    "set_seeds",
    "ensure_dir",
    "strip_all_suffixes",
    "make_run_base_dir",
    "round_robin_batches",
    "HashingProjector",
    "flatten_from_grads",
    "cosine",
    "ema_series",
    "ensure_dir_of",
    "export_group_matrix_csv",
]


def export_group_matrix_csv(
    out_path: str | Path,
    matrices: Dict[str, np.ndarray],
    axis_names: Sequence[str],
    fmt: str = ".6f",
) -> None:
    if not matrices:
        return
    ensure_dir_of(str(out_path))
    labels = [str(n).upper() for n in axis_names]
    try:
        import csv as _csv
    except Exception:
        return

    with open(out_path, "w", newline="") as f:
        writer = _csv.writer(f)
        header = ["axis"] + labels
        for g, mat in matrices.items():
            arr = np.asarray(mat, dtype=np.float32)
            writer.writerow([f"group={g}"])
            writer.writerow(header)
            for i, axis in enumerate(labels):
                row_vals: List[str] = []
                for j in range(len(labels)):
                    if i < arr.shape[0] and j < arr.shape[1]:
                        val = float(arr[i, j])
                        row_vals.append(format(val, fmt) if np.isfinite(val) else "")
                    else:
                        row_vals.append("")
                writer.writerow([axis] + row_vals)
            writer.writerow([])
