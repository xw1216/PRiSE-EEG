"""Aggregation utilities for gradient analysis across multiple seeds.

This module is intentionally lightweight:
- Reads per-seed numeric CSV artifacts (square matrices and simple tables)
- Aligns by axis names
- Aggregates across seeds via nanmean/nanstd

It does NOT depend on model code.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def _nanmean_nanstd_no_warn(stack: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute nan-mean/std over axis=0 without empty-slice warnings.

    Behaviors (ddof=0):
    - all-NaN slice -> mean=NaN, std=NaN
    - single finite value -> std=0
    """

    x = np.asarray(stack, dtype=np.float32)
    if x.size == 0:
        shape = x.shape[1:]
        empty = np.full(shape, np.nan, dtype=np.float32)
        return empty, empty

    finite = np.isfinite(x)
    count = np.sum(finite, axis=0).astype(np.float32)
    s = np.nansum(x, axis=0).astype(np.float32)

    mean = np.full_like(s, np.nan, dtype=np.float32)
    valid = count > 0
    mean[valid] = s[valid] / count[valid]

    # Variance (ddof=0)
    # For invalid positions (count==0), keep NaN.
    diff = x - mean[None, ...]
    diff = np.where(finite, diff, 0.0).astype(np.float32)
    ss = np.sum(diff * diff, axis=0).astype(np.float32)
    var = np.full_like(ss, np.nan, dtype=np.float32)
    var[valid] = ss[valid] / count[valid]
    std = np.sqrt(var, dtype=np.float32)
    return mean.astype(np.float32), std.astype(np.float32)


def read_square_csv(path: str | Path) -> Tuple[List[str], np.ndarray]:
    """Read a square CSV exported by analysis.plot._write_square_csv.

    Format:
        ,A,B,C
        A,0.1,0.2,0.3
        B,0.2,0.4,0.5
        C,0.3,0.5,0.6

    Empty cells are treated as NaN.
    """

    p = Path(path)
    with p.open('r', newline='') as f:
        rows = list(csv.reader(f))

    if not rows or len(rows) < 2:
        return [], np.zeros((0, 0), dtype=np.float32)

    header = rows[0]
    names = [str(x).strip() for x in header[1:] if str(x).strip()]
    n = len(names)

    mat = np.full((n, n), np.nan, dtype=np.float32)
    for i in range(min(n, len(rows) - 1)):
        row = rows[i + 1]
        vals = row[1:]
        for j in range(min(n, len(vals))):
            s = str(vals[j]).strip()
            if not s:
                continue
            try:
                mat[i, j] = float(s)
            except Exception:
                mat[i, j] = np.nan

    return names, mat


def _union_axis_order(axis_lists: Sequence[Sequence[str]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for axes in axis_lists:
        for a in axes:
            key = str(a).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(key)
    return out


def align_square_matrices(
    named_mats: Sequence[Tuple[Sequence[str], np.ndarray]],
    axis_order: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[np.ndarray]]:
    axis_lists = [list(names) for names, _m in named_mats]
    axes = list(axis_order) if axis_order is not None else _union_axis_order(axis_lists)
    idx = {a: i for i, a in enumerate(axes)}

    aligned: List[np.ndarray] = []
    for names, m in named_mats:
        m = np.asarray(m, dtype=np.float32)
        cur = np.full((len(axes), len(axes)), np.nan, dtype=np.float32)
        for i, ai in enumerate(names):
            if ai not in idx or i >= m.shape[0]:
                continue
            ii = idx[ai]
            for j, aj in enumerate(names):
                if aj not in idx or j >= m.shape[1]:
                    continue
                jj = idx[aj]
                cur[ii, jj] = m[i, j]
        aligned.append(cur)

    return axes, aligned


def aggregate_square_matrices(
    named_mats: Sequence[Tuple[Sequence[str], np.ndarray]],
    axis_order: Optional[Sequence[str]] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Aggregate aligned squares across seeds: mean/std over seed dimension."""

    axes, aligned = align_square_matrices(named_mats, axis_order=axis_order)
    if not aligned:
        n = len(axes)
        empty = np.full((n, n), np.nan, dtype=np.float32)
        return axes, empty, empty

    stack = np.stack(aligned, axis=0).astype(np.float32)
    mean, std = _nanmean_nanstd_no_warn(stack)
    return axes, mean, std


@dataclass
class SeriesTable:
    steps: List[int]
    names: List[str]
    values: np.ndarray  # [T, K]


def read_wide_series_csv(path: str | Path) -> SeriesTable:
    """Read a wide CSV like dataset_evolution.csv:

        step,ds1,ds2,...
        1,0.1,0.2,...

    Empty cells become NaN.
    """

    p = Path(path)
    with p.open('r', newline='') as f:
        rows = list(csv.reader(f))

    if not rows or len(rows) < 2:
        return SeriesTable([], [], np.zeros((0, 0), dtype=np.float32))

    header = rows[0]
    names = [str(x).strip() for x in header[1:] if str(x).strip()]
    steps: List[int] = []
    vals: List[List[float]] = []

    for r in rows[1:]:
        if not r:
            continue
        try:
            s = int(float(str(r[0]).strip()))
        except Exception:
            continue
        steps.append(s)
        row_vals: List[float] = []
        for j in range(len(names)):
            cell = r[j + 1] if j + 1 < len(r) else ''
            cell_s = str(cell).strip()
            if not cell_s:
                row_vals.append(float('nan'))
            else:
                try:
                    row_vals.append(float(cell_s))
                except Exception:
                    row_vals.append(float('nan'))
        vals.append(row_vals)

    arr = np.asarray(vals, dtype=np.float32)
    return SeriesTable(steps=steps, names=names, values=arr)


def aggregate_wide_series(
    tables: Sequence[SeriesTable],
    names_order: Optional[Sequence[str]] = None,
) -> Tuple[List[int], List[str], np.ndarray, np.ndarray]:
    """Aggregate wide series tables across seeds.

    Aligns by series name and step index (1..maxT). Missing values are NaN.
    Returns: (steps, names, mean[T,K], std[T,K])
    """

    if not tables:
        return [], [], np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

    # Names
    if names_order is None:
        names = _union_axis_order([t.names for t in tables])
    else:
        names = list(names_order)
    name_to_idx = {n: i for i, n in enumerate(names)}

    # Steps (assume dense from 1..max)
    max_step = max((max(t.steps) for t in tables if t.steps), default=0)
    steps = list(range(1, max_step + 1))

    per_seed: List[np.ndarray] = []
    for t in tables:
        cur = np.full((max_step, len(names)), np.nan, dtype=np.float32)
        # map columns
        for j, n in enumerate(t.names):
            if n not in name_to_idx:
                continue
            jj = name_to_idx[n]
            for i, step in enumerate(t.steps):
                if step <= 0 or step > max_step:
                    continue
                if i >= t.values.shape[0] or j >= t.values.shape[1]:
                    continue
                cur[step - 1, jj] = t.values[i, j]
        per_seed.append(cur)

    stack = np.stack(per_seed, axis=0).astype(np.float32)
    mean, std = _nanmean_nanstd_no_warn(stack)
    return steps, names, mean, std
