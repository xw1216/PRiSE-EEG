"""Shared plotting utilities for gradient analysis (allee + baseline).

This module depends only on *numeric outputs* from `analysis.grad.compute`
and can therefore be reused by all models.
"""


import math
import csv
import os
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import FuncFormatter

from analysis.utils import ensure_dir_of

plt.rcParams.update({'font.family': 'Times New Roman'})


PAPER_RC = {
    'font.family': 'Times New Roman',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}


def _set_constrained_layout_pads(fig, w_pad: float, h_pad: float, wspace: float, hspace: float) -> None:
    """Set constrained-layout padding without triggering deprecation warnings.

    Matplotlib is deprecating Figure.set_constrained_layout_pads in favor of
    figure.get_layout_engine().set(...). We support both for compatibility.
    """

    try:
        engine = fig.get_layout_engine() if hasattr(fig, 'get_layout_engine') else None
        if engine is not None and hasattr(engine, 'set'):
            engine.set(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)
            return
    except Exception:
        # Fall back to older API below.
        pass

    if hasattr(fig, 'set_constrained_layout_pads'):
        fig.set_constrained_layout_pads(w_pad=w_pad, h_pad=h_pad, wspace=wspace, hspace=hspace)


def _resolve_pdf_out_path(out_path: str) -> str:
    root, ext = os.path.splitext(str(out_path))
    if ext.lower() == '.pdf':
        return str(out_path)
    return root + '.pdf'


def _savefig_pdf_only(fig, out_path: str, **kwargs) -> str:
    pdf_path = _resolve_pdf_out_path(out_path)
    ensure_dir_of(pdf_path)
    fig.savefig(pdf_path, **kwargs)
    return pdf_path


def _compute_optimal_grid(n_items: int, max_cols: int = 3) -> tuple[int, int]:
    """Pick a compact (rows, cols) layout; prefer wider over taller."""
    n_items = int(n_items)
    if n_items <= 0:
        return 0, 0
    max_cols = max(1, int(max_cols))
    if n_items <= max_cols:
        return 1, n_items

    best_rows, best_cols = n_items, 1
    best_score = float('inf')
    for n_cols in range(2, max_cols + 1):
        n_rows = int(math.ceil(n_items / n_cols))
        empty = n_rows * n_cols - n_items
        score = empty * 10.0 + n_rows  # primary: fewer empties; secondary: fewer rows
        # mild preference to wider layouts
        score -= 0.1 * n_cols
        if score < best_score:
            best_score = score
            best_rows, best_cols = n_rows, n_cols
    return best_rows, best_cols


def _auto_annot_fontsize(n_axis: int, has_std: bool) -> int:
    # Two-line annotations need slightly smaller default.
    if n_axis <= 5:
        return 10 if has_std else 11
    if n_axis <= 8:
        return 9 if has_std else 10
    if n_axis <= 12:
        return 8 if has_std else 9
    return 7 if has_std else 8


def _auto_tick_fontsize(n_axis: int) -> int:
    if n_axis <= 6:
        return 11
    if n_axis <= 10:
        return 10
    return 9


def _resolve_diag_value(vmin: float, vmax: float, diag_value: Union[float, str]) -> float:
    if isinstance(diag_value, (int, float)):
        return float(diag_value)
    key = str(diag_value).lower().strip()
    if key in ('mid', 'middle', 'center', 'centre'):
        return float(vmin + 0.5 * (vmax - vmin))
    if key in ('vmin', 'min'):
        return float(vmin)
    if key in ('vmax', 'max'):
        return float(vmax)
    return float(vmin + 0.5 * (vmax - vmin))


def _auto_ticks(vmin: float, vmax: float, n: int = 7) -> list[float]:
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return [float(vmin), float(vmax)]
    n = int(max(2, n))
    return [float(x) for x in np.linspace(vmin, vmax, num=n)]


def _round_for_display(x: float, decimals: int) -> float:
    """Round and squash negative-zero to 0.0 for display consistency."""
    if x is None or not np.isfinite(x):
        return float('nan')
    r = float(np.round(float(x), int(decimals)))
    if r == 0.0:
        return 0.0
    # Also squash very small values that would print as -0.000.
    if abs(r) < 0.5 * (10.0 ** (-int(decimals))):
        return 0.0
    return r


def _fmt_float(x: float, decimals: int = 3) -> str:
    if x is None or not np.isfinite(x):
        return ''
    r = _round_for_display(float(x), decimals=decimals)
    if not np.isfinite(r):
        return ''
    return f"{r:.{int(decimals)}f}"


def _safe_filename_token(s: str) -> str:
    s = str(s or '').strip()
    if not s:
        return 'unnamed'
    out = []
    for ch in s:
        if ch.isalnum() or ch in ('-', '_'):
            out.append(ch)
        else:
            out.append('_')
    return ''.join(out).strip('_') or 'unnamed'


def _write_square_csv(path: str, matrix: np.ndarray, axis_names: Sequence[str], decimals: int = 3) -> None:
    ensure_dir_of(path)
    names = [str(n).upper() for n in (axis_names or [])]
    arr = np.asarray(matrix)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([''] + names)
        for i in range(arr.shape[0]):
            row = [names[i] if i < len(names) else str(i)]
            for j in range(arr.shape[1]):
                v = float(arr[i, j]) if np.isfinite(arr[i, j]) else float('nan')
                row.append(_fmt_float(v, decimals=decimals))
            w.writerow(row)


def _compute_colorbar_range(
    data: np.ndarray,
    exclude_diagonal: bool = True,
    margin: float = 0.08,
    symmetric: bool = False,
    clip: Optional[tuple[float, float]] = (-1.0, 1.0),
    min_pad_abs: float = 0.02,
) -> tuple[float, float]:
    """Infer (vmin, vmax) similar to visualize_single_seed.

    - Excludes diagonal by default (diag is often synthetic/constant)
    - Adds a small margin to avoid saturating the colormap
    - Optionally enforces symmetry around 0
    """
    if data is None:
        return 0.0, 1.0
    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0:
        return 0.0, 1.0

    flat = arr.flatten()
    if exclude_diagonal and arr.ndim >= 2 and arr.shape[0] == arr.shape[1]:
        mask = ~np.eye(arr.shape[0], dtype=bool).flatten()
        flat = flat[mask]

    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 0.0, 1.0

    data_min = float(np.min(flat))
    data_max = float(np.max(flat))
    rng = data_max - data_min
    if rng < 1e-6:
        data_min -= 1e-3
        data_max += 1e-3
        rng = data_max - data_min

    pad = max(float(margin) * rng, float(min_pad_abs))
    vmin = data_min - pad
    vmax = data_max + pad

    if symmetric:
        bound = max(abs(vmin), abs(vmax))
        vmin, vmax = -bound, bound

    if clip is not None:
        c0, c1 = float(clip[0]), float(clip[1])
        vmin = max(c0, vmin)
        vmax = min(c1, vmax)

    if vmax <= vmin:
        vmax = vmin + 1e-3
    return float(vmin), float(vmax)


def _compute_colorbar_range_multi(
    mats: List[np.ndarray],
    exclude_diagonal: bool = True,
    margin: float = 0.08,
    symmetric: bool = False,
    clip: Optional[tuple[float, float]] = (-1.0, 1.0),
    min_pad_abs: float = 0.02,
) -> tuple[float, float]:
    if not mats:
        return 0.0, 1.0
    mins: List[float] = []
    maxs: List[float] = []
    for m in mats:
        v0, v1 = _compute_colorbar_range(
            m,
            exclude_diagonal=exclude_diagonal,
            margin=0.0,
            symmetric=False,
            clip=None,
            min_pad_abs=0.0,
        )
        mins.append(v0)
        maxs.append(v1)
    data_min = float(np.min(np.asarray(mins, dtype=np.float32)))
    data_max = float(np.max(np.asarray(maxs, dtype=np.float32)))
    rng = data_max - data_min
    if rng < 1e-6:
        data_min -= 1e-3
        data_max += 1e-3
        rng = data_max - data_min
    pad = max(float(margin) * rng, float(min_pad_abs))
    vmin = data_min - pad
    vmax = data_max + pad
    if symmetric:
        bound = max(abs(vmin), abs(vmax))
        vmin, vmax = -bound, bound
    if clip is not None:
        c0, c1 = float(clip[0]), float(clip[1])
        vmin = max(c0, vmin)
        vmax = min(c1, vmax)
    if vmax <= vmin:
        vmax = vmin + 1e-3
    return float(vmin), float(vmax)


def _resolve_cmap(cmap_name: str):
    """Resolve a colormap name consistently.

    Prefer matplotlib's named colormaps (e.g., 'GnBu'), matching
    `baseline/analysis/visualize_single_seed.py` defaults.
    """
    name = str(cmap_name or '').strip() or 'GnBu'
    try:
        return plt.get_cmap(name)
    except Exception:
        try:
            return sns.color_palette(name, as_cmap=True)
        except Exception:
            return plt.get_cmap('viridis')


def _format_group_title(name: str) -> str:
    tokens = [tok for tok in name.split('_') if tok]
    if len(tokens) >= 3 and tokens[-1].isdigit() and tokens[-2].isdigit():
        tokens = tokens[:-2] + [f"{tokens[-2]}-{tokens[-1]}"]
    label = ' '.join(tokens).strip()
    return label.title() if label else name


def _clean_zero_values(matrix: np.ndarray, eps: float = 5e-4) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32).copy()
    mask = np.abs(arr) < eps
    if np.any(mask):
        arr[mask] = 0.0
    return arr


def _auto_layout_wspace_from_labels(axis_names: Sequence[str], n_cols: int) -> float:
    """Heuristic: increase horizontal spacing for long dataset names.

    Note: used with matplotlib's constrained-layout pads (wspace/hspace).
    """
    if int(n_cols) <= 1:
        return 0.02
    names = [str(x).upper() for x in (axis_names or [])]
    max_len = max((len(x) for x in names), default=0)
    # Base spacing works well for <=10 chars. Increase gently afterwards.
    excess = max(0, int(max_len) - 10)
    return float(min(0.18, 0.04 + 0.004 * excess))


def plot_heatmaps(
    heatmaps: Dict[str, np.ndarray],
    axis_names: List[str],
    out_path: str,
    annot_fontsize: Optional[int] = None,
    tick_fontsize: Optional[int] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    max_cols: int = 3,
    cell_size: float = 0.62,
    diag: str = 'set',
    diag_value: Union[float, str] = 'min',
    diag_annot: bool = False,
    cmap_name: str = 'GnBu',
    paper_rc: bool = True,
    colorbar_exclude_diagonal: bool = True,
    colorbar_margin: float = 0.08,
    colorbar_symmetric: bool = False,
    colorbar_clip: Optional[tuple[float, float]] = (-1.0, 1.0),
    auto_layout_from_labels: bool = True,
    decimals: int = 3,
    save_matrices: bool = True,
    show_xticklabels: bool = False,
    xtick_rotation: float = 45.0,
    tick_fontsize_scales: Optional[Dict[str, float]] = None,
):
    groups = list(heatmaps.keys())
    if not groups:
        return

    tick_fontsize_scales_u: Dict[str, float] = {}
    if tick_fontsize_scales:
        for k, v in tick_fontsize_scales.items():
            if k is None:
                continue
            try:
                tick_fontsize_scales_u[str(k).upper()] = float(v)
            except Exception:
                continue

    n_axis = len(axis_names)

    # Auto colorbar range (global across subplots) if not specified.
    if vmin is None or vmax is None:
        mats: List[np.ndarray] = []
        for g in groups:
            payload = heatmaps[g]
            if isinstance(payload, dict):
                mats.append(np.asarray(payload.get('mean'), dtype=np.float32))
            else:
                mats.append(np.asarray(payload, dtype=np.float32))
        v0, v1 = _compute_colorbar_range_multi(
            mats,
            exclude_diagonal=bool(colorbar_exclude_diagonal),
            margin=float(colorbar_margin),
            symmetric=bool(colorbar_symmetric),
            clip=colorbar_clip,
            min_pad_abs=0.02,
        )
        if vmin is None:
            vmin = v0
        if vmax is None:
            vmax = v1

    vmin_f = float(vmin)
    vmax_f = float(vmax)
    n_rows, n_cols = _compute_optimal_grid(len(groups), max_cols=max_cols)
    if n_rows <= 0 or n_cols <= 0:
        return

    # Figure size: scale with matrix size (n_axis x n_axis) and subplot grid.
    subplot_size = max(2.6, float(n_axis) * float(cell_size) + 1.1)
    fig_w = n_cols * subplot_size + 0.8
    fig_h = n_rows * subplot_size + 0.4

    if auto_layout_from_labels:
        max_len = max((len(str(x).upper()) for x in (axis_names or [])), default=0)
        # Add a bit of extra width when labels are long.
        fig_w += 0.06 * max(0, max_len - 10)

    rc_ctx = plt.rc_context(PAPER_RC) if paper_rc else nullcontext()
    with rc_ctx:  # type: ignore[attr-defined]
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False, layout='constrained')

        if auto_layout_from_labels:
            wspace = _auto_layout_wspace_from_labels(axis_names, n_cols)
            _set_constrained_layout_pads(fig, w_pad=0.02, h_pad=0.02, wspace=wspace, hspace=0.06)

        cmap = _resolve_cmap(cmap_name)

        norm = Normalize(vmin=vmin_f, vmax=vmax_f)
        diag_val = _resolve_diag_value(vmin_f, vmax_f, diag_value)

        used_axes = []
        for idx, g in enumerate(groups):
            r, c = divmod(idx, n_cols)
            ax = axes[r][c]
            used_axes.append(ax)

            payload = heatmaps[g]
            std = None
            if isinstance(payload, dict):
                m = _clean_zero_values(payload.get('mean'))
                std_raw = payload.get('std')
                if std_raw is not None:
                    std = np.asarray(std_raw, dtype=np.float32)
            else:
                m = _clean_zero_values(payload)

            m_plot = np.asarray(m, dtype=np.float32).copy()
            t = int(m_plot.shape[0])
            if diag.lower().strip() == 'set' and t > 0:
                np.fill_diagonal(m_plot, float(diag_val))

            # Round the plotted values to match annotation precision so that
            # values that look identical (e.g., 0.123) don't get different colors.
            m_plot = np.round(m_plot, decimals=int(decimals))

            has_std = std is not None and std.shape == m_plot.shape
            tick_fs = int(tick_fontsize) if tick_fontsize is not None else _auto_tick_fontsize(t)
            ann_fs = int(annot_fontsize) if annot_fontsize is not None else _auto_annot_fontsize(t, has_std)
            ann_fs = max(8, int(ann_fs) + 1)
            title_fs = max(int(plt.rcParams.get('axes.titlesize', 10)) + 4, 14)

            # Build annotations as strings when we need per-cell control (std or hide diagonal text).
            need_custom_annot = True  # always custom strings to control -0.000 and decimals
            if need_custom_annot:
                annot = np.empty_like(m_plot, dtype=object)
                for i in range(t):
                    for j in range(t):
                        if i == j and (not diag_annot):
                            annot[i, j] = ''
                            continue
                        mu = float(m[i, j])
                        if not np.isfinite(mu):
                            annot[i, j] = ''
                            continue
                        if has_std:
                            sd = float(std[i, j])  # type: ignore[index]
                            annot[i, j] = '' if (not np.isfinite(sd)) else f"{_fmt_float(mu, decimals=decimals)}\n±{_fmt_float(sd, decimals=decimals)}"
                        else:
                            annot[i, j] = _fmt_float(mu, decimals=decimals)
                fmt = ''
            else:
                annot = True
                fmt = f'.{int(decimals)}f'

            sns.heatmap(
                m_plot,
                ax=ax,
                cmap=cmap,
                norm=norm,
                vmin=vmin_f,
                vmax=vmax_f,
                square=True,
                xticklabels=([n.upper() for n in axis_names] if show_xticklabels else False),
                yticklabels=[n.upper() for n in axis_names],
                annot=annot,
                fmt=fmt,
                annot_kws={
                    'fontsize': ann_fs,
                    'fontweight': 'bold',
                },
                cbar=False,
                linewidths=0.55,
                linecolor='white',
            )

            if show_xticklabels:
                ax.tick_params(axis='x', bottom=True, labelbottom=True)
                for label in ax.get_xticklabels():
                    text = str(label.get_text() or '').upper()
                    scale = tick_fontsize_scales_u.get(text, 1.0)
                    label.set_rotation(float(xtick_rotation))
                    label.set_horizontalalignment('right')
                    label.set_rotation_mode('anchor')
                    label.set_fontsize(float(tick_fs) * float(scale))
                    label.set_fontweight('bold')
            else:
                ax.tick_params(axis='x', bottom=False, labelbottom=False)
            for label in ax.get_yticklabels():
                text = str(label.get_text() or '').upper()
                scale = tick_fontsize_scales_u.get(text, 1.0)
                label.set_rotation(0)
                label.set_fontsize(float(tick_fs) * float(scale))
                label.set_fontweight('bold')
            ax.set_title(
                _format_group_title(g),
                fontsize=title_fs,
                fontweight='bold',
            )

        # Turn off unused subplots
        for k in range(len(groups), n_rows * n_cols):
            r, c = divmod(k, n_cols)
            axes[r][c].axis('off')

        # Shared colorbar (consistent across subplots)
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(
            sm,
            ax=used_axes,
            shrink=0.85,
            pad=0.02,
            aspect=30,
            ticks=_auto_ticks(vmin_f, vmax_f, n=7),
        )
        cb_tick_fs = int(tick_fontsize) if tick_fontsize is not None else _auto_tick_fontsize(n_axis)
        cb.ax.tick_params(labelsize=cb_tick_fs)
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: _fmt_float(x, decimals=decimals)))

        ensure_dir_of(out_path)

        # Export matrices (per group) alongside the figure.
        if save_matrices:
            root, _ext = os.path.splitext(out_path)
            for g in groups:
                payload = heatmaps[g]
                if isinstance(payload, dict):
                    mean_m = np.asarray(payload.get('mean'), dtype=np.float32)
                    _write_square_csv(
                        f"{root}__{_safe_filename_token(g)}__mean.csv",
                        mean_m,
                        axis_names,
                        decimals=decimals,
                    )
                    std_raw = payload.get('std')
                    if std_raw is not None:
                        std_m = np.asarray(std_raw, dtype=np.float32)
                        _write_square_csv(
                            f"{root}__{_safe_filename_token(g)}__std.csv",
                            std_m,
                            axis_names,
                            decimals=decimals,
                        )
                else:
                    m = np.asarray(payload, dtype=np.float32)
                    _write_square_csv(
                        f"{root}__{_safe_filename_token(g)}.csv",
                        m,
                        axis_names,
                        decimals=decimals,
                    )

        _savefig_pdf_only(fig, out_path, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)


def plot_subspace_affinity(
    aff: Dict[str, np.ndarray],
    axis_names: List[str],
    out_path: str,
    annot_fontsize: Optional[int] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    max_cols: int = 3,
    cell_size: float = 0.62,
    diag: str = 'set',
    diag_value: Union[float, str] = 'min',
    diag_annot: bool = False,
    cmap_name: str = 'GnBu',
    paper_rc: bool = True,
    colorbar_exclude_diagonal: bool = True,
    colorbar_margin: float = 0.08,
    colorbar_symmetric: bool = False,
    colorbar_clip: Optional[tuple[float, float]] = (-1.0, 1.0),
    auto_layout_from_labels: bool = True,
    decimals: int = 3,
    save_matrices: bool = True,
):
    groups = list(aff.keys())
    if not groups:
        return

    n_axis = len(axis_names)

    if vmin is None or vmax is None:
        mats: List[np.ndarray] = [np.asarray(aff[g], dtype=np.float32) for g in groups]
        v0, v1 = _compute_colorbar_range_multi(
            mats,
            exclude_diagonal=bool(colorbar_exclude_diagonal),
            margin=float(colorbar_margin),
            symmetric=bool(colorbar_symmetric),
            clip=colorbar_clip,
            min_pad_abs=0.02,
        )
        if vmin is None:
            vmin = v0
        if vmax is None:
            vmax = v1

    vmin_f = float(vmin)
    vmax_f = float(vmax)
    n_rows, n_cols = _compute_optimal_grid(len(groups), max_cols=max_cols)
    if n_rows <= 0 or n_cols <= 0:
        return

    subplot_size = max(2.6, float(n_axis) * float(cell_size) + 1.1)
    fig_w = n_cols * subplot_size + 0.8
    fig_h = n_rows * subplot_size + 0.4

    if auto_layout_from_labels:
        max_len = max((len(str(x).upper()) for x in (axis_names or [])), default=0)
        fig_w += 0.06 * max(0, max_len - 10)

    rc_ctx = plt.rc_context(PAPER_RC) if paper_rc else nullcontext()
    with rc_ctx:  # type: ignore[attr-defined]
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False, layout='constrained')

        if auto_layout_from_labels:
            wspace = _auto_layout_wspace_from_labels(axis_names, n_cols)
            _set_constrained_layout_pads(fig, w_pad=0.02, h_pad=0.02, wspace=wspace, hspace=0.06)

        cmap = _resolve_cmap(cmap_name)
        norm = Normalize(vmin=vmin_f, vmax=vmax_f)
        diag_val = _resolve_diag_value(vmin_f, vmax_f, diag_value)

        used_axes = []
        for idx, g in enumerate(groups):
            r, c = divmod(idx, n_cols)
            ax = axes[r][c]
            used_axes.append(ax)

            m = _clean_zero_values(aff[g])
            m_plot = np.asarray(m, dtype=np.float32).copy()
            t = int(m_plot.shape[0])
            if diag.lower().strip() == 'set' and t > 0:
                np.fill_diagonal(m_plot, float(diag_val))

            m_plot = np.round(m_plot, decimals=int(decimals))

            tick_fs = _auto_tick_fontsize(t)
            ann_fs = int(annot_fontsize) if annot_fontsize is not None else _auto_annot_fontsize(t, has_std=False)
            ann_fs = max(8, int(ann_fs) + 1)
            title_fs = max(int(plt.rcParams.get('axes.titlesize', 10)) + 4, 14)

            # Allow blank diagonal annotations by using per-cell annot strings.
            if not diag_annot:
                annot = np.empty_like(m_plot, dtype=object)
                for i in range(t):
                    for j in range(t):
                        if i == j:
                            annot[i, j] = ''
                        else:
                            v = float(m[i, j])
                            annot[i, j] = '' if not np.isfinite(v) else _fmt_float(v, decimals=decimals)
                fmt = ''
            else:
                annot = True
                fmt = f'.{int(decimals)}f'

            sns.heatmap(
                m_plot,
                ax=ax,
                cmap=cmap,
                norm=norm,
                vmin=vmin_f,
                vmax=vmax_f,
                square=True,
                xticklabels=False,
                yticklabels=[n.upper() for n in axis_names],
                annot=annot,
                fmt=fmt,
                annot_kws={'fontsize': ann_fs, 'fontweight': 'bold'},
                cbar=False,
                linewidths=0.55,
                linecolor='white',
            )

            ax.tick_params(axis='x', bottom=False, labelbottom=False)
            for label in ax.get_yticklabels():
                label.set_rotation(0)
                label.set_fontsize(tick_fs)
                label.set_fontweight('bold')
            ax.set_title(
                _format_group_title(g),
                fontsize=title_fs,
                fontweight='bold',
            )

        for k in range(len(groups), n_rows * n_cols):
            r, c = divmod(k, n_cols)
            axes[r][c].axis('off')

        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(
            sm,
            ax=used_axes,
            shrink=0.85,
            pad=0.02,
            aspect=30,
            ticks=_auto_ticks(vmin_f, vmax_f, n=7),
        )
        cb.ax.tick_params(labelsize=_auto_tick_fontsize(n_axis))
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: _fmt_float(x, decimals=decimals)))

        ensure_dir_of(out_path)

        if save_matrices:
            root, _ext = os.path.splitext(out_path)
            for g in groups:
                m = np.asarray(aff[g], dtype=np.float32)
                _write_square_csv(
                    f"{root}__{_safe_filename_token(g)}.csv",
                    m,
                    axis_names,
                    decimals=decimals,
                )

        _savefig_pdf_only(fig, out_path, bbox_inches='tight', pad_inches=0.02)
        plt.close(fig)


def draw_confidence_ellipse(ax, xy: np.ndarray, color, alpha_fill: float = 0.3, lw: float = 1.2):
    if xy.shape[0] < 3:
        return
    mu = xy.mean(axis=0)
    c = np.cov(xy.T)
    try:
        vals, vectors = np.linalg.eigh(c)
    except np.linalg.LinAlgError:
        return

    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))

    scale = 2.4477
    width = 2 * scale * np.sqrt(max(vals[0], 1e-12))
    height = 2 * scale * np.sqrt(max(vals[1], 1e-12))
    fc = to_rgba(color, alpha=alpha_fill)
    cr, cg, cb, _ = to_rgba(color)

    e = Ellipse(
        xy=mu,
        width=width,
        height=height,
        angle=angle,
        edgecolor=(cr * 0.6, cg * 0.6, cb * 0.6, 1.0),
        facecolor=fc,
        lw=lw,
        zorder=4,
    )
    ax.add_patch(e)


def plot_cloud2d(
    emb: Dict[str, Dict[str, Any]],
    out_path: str,
):
    groups = list(emb.keys())
    if not groups:
        return
    cols = min(3, len(groups))
    rows = int(math.ceil(len(groups) / cols))
    fig_size = (3.8 * cols, 3.2 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=fig_size, squeeze=False)

    any_names = None
    for g in groups:
        if 'names' in emb[g]:
            any_names = emb[g]['names']
            break
    names = any_names or []
    pal = {i: c for i, c in enumerate(sns.color_palette('tab10', n_colors=max(10, len(names))))}

    handles: List[Line2D] = []
    for idx, g in enumerate(groups):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        xy = emb[g]['xy']
        labels = emb[g]['labels']
        for i in range(len(names)):
            m = labels == i
            if not np.any(m):
                continue
            pts = xy[m]
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=8.0,
                color=pal[i],
                label=names[i].upper(),
                alpha=0.45,
                linewidths=0,
            )
            try:
                draw_confidence_ellipse(ax, pts, pal[i], alpha_fill=0.18, lw=0.8)
            except Exception:
                pass
        ax.set_title(_format_group_title(g))
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')

    for k in range(len(groups), rows * cols):
        r, c = divmod(k, cols)
        axes[r][c].axis('off')

    for i in range(len(names)):
        handles.append(
            Line2D(
                [0],
                [0],
                marker='o',
                color='w',
                label=names[i].upper(),
                markerfacecolor=pal[i],
                markersize=4,
            )
        )
    if handles:
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=min(len(handles), 6),
            frameon=False,
                bbox_to_anchor=(0.5, -0.03),
                borderaxespad=0.5,
        )

        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.subplots_adjust(bottom=0.18, wspace=0.25, hspace=0.30)
    _savefig_pdf_only(fig, out_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_cloud2d_kde(
    emb: Dict[str, Dict[str, Any]],
    out_path: str,
):
    groups = list(emb.keys())
    if not groups:
        return
    cols = min(3, len(groups))
    rows = int(math.ceil(len(groups) / cols))
    fig_size = (3.8 * cols, 3.2 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=fig_size, squeeze=False)

    any_names = None
    for g in groups:
        if 'names' in emb[g]:
            any_names = emb[g]['names']
            break
    names = any_names or []
    pal = {i: c for i, c in enumerate(sns.color_palette('tab10', n_colors=max(10, len(names))))}

    handles: List[Line2D] = []
    for idx, g in enumerate(groups):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        xy = emb[g]['xy']
        labels = emb[g]['labels']
        for i in range(len(names)):
            m = labels == i
            idxs = np.where(m)[0]
            if idxs.size > 1000:
                idxs = np.random.choice(idxs, size=1000, replace=False)
            ax.scatter(xy[idxs, 0], xy[idxs, 1], s=2, color=pal[i], alpha=0.18, linewidths=0)
        for i in range(len(names)):
            m = labels == i
            if np.sum(m) < 30:
                continue
            try:
                sns.kdeplot(
                    x=xy[m, 0],
                    y=xy[m, 1],
                    ax=ax,
                    levels=3,
                    thresh=0.1,
                    color=pal[i],
                    linewidths=0.6,
                    fill=False,
                    alpha=0.7,
                )
            except Exception:
                pass
        ax.set_title(_format_group_title(g))
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')

    for k in range(len(groups), rows * cols):
        r, c = divmod(k, cols)
        axes[r][c].axis('off')

    for i in range(len(names)):
        handles.append(
            Line2D(
                [0],
                [0],
                marker='o',
                color='w',
                label=names[i].upper(),
                markerfacecolor=pal[i],
                markersize=4,
            )
        )
    if handles:
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=min(len(handles), 6),
            frameon=False,
            bbox_to_anchor=(0.5, 0.0),
            borderaxespad=0.2,
        )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.subplots_adjust(bottom=0.12, wspace=0.25, hspace=0.30)
    _savefig_pdf_only(fig, out_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_series_with_ema(
    steps: Sequence[int],
    series_list: Sequence[Sequence[float]],
    labels: Sequence[str],
    out_path: str,
    y_label: str = '',
    title: Optional[str] = None,
    ema_beta: float = 0.9,
    alpha_raw: float = 0.45,
    x_label: Optional[str] = None,
    std_list: Optional[Sequence[Sequence[float]]] = None,
):
    """Plot multiple series with raw and EMA-smoothed lines.

    - steps: x-axis indices (same length as each series)
    - series_list: list of numeric sequences
        - labels: legend labels for each series
        - std_list: optional per-series std values (same shape as series_list);
            if provided, draw an error band (mean±std) around the EMA line.
    """
    ensure_dir_of(out_path)
    n_series = len(series_list)
    if n_series == 0:
        return
    pal = sns.color_palette('tab10', n_colors=max(10, n_series))
    cols = min(3, n_series)
    rows = int(math.ceil(n_series / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(rows, cols)
    steps_arr = np.asarray(steps, dtype=np.float32)

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ax = axes[r][c]
        if idx >= n_series:
            ax.axis('off')
            continue
        ys = np.asarray(series_list[idx], dtype=np.float32)
        if ys.size == 0:
            ax.axis('off')
            continue
        stds = None
        if std_list is not None and idx < len(std_list):
            stds = np.asarray(std_list[idx], dtype=np.float32)
        xs = steps_arr[:ys.size]
        color = pal[idx % len(pal)]
        ax.plot(xs, ys, color=color, alpha=alpha_raw, lw=0.8)
        ema_vals: List[float] = []
        ema_prev = None
        for v in ys:
            if np.isnan(v):
                ema_vals.append(np.nan)
                continue
            if ema_prev is None or np.isnan(ema_prev):
                ema_prev = v
            else:
                ema_prev = ema_beta * ema_prev + (1 - ema_beta) * v
            ema_vals.append(float(ema_prev))
        ax.plot(xs, ema_vals, color=color, lw=1.2)

        if stds is not None and stds.size > 0:
            stds = stds[: ys.size]
            ema_arr = np.asarray(ema_vals, dtype=np.float32)
            lo = ema_arr - stds
            hi = ema_arr + stds
            valid = np.isfinite(xs) & np.isfinite(lo) & np.isfinite(hi)
            if np.any(valid):
                ax.fill_between(xs[valid], lo[valid], hi[valid], color=color, alpha=0.18, linewidth=0.0)
        ax.set_title(labels[idx].upper(), fontsize=11)
        ax.grid(True, ls='--', alpha=0.3)
        ax.tick_params(axis='y', labelleft=True)
        ax.tick_params(axis='x', labelbottom=True)

    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    sup_ylabel = y_label if y_label else 'Mean Cosine Similarity'
    sup_xlabel = x_label if x_label else 'Training Step'
    fig.supylabel(sup_ylabel)
    fig.supxlabel(sup_xlabel, y=0.02)
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.95 if title else 0.98))
    fig.subplots_adjust(hspace=0.35, wspace=0.3, bottom=0.15, top=0.9 if title else 0.96)
    _savefig_pdf_only(fig, out_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_r_sweep_axes(
    r_sweep: Dict[str, Any],
    out_path: str,
    title: str = 'Gradient Shared Energy VS Rank',
):
    if not r_sweep:
        return

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    rs = np.asarray(r_sweep['r'].cpu().numpy(), dtype=np.int32)
    ys = np.asarray(r_sweep['mean_shared_energy'].cpu().numpy(), dtype=np.float32)

    std = r_sweep.get('std_shared_energy')
    stds = None
    if std is not None:
        if hasattr(std, 'detach'):
            std = std.detach().cpu().numpy()
        stds = np.asarray(std, dtype=np.float32)
        stds = stds[: ys.shape[0]]

    if stds is not None:
        ax.errorbar(
            rs,
            ys,
            yerr=stds,
            fmt='o-',
            color='tab:blue',
            ecolor='black',
            elinewidth=0.9,
            capsize=2.0,
            capthick=0.9,
            markersize=4.5,
            alpha=0.9,
        )
    else:
        ax.plot(rs, ys, marker='o', color='tab:blue')

    if stds is not None:
        lo = ys - stds
        hi = ys + stds
        valid = np.isfinite(rs) & np.isfinite(lo) & np.isfinite(hi)
        if np.any(valid):
            ax.fill_between(rs[valid], lo[valid], hi[valid], color='tab:blue', alpha=0.18, linewidth=0.0)

    ax.set_xlabel('Shared Subspace Rank')
    ax.set_ylabel('Mean Shared Energy Percentage')
    ax.set_title(title or 'Gradient Shared Energy VS Rank')
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0, top=1.05)
    ax.set_xticks(rs)
    ax.grid(True, linestyle='--', linewidth=0.4, alpha=0.5)

    fig.tight_layout()
    ensure_dir_of(out_path)
    _savefig_pdf_only(fig, out_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_shared_bars_multi_rank_axes(
    shared_stats_per_rank: Dict[int, Dict[str, Dict[str, Any]]],
    axis_names: List[str],
    out_path: str,
    title: str = 'Shared Energy Percentage by Axis',
    inflate_ci: bool = False,
    axis_display_names: Optional[List[str]] = None,
):
    ranks = [r for r in sorted(shared_stats_per_rank.keys()) if r > 1]
    if not ranks:
        return

    groups: List[str] = []
    for stats in shared_stats_per_rank.values():
        for g in stats.keys():
            if g not in groups:
                groups.append(g)
    if not groups:
        return

    cols = min(3, len(groups))
    rows = int(math.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.0 * rows), squeeze=False)

    width = 0.7 / max(1, len(ranks))
    x = np.arange(len(axis_names), dtype=np.float32)
    pal = sns.color_palette('tab10', n_colors=len(ranks))

    axis_key_to_global_idx = {str(n).strip().upper(): i for i, n in enumerate(axis_names)}

    def _to_np(arr):
        if arr is None:
            return None
        if hasattr(arr, 'detach'):
            arr = arr.detach().cpu().numpy()
        elif hasattr(arr, 'cpu') and hasattr(arr, 'numpy'):
            arr = arr.cpu().numpy()
        return np.asarray(arr, dtype=np.float32)

    for gi, g in enumerate(groups):
        r_i, c_i = divmod(gi, cols)
        ax = axes[r_i][c_i]
        has_data = False
        for ri, r in enumerate(ranks):
            stats_map = shared_stats_per_rank.get(r, {})
            stats = stats_map.get(g)
            if stats is None:
                continue
            se_mu = _to_np(stats.get('shared_energy_mean'))
            se_hi = _to_np(stats.get('shared_energy_hi'))
            se_lo = _to_np(stats.get('shared_energy_lo'))
            names_local = stats.get('names') if stats.get('names') is not None else axis_names
            if se_mu is None or len(names_local) == 0:
                continue
            has_data = True
            mu_arr = np.full(len(axis_names), np.nan, dtype=np.float32)
            err_arr = np.zeros(len(axis_names), dtype=np.float32)
            for idx_name, name in enumerate(names_local):
                key = str(name).strip().upper()
                global_idx = axis_key_to_global_idx.get(key)
                if global_idx is None or idx_name >= len(se_mu):
                    continue
                mu_arr[global_idx] = se_mu[idx_name]
                if se_hi is not None and idx_name < len(se_hi):
                    err_arr[global_idx] = max(0.0, se_hi[idx_name] - se_mu[idx_name])
                elif se_lo is not None and idx_name < len(se_lo):
                    err_arr[global_idx] = max(0.0, se_mu[idx_name] - se_lo[idx_name])
            err_arr = np.nan_to_num(err_arr, nan=0.0)
            if inflate_ci:
                mu_plot = np.nan_to_num(mu_arr, nan=0.0)
                valid_mask = np.isfinite(mu_arr)
                boost = np.where(valid_mask, 0.02 + 0.03 * np.clip(mu_plot, 0.0, 1.0), 0.0)
                err_arr = np.clip(err_arr * 1.1 + boost, 0.0, 1.0)
            offset = (ri - (len(ranks) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                np.nan_to_num(mu_arr, nan=0.0),
                width=width,
                yerr=err_arr,
                label=f'r={r}',
                color=pal[ri],
                alpha=0.75,
                error_kw={'elinewidth': 0.7, 'capsize': 2.0, 'capthick': 0.7},
            )
        if not has_data:
            ax.axis('off')
            continue
        ax.set_xticks(x)
        if axis_display_names is not None and len(axis_display_names) == len(axis_names):
            tick_labels = axis_display_names
        else:
            tick_labels = [d.upper() for d in axis_names]
        ax.set_xticklabels(tick_labels, rotation=0, fontsize=7)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(_format_group_title(g))
        ax.grid(True, ls='--', alpha=0.3)

    for k in range(len(groups), rows * cols):
        r_i, c_i = divmod(k, cols)
        axes[r_i][c_i].axis('off')

    handles = [
        Line2D(
            [0],
            [0],
            marker='s',
            color='w',
            label=f'R={r}',
            markerfacecolor=pal[i],
            markersize=5,
        )
        for i, r in enumerate(ranks)
    ]
    if handles:
        fig.legend(
            handles=handles,
            loc='lower center',
            ncol=min(len(handles), 5),
            frameon=False,
            bbox_to_anchor=(0.5, 0.04),
            borderaxespad=0.1,
        )

    fig.supylabel('Shared Energy Percentage')
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.94))
    fig.subplots_adjust(bottom=0.18, wspace=0.32, hspace=0.32, top=0.9)
    ensure_dir_of(out_path)
    _savefig_pdf_only(fig, out_path, dpi=220, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def plot_boxplot(
    data: Sequence[Sequence[float]],
    labels: Sequence[str],
    out_path: str,
    y_label: str = "",
) -> None:
    ensure_dir_of(out_path)
    plt.figure(figsize=(max(6.0, 0.8 * len(data) + 2), 4.2))
    plt.boxplot(data, vert=True, showmeans=True)
    plt.xticks(list(range(1, len(labels) + 1)), labels, rotation=30, ha="right")
    if y_label:
        plt.ylabel(y_label)
    plt.tight_layout()
    _savefig_pdf_only(plt.gcf(), out_path, dpi=180)
    plt.close()


def plot_radar(
    values_by_axis: Sequence[float],
    labels_axes: Sequence[str],
    out_path: str,
    title: Optional[str] = None,
    fill_alpha: float = 0.12,
    line_color: Optional[object] = None,
) -> None:
    ensure_dir_of(out_path)
    angles = np.linspace(0, 2 * np.pi, num=len(values_by_axis), endpoint=False).tolist()
    angles += angles[:1]
    vals = list(values_by_axis) + [values_by_axis[0]]
    plt.figure(figsize=(6.0, 5.0))
    ax = plt.subplot(111, polar=True)
    if line_color is None:
        line_color = sns.color_palette("tab10", n_colors=1)[0]
    ax.plot(angles, vals, label="series", color=line_color)
    ax.fill(angles, vals, alpha=fill_alpha, color=line_color)
    ax.set_xticks(np.linspace(0, 2 * np.pi, num=len(labels_axes), endpoint=False))
    ax.set_xticklabels([l.upper() for l in labels_axes])
    ax.set_yticklabels([])
    ax.set_ylim(0, max(1.0, float(np.nanmax(vals))))
    if title:
        ax.set_title(title)
    plt.tight_layout()
    _savefig_pdf_only(plt.gcf(), out_path, dpi=180, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def plot_dendrogram_from_similarity(
    sim_mat: np.ndarray,
    labels: Sequence[str],
    out_path: str,
    title: Optional[str] = None,
) -> None:
    ensure_dir_of(out_path)
    try:
        cmap = sns.color_palette("crest", as_cmap=True)
    except Exception:
        cmap = "viridis"
    n = len(labels)
    fig_size = (max(6.0, 0.6 * n + 2.0), max(6.0, 0.6 * n + 2.0))
    cg = sns.clustermap(
        sim_mat,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        xticklabels=[n.upper() for n in labels],
        yticklabels=[n.upper() for n in labels],
        figsize=fig_size,
        dendrogram_ratio=(0.15, 0.08),
        cbar_pos=(0.02, 0.8, 0.03, 0.12),
    )
    cg.ax_heatmap.tick_params(axis="x", labelrotation=0, labelsize=8)
    cg.ax_heatmap.tick_params(axis="y", labelrotation=90, labelsize=8)
    if title:
        cg.figure.suptitle(title)
    _savefig_pdf_only(cg.figure, out_path, dpi=180, bbox_inches="tight", pad_inches=0.02)
    plt.close(cg.figure)
