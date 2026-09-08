#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Former dataset-wise encoder gradient similarity under finetune classification.

This mirrors the behavior/style of baseline grad scripts (e.g. CBraMod/LABRAM):
- Load a finetune checkpoint (full model: encoder + heads)
- For each finetune dataset, run consecutive CE-only optimization steps
  (reset model to ckpt before switching datasets)
- Collect encoder gradients only (exclude heads; optionally exclude decoder-only parts)
- Aggregate gradient samples per dataset and compute similarities:
  * Heatmap: pairwise-sampled cosine mean/std per dataset pair
  * Subspace affinity: top-k singular-value affinity
  * 2D embedding: PCA projection for visualization

Extra requirements for Former:
- Support 3 encoder grouping modes:
  1) patch+backbone: patch embedding (patchify + patch_embed) vs backbone
  2) backbone: only backbone (single group)
  3) encoder: whole encoder (single group)
- Exclude from encoder params:
  - classification heads: classifiers.* and fusion.* (already outside encoder)
  - MoE routed experts: *.ffn.experts.* (keep *.ffn.shared_experts.*)
  - st_corr dataset projection adapter: *.st_corr.ds_adapters.*

"""

import argparse
import csv
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Sequence, Literal

import datasets
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from common.path import get_conf_file_path
from common.utils import setup_yaml
from common.type import EncoderTaskType, TrainStage
from data.processor.wrapper import get_dataset_n_class, get_dataset_shape_info
from model.conf import FormerSetupArgs
from model.model import FormerMixedFinetune
from model import lora as former_lora
from training.distributed.loader import create_finetune_loader_list

from analysis.compute import (
    GradStore,
    compute_axis_heatmap_pairwise_mean,
    compute_subspace_affinity,
    compute_2d_embeddings,
    compute_axis_shared_specific,
    r_sweep_shared_energy_axes,
)
from analysis.aggregate import (
    SeriesTable,
    aggregate_square_matrices,
    aggregate_wide_series,
    read_square_csv,
    read_wide_series_csv,
)
from analysis.plot import (
    plot_cloud2d,
    plot_cloud2d_kde,
    plot_heatmaps,
    plot_series_with_ema,
    plot_subspace_affinity,
    plot_r_sweep_axes,
    plot_shared_bars_multi_rank_axes,
)
from analysis.utils import (
    HashingProjector,
    flatten_from_grads,
    set_seeds,
    strip_all_suffixes,
    export_group_matrix_csv,
)


# -----------------------------
# CLI and run configuration
# -----------------------------


@dataclass
class RunArgs:
    conf: str
    ckpts: List[str]
    seeds: List[int]
    run_dir: Optional[str] = None
    checkpoint_mode: Literal["pretrained", "finetune"] = "finetune"
    steps: int = 256
    batch_size: int = 16
    proj_dim: int = 512
    subspace_k: List[int] = field(default_factory=lambda: [3, 4, 5, 6])
    shared_ranks: List[int] = field(default_factory=list)
    r_sweep_ranks: List[int] = field(default_factory=list)
    max_cloud_points: int = 512
    split: str = "train"
    lr: float = 5e-5
    log_interval: int = 25
    ema_beta: float = 0.9

    group_mode: str = "patch+backbone"  # patch+backbone | backbone | encoder




# -----------------------------
# Config, dataloaders, models
# -----------------------------


def load_config(args: RunArgs) -> FormerSetupArgs:
    setup_yaml()

    conf_path = get_conf_file_path(args.conf)
    base_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    file_cfg = OmegaConf.load(conf_path) if conf_path else OmegaConf.create({})
    merged = OmegaConf.merge(base_cfg, file_cfg)
    merged = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    cfg = FormerSetupArgs.model_validate(merged)

    # Enforce finetune stage for loader/model.
    cfg.stage = TrainStage.FINETUNE
    cfg.model.is_finetune = True

    cfg.data.batch_size = int(args.batch_size)
    cfg.ft.batch_size = int(args.batch_size)
    cfg.conf_file = conf_path
    return cfg


def build_ds_dict(cfg: FormerSetupArgs) -> Dict[str, int]:
    return {ds_name: get_dataset_n_class(ds_name, ds_conf) for ds_name, ds_conf in cfg.ft.datasets.items()}


def _calc_query_groups(cfg: FormerSetupArgs) -> int:
    m = cfg.model
    n_queries = int(m.n_query_channel_groups)
    if m.use_query_dynamic:
        if m.use_gumbel_query_selection:
            n_queries += int(m.gumbel_top_k)
        else:
            n_queries += int(m.n_query_dynamic_groups)
    return int(n_queries)


def build_ds_shape_info(cfg: FormerSetupArgs) -> Optional[Dict[str, tuple[int, int, int]]]:
    if not cfg.model.classifier_args.use_montage_heads:
        return None

    patch_size = int(cfg.model.patch_size)
    embed_dim = int(cfg.model.dim)
    fs = int(cfg.fs)
    n_queries = _calc_query_groups(cfg)

    out: Dict[str, tuple[int, int, int]] = {}
    for ds_name, ds_conf in cfg.ft.datasets.items():
        shape_info_raw = get_dataset_shape_info(ds_name, ds_conf, fs)
        for montage_key, (n_timepoints, _n_channels_unused) in shape_info_raw.items():
            n_patches = int(n_timepoints) // patch_size
            out[montage_key] = (n_patches, n_queries, embed_dim)
    return out


def apply_lora_if_enabled(model: torch.nn.Module, cfg: FormerSetupArgs):
    lora_args = cfg.ft.lora
    if not getattr(lora_args, 'use_lora', False):
        return model

    model, injected = former_lora.inject_lora(
        model=model,
        target_modules=list(lora_args.lora_target_modules),
        r=int(lora_args.lora_r),
        lora_alpha=int(lora_args.lora_alpha),
        lora_dropout=float(lora_args.lora_dropout),
        verbose=True,
    )
    if injected:
        print(f"[lora] injected {len(injected)} modules")
    return model


def build_model(cfg: FormerSetupArgs, ds_dict: Dict[str, int], device: torch.device) -> FormerMixedFinetune:
    ds_shape_info = build_ds_shape_info(cfg)
    model = FormerMixedFinetune(cfg=cfg.model, ds_dict=ds_dict, ds_shape_info=ds_shape_info)
    model = apply_lora_if_enabled(model, cfg)
    model = model.to(device)
    model.train()
    return model


def load_model_weights(
    model: FormerMixedFinetune,
    ckpt_path: str,
    checkpoint_mode: Literal["pretrained", "finetune"],
    device: torch.device,
) -> None:
    if checkpoint_mode == 'finetune':
        model.load_finetune_weights(ckpt_path, device=device)
    else:
        missing, unexpected = model.load_pretrained_weights(ckpt_path, device=device)
        if missing:
            print(f"[ckpt] missing keys: {missing}")
        if unexpected:
            print(f"[ckpt] unexpected keys: {unexpected}")

    model.train()


def build_encoder_param_groups_former(
    model: torch.nn.Module,
    group_mode: str,
) -> Tuple[List[str], Dict[str, int], Dict[str, List[str]], Dict[str, int]]:
    """Return (param_names_in_order, name_to_idx, group->param_names, size_map)."""

    group_mode = str(group_mode).lower().strip()
    if group_mode not in ("patch+backbone", "backbone", "encoder"):
        raise ValueError(f"Unknown group_mode: {group_mode}")

    def _excluded(name: str) -> bool:
        # Non-encoder modules
        if name.startswith('classifiers.') or name.startswith('fusion.'):
            return True
        if not name.startswith('encoder.'):
            return True

        # Required exclusions
        if '.ffn.experts.' in name:
            return True
        if '.st_corr.ds_adapters.' in name:
            return True

        # Decoder-only / reconstruction-only modules (not affecting CE path)
        if name.startswith('encoder.anti_qformer.'):
            return True
        if name.startswith('encoder.recon_t.') or name.startswith('encoder.recon_f.'):
            return True
        if name.startswith('encoder.decoder_query.'):
            return True

        return False

    def _is_patch_embedding(name: str) -> bool:
        return name.startswith('encoder.patchify.') or name.startswith('encoder.patch_embed.')

    names: List[str] = []
    size_map: Dict[str, int] = {}

    for name, param in model.named_parameters():
        if _excluded(name):
            continue
        names.append(name)
        size_map[name] = int(param.numel())

    # stable order
    names = sorted(names)
    name_to_idx = {n: i for i, n in enumerate(names)}

    group_to_names: Dict[str, List[str]] = {}

    if group_mode == 'encoder':
        group_to_names['encoder'] = names
    elif group_mode == 'backbone':
        group_to_names['backbone'] = [n for n in names if not _is_patch_embedding(n)]
    else:
        group_to_names['patch_embedding'] = [n for n in names if _is_patch_embedding(n)]
        group_to_names['backbone'] = [n for n in names if not _is_patch_embedding(n)]

    # drop empty groups
    group_to_names = {g: ns for g, ns in group_to_names.items() if len(ns) > 0}
    if not group_to_names:
        raise RuntimeError("No encoder parameters selected after filtering")

    return names, name_to_idx, group_to_names, size_map


def cycle_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, np.ndarray):
            t = torch.from_numpy(v)
            if t.dtype in (torch.int32, torch.int64, torch.int16, torch.uint8, torch.long):
                t = t.long()
            else:
                t = t.float()
            out[k] = t.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def run_one_ckpt(
    args: RunArgs,
    cfg: FormerSetupArgs,
    device: torch.device,
    ds_list: List[str],
    loader_list: List[DataLoader],
    ds_dict: Dict[str, int],
    out_dir: Path,
    ckpt_path: str,
    checkpoint_mode: Literal["pretrained", "finetune"],
    seed: int,
):
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"\n=== Running for ckpt: {ckpt_path} -> {out_dir} ===")

    amp_enabled = device.type == 'cuda'
    amp_dtype = torch.bfloat16
    projector = HashingProjector(args.proj_dim, int(seed))

    ds_names: List[str] = list(cfg.ft.datasets.keys())
    store: Optional[GradStore] = None

    steps = int(args.steps)
    for ld_idx, loader in enumerate(loader_list):
        model = build_model(cfg, ds_dict, device)
        load_model_weights(model, ckpt_path, checkpoint_mode, device)
        optim = torch.optim.Adam(model.parameters(), lr=float(args.lr))

        names, name_to_idx, group_names, size_map = build_encoder_param_groups_former(
            model,
            group_mode=str(args.group_mode),
        )
        param_by_name = dict(model.named_parameters())
        param_list = [param_by_name[n] for n in names]
        sizes_in_order = [size_map[n] for n in names]

        if store is None:
            store = GradStore(sorted(group_names.keys()), ds_names)
            try:
                with open(out_dir / 'group_params.json', 'w') as f:
                    json.dump({g: sorted(list(ns)) for g, ns in group_names.items()}, f, indent=2)
            except Exception:
                pass
        assert store is not None

        cyc = cycle_loader(loader)
        ds_name_cur = ds_names[ld_idx] if ld_idx < len(ds_names) else ds_list[ld_idx]
        for step in range(steps):
            batch = next(cyc)
            batch_gpu = move_batch_to_device(batch, device)

            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                montage = batch_gpu['montage'][0]
                x = batch_gpu['data'].to(device, dtype=torch.float32)
                chs = batch_gpu['chs'].to(device)

                _y_hat, _y, logits, _moe_loss, _cls_feature = model(
                    x=x,
                    chs=chs,
                    task_type=EncoderTaskType.CLS,
                    montage=montage,
                )
                labels = batch_gpu['label'].to(device, dtype=torch.long)
                num_classes = int(logits.shape[-1])
                if labels.numel() > 0:
                    lmin = int(labels.min().item())
                    lmax = int(labels.max().item())
                    if lmin < 0 or lmax >= num_classes:
                        raise RuntimeError(
                            f"Label out of range for dataset '{ds_name_cur}': min={lmin}, max={lmax}, num_classes={num_classes}"
                        )
                loss_ce = F.cross_entropy(logits, labels, reduction='mean')

            grads = torch.autograd.grad(loss_ce, param_list, retain_graph=True, allow_unused=True)
            for g, g_names in group_names.items():
                idxs = [name_to_idx[n] for n in g_names]
                g_grads = [grads[i] for i in idxs]
                sizes_g = [sizes_in_order[i] for i in idxs]
                v = flatten_from_grads(g_grads, sizes_g, device)
                v = v / (torch.norm(v) + 1e-12)
                if args.proj_dim > 0:
                    v = projector.project_and_norm(v, key=g)
                store.add(ds_name_cur, g, v.detach().cpu())

            loss_ce.backward()
            optim.step()

            if (step + 1) % max(1, int(args.log_interval)) == 0 or (step + 1) == steps:
                print(
                    f"[ds {ld_idx+1}/{len(loader_list)}:{ds_name_cur}] "
                    f"step {step+1}/{steps} CE={float(loss_ce.item()):.4f}"
                )

    assert store is not None

    fig_heatmap = str(out_dir / 'heatmap.pdf')
    fig_cloud = str(out_dir / 'cloud2d.pdf')
    fig_cloud_kde = str(out_dir / 'cloud2d_kde.pdf')
    fig_evo = str(out_dir / 'dataset_evolution.pdf')
    fig_r_sweep = str(out_dir / 'r_sweep_datasets.pdf')
    fig_shared_multi = str(out_dir / 'shared_bars_multi_rank_datasets.pdf')
    json_cfg = str(out_dir / 'run_config.json')

    ds_names_plot = store.get_axes()

    heatmap_mean = compute_axis_heatmap_pairwise_mean(store)
    heatmaps_payload = {g: {'mean': m} for g, m in heatmap_mean.items()}

    print('[plot] heatmap (per-seed mean)')
    plot_heatmaps(heatmaps_payload, ds_names_plot, fig_heatmap)
    try:
        export_group_matrix_csv(
            out_dir / 'heatmaps_mean.csv',
            heatmap_mean,
            ds_names_plot,
        )
    except Exception:
        pass

    subspace_figs: List[str] = []
    k_values = args.subspace_k or [3]
    multi_k = len(k_values) > 1
    print('[plot] subspace affinity')
    for k in k_values:
        subspace_final = compute_subspace_affinity(store, k=k)
        if not subspace_final:
            continue
        suffix = f'_topk_{k}' if multi_k else ''
        fig_subspace = str(out_dir / f'subspace_affinity{suffix}.pdf')
        plot_subspace_affinity(subspace_final, ds_names_plot, fig_subspace)
        subspace_figs.append(fig_subspace)
        try:
            export_group_matrix_csv(out_dir / f'subspace_affinity{suffix}.csv', subspace_final, ds_names_plot)
        except Exception:
            pass

    try:
        emb = compute_2d_embeddings(store, max_points=args.max_cloud_points)
        print('[plot] cloud2d')
        plot_cloud2d(emb, fig_cloud)
        print('[plot] cloud2d (kde)')
        plot_cloud2d_kde(emb, fig_cloud_kde)
    except Exception:
        pass

    try:
        shared_stats_ranks: Dict[int, Dict[str, Dict[str, Any]]] = {}
        ranks = [int(r) for r in (args.shared_ranks or list(args.subspace_k) or [3, 4, 5, 6])]
        ranks = [r for r in ranks if r >= 1]

        for r in ranks:
            stats_map, names_map = compute_axis_shared_specific(store, shared_rank=r)
            merged: Dict[str, Dict[str, Any]] = {}
            for g, st in stats_map.items():
                merged[g] = {**st, 'names': names_map.get(g)}
            shared_stats_ranks[r] = merged
        print('[plot] r_sweep (datasets as axes)')
        rs_ranks = [int(r) for r in (args.r_sweep_ranks or list(range(1, 11)))]
        rs_ranks = [r for r in rs_ranks if r >= 1]
        if not rs_ranks:
            rs_ranks = list(range(1, 11))
        r_sweep = r_sweep_shared_energy_axes(store, ranks=rs_ranks)
        plot_r_sweep_axes(r_sweep, fig_r_sweep, title='Gradient Shared Energy VS Rank')
        print('[plot] shared_bars_multi_rank (datasets as axes)')
        plot_shared_bars_multi_rank_axes(
            shared_stats_ranks,
            ds_names_plot,
            fig_shared_multi,
            title='Shared Energy Percentage by Dataset',
        )

        # Persist numeric artifacts for across-seed aggregation.
        try:
            with open(out_dir / 'r_sweep.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['rank', 'mean_shared_energy'])
                rs = r_sweep.get('r')
                ys = r_sweep.get('mean_shared_energy')
                if rs is not None and ys is not None:
                    rs_np = rs.detach().cpu().numpy().tolist() if hasattr(rs, 'detach') else list(rs)
                    ys_np = ys.detach().cpu().numpy().tolist() if hasattr(ys, 'detach') else list(ys)
                    for r, y in zip(rs_np, ys_np):
                        w.writerow([int(r), float(y)])
        except Exception:
            pass

        try:
            with open(out_dir / 'shared_energy.csv', 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['rank', 'group', 'axis', 'shared_energy_mean'])
                for r, per_g in sorted(shared_stats_ranks.items()):
                    for g, st in per_g.items():
                        names_local = st.get('names') or ds_names_plot
                        se_mu = st.get('shared_energy_mean')
                        if se_mu is None:
                            continue
                        if hasattr(se_mu, 'detach'):
                            se_mu = se_mu.detach().cpu().numpy()
                        se_arr = np.asarray(se_mu, dtype=np.float32)
                        for i, name in enumerate(list(names_local)):
                            if i >= se_arr.shape[0]:
                                continue
                            w.writerow([int(r), str(g), str(name), float(se_arr[i])])
        except Exception:
            pass
    except Exception as e:
        print(f"[plot shared-specific datasets] warn: {e}")

    try:
        ds_names_sorted = store.get_axes()
        groups = store.get_groups()
        curves: Dict[str, List[float]] = {d: [] for d in ds_names_sorted}

        for d in ds_names_sorted:
            per_g = {g: store.data[g][d] for g in groups}
            length = max((len(vs) for vs in per_g.values()), default=0)
            for t in range(length):
                vals = []
                for g in groups:
                    xs = per_g[g]
                    if t == 0 or t >= len(xs):
                        continue
                    v_t = xs[t]
                    m_prev = torch.stack(xs[:t], dim=0).mean(dim=0)
                    m_prev = m_prev / (torch.norm(m_prev) + 1e-12)
                    vtn = v_t / (torch.norm(v_t) + 1e-12)
                    c = float(torch.dot(m_prev.flatten(), vtn.flatten()).item())
                    vals.append(max(-1.0, min(1.0, c)))
                curves[d].append(float(np.mean(vals))) if vals else curves[d].append(float('nan'))

        max_len = max((len(v) for v in curves.values()), default=0)
        steps_axis = list(range(1, max_len + 1))
        stride = max(1, max_len // 400)
        steps_ds = steps_axis[::stride] if stride > 1 else steps_axis
        series_ds = [curves[d][::stride] if stride > 1 else curves[d] for d in ds_names_sorted]
        plot_series_with_ema(
            steps_ds,
            series_ds,
            [d.upper() for d in ds_names_sorted],
            fig_evo,
            y_label='Mean Cosine Similarity',
            ema_beta=float(args.ema_beta),
            alpha_raw=0.2,
        )

        with open(out_dir / 'dataset_evolution.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step'] + ds_names_sorted)
            for i in range(max_len):
                row = [str(i + 1)]
                for d in ds_names_sorted:
                    v = curves[d][i] if i < len(curves[d]) else None
                    row.append(f"{v:.6f}" if (v is not None and np.isfinite(v)) else '')
                writer.writerow(row)

    except Exception as e:
        print(f"[plot evolution] warn: {e}")

    payload = {
        'conf': args.conf,
        'ckpt': ckpt_path,
        'checkpoint_mode': checkpoint_mode,
        'seed': int(seed),
        'steps': int(args.steps),
        'batch_size': int(args.batch_size),
        'split': args.split,
        'subspace_k': args.subspace_k,
        'proj_dim': int(args.proj_dim),
        'lr': float(args.lr),
        'datasets': ds_names_plot,
        'group_mode': str(args.group_mode),
        'figures': {
            'heatmap': fig_heatmap,
            'subspace_affinity': subspace_figs if len(subspace_figs) > 1 else (subspace_figs[0] if subspace_figs else None),
            'cloud2d': fig_cloud,
            'cloud2d_kde': fig_cloud_kde,
            'r_sweep': fig_r_sweep,
            'shared_bars_multi_rank': fig_shared_multi,
            'dataset_evolution': fig_evo,
        },
    }
    with open(json_cfg, 'w') as f:
        json.dump(payload, f, indent=2)

    print(json.dumps({'saved_dir': str(out_dir), 'figs': payload['figures']}, indent=2))


# -----------------------------
# Entrypoint
# -----------------------------


def main() -> None:
    args = parse_args()
    if args.run_dir is None:
        args.run_dir = "plot/grad/results"

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir + f"_{ts}").expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = load_config(args)
    ds_dict = build_ds_dict(cfg)

    ds_list = list(cfg.ft.datasets.keys())

    def _ckpt_id(p: str) -> str:
        pth = Path(p)
        stem = strip_all_suffixes(pth)
        h = hashlib.md5(str(pth.resolve()).encode('utf-8')).hexdigest()[:8]
        return f"{stem}__{h}"

    ckpt_ids = {ck: _ckpt_id(ck) for ck in args.ckpts}

    # Persist run manifest for traceability.
    try:
        with open(run_dir / 'run_manifest.json', 'w') as f:
            json.dump(
                {
                    'conf': args.conf,
                    'ckpts': [{'path': ck, 'id': ckpt_ids[ck]} for ck in args.ckpts],
                    'checkpoint_mode': args.checkpoint_mode,
                    'seeds': [int(s) for s in args.seeds],
                    'steps': int(args.steps),
                    'batch_size': int(args.batch_size),
                    'split': str(args.split),
                    'subspace_k': list(args.subspace_k),
                    'proj_dim': int(args.proj_dim),
                    'lr': float(args.lr),
                    'group_mode': str(args.group_mode),
                },
                f,
                indent=2,
            )
    except Exception:
        pass

    split_enum = datasets.Split.TRAIN if args.split.lower().startswith('train') else datasets.Split.VALIDATION

    for seed in args.seeds:
        seed_dir = run_dir / f"seed_{int(seed)}"
        seed_dir.mkdir(parents=True, exist_ok=False)
        set_seeds(int(seed), deterministic=True)

        _dataset_list, _sampler_list, loader_list, _weight_list = create_finetune_loader_list(
            cfg,
            world_size=1,
            rank=0,
            split=split_enum,
        )

        for ck in args.ckpts:
            ckpt_id = ckpt_ids[ck]
            out_dir = seed_dir / f"ckpt_{ckpt_id}"
            run_one_ckpt(
                args,
                cfg,
                device,
                ds_list,
                loader_list,
                ds_dict,
                out_dir,
                ck,
                args.checkpoint_mode,
                seed=int(seed),
            )

    # Summary (across-seed) aggregation.
    summary_root = run_dir / 'summary'
    summary_root.mkdir(parents=True, exist_ok=False)
    for ck in args.ckpts:
        ckpt_id = ckpt_ids[ck]
        ckpt_summary = summary_root / f"ckpt_{ckpt_id}"
        ckpt_summary.mkdir(parents=True, exist_ok=False)

        # Heatmap aggregation: collect per-seed exported mean matrices.
        per_seed_dirs = [run_dir / f"seed_{int(s)}" / f"ckpt_{ckpt_id}" for s in args.seeds]
        per_seed_dirs = [d for d in per_seed_dirs if d.is_dir()]
        if not per_seed_dirs:
            continue

        # Determine groups from any seed's heatmap exports.
        any_dir = per_seed_dirs[0]
        heatmap_exports = sorted(any_dir.glob('heatmap__*__mean.csv'))
        group_tokens = []
        for p in heatmap_exports:
            # heatmap__{group}__mean.csv
            tok = p.stem
            if tok.startswith('heatmap__') and tok.endswith('__mean'):
                group_tokens.append(tok[len('heatmap__') : -len('__mean')])

        heatmaps_stats: Dict[str, Dict[str, np.ndarray]] = {}
        axis_names_summary: Optional[List[str]] = None
        for gtok in group_tokens:
            mats: List[Tuple[Sequence[str], np.ndarray]] = []
            for d in per_seed_dirs:
                p = d / f"heatmap__{gtok}__mean.csv"
                if not p.exists():
                    continue
                names, m = read_square_csv(p)
                if names and axis_names_summary is None:
                    axis_names_summary = names
                mats.append((names, m))
            if not mats:
                continue
            axes, mean_m, std_m = aggregate_square_matrices(mats, axis_order=axis_names_summary)
            axis_names_summary = axes
            heatmaps_stats[gtok] = {'mean': mean_m, 'std': std_m}

        if axis_names_summary and heatmaps_stats:
            plot_heatmaps(heatmaps_stats, list(axis_names_summary), str(ckpt_summary / 'heatmap.pdf'))

        # Subspace affinity aggregation (per k): collect per-seed exported matrices.
        k_values = args.subspace_k or [3]
        for k in k_values:
            # subspace_affinity_topk_{k}__{group}.csv
            aff_stats: Dict[str, Dict[str, np.ndarray]] = {}
            axis_names_aff: Optional[List[str]] = axis_names_summary
            # infer group tokens from any seed
            any_aff = sorted(any_dir.glob(f"subspace_affinity_topk_{int(k)}__*.csv"))
            aff_groups = [p.stem.split(f"subspace_affinity_topk_{int(k)}__", 1)[-1] for p in any_aff]
            for gtok in aff_groups:
                mats: List[Tuple[Sequence[str], np.ndarray]] = []
                for d in per_seed_dirs:
                    p = d / f"subspace_affinity_topk_{int(k)}__{gtok}.csv"
                    if not p.exists():
                        continue
                    names, m = read_square_csv(p)
                    if names and axis_names_aff is None:
                        axis_names_aff = names
                    mats.append((names, m))
                if not mats:
                    continue
                axes, mean_m, std_m = aggregate_square_matrices(mats, axis_order=axis_names_aff)
                axis_names_aff = axes
                aff_stats[gtok] = {'mean': mean_m, 'std': std_m}
            if axis_names_aff and aff_stats:
                plot_heatmaps(
                    aff_stats,
                    list(axis_names_aff),
                    str(ckpt_summary / f"subspace_affinity_topk_{int(k)}.pdf"),
                    vmin=0.0,
                    vmax=1.0,
                    diag_value='min',
                )

        # R-sweep aggregation (mean±std across seeds).
        try:
            per_seed_rs: Dict[int, List[float]] = {}
            for d in per_seed_dirs:
                p = d / 'r_sweep.csv'
                if not p.exists():
                    continue
                with open(p, 'r', newline='') as f:
                    r = csv.DictReader(f)
                    for row in r:
                        try:
                            rr = int(float(row['rank']))
                            yy = float(row['mean_shared_energy'])
                        except Exception:
                            continue
                        per_seed_rs.setdefault(rr, []).append(yy)

            if per_seed_rs:
                ranks_sorted = sorted(per_seed_rs.keys())
                mu = np.asarray([float(np.nanmean(per_seed_rs[r])) for r in ranks_sorted], dtype=np.float32)
                sd = np.asarray([float(np.nanstd(per_seed_rs[r])) for r in ranks_sorted], dtype=np.float32)
                r_sweep = {
                    'r': torch.tensor(ranks_sorted, dtype=torch.int32),
                    'mean_shared_energy': torch.tensor(mu, dtype=torch.float32),
                    'std_shared_energy': torch.tensor(sd, dtype=torch.float32),
                }
                plot_r_sweep_axes(r_sweep, str(ckpt_summary / 'r_sweep_datasets.pdf'), title='Gradient Shared Energy VS Rank')
                with open(ckpt_summary / 'r_sweep_mean_std.csv', 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['rank', 'mean', 'std'])
                    for rnk, m, s in zip(ranks_sorted, mu.tolist(), sd.tolist()):
                        w.writerow([int(rnk), float(m), float(s)])
        except Exception:
            pass

        # Shared energy bars aggregation: mean±std across seeds.
        try:
            # Load per-seed long table.
            # shared_energy.csv: rank,group,axis,shared_energy_mean
            by_key: Dict[Tuple[int, str, str], List[float]] = {}
            ranks_seen = set()
            groups_seen = set()
            axes_seen: List[str] = []
            axes_seen_set = set()
            for d in per_seed_dirs:
                p = d / 'shared_energy.csv'
                if not p.exists():
                    continue
                with open(p, 'r', newline='') as f:
                    r = csv.DictReader(f)
                    for row in r:
                        try:
                            rr = int(float(row['rank']))
                            gg = str(row['group'])
                            aa = str(row['axis']).strip().upper()
                            vv = float(row['shared_energy_mean'])
                        except Exception:
                            continue
                        ranks_seen.add(rr)
                        groups_seen.add(gg)
                        if aa not in axes_seen_set:
                            axes_seen_set.add(aa)
                            axes_seen.append(aa)
                        by_key.setdefault((rr, gg, aa), []).append(vv)

            if ranks_seen and groups_seen and axes_seen:
                if axis_names_summary:
                    axis_names_bars = [str(a).strip().upper() for a in axis_names_summary]
                else:
                    axis_names_bars = axes_seen
                ranks_sorted = sorted([r for r in ranks_seen if int(r) > 1])
                shared_stats_ranks: Dict[int, Dict[str, Dict[str, Any]]] = {}
                for rr in ranks_sorted:
                    per_g: Dict[str, Dict[str, Any]] = {}
                    for gg in sorted(groups_seen):
                        mu_list: List[float] = []
                        lo_list: List[float] = []
                        hi_list: List[float] = []
                        for aa in axis_names_bars:
                            vals = by_key.get((rr, gg, aa), [])
                            if not vals:
                                mu_list.append(float('nan'))
                                lo_list.append(float('nan'))
                                hi_list.append(float('nan'))
                                continue
                            m = float(np.nanmean(np.asarray(vals, dtype=np.float32)))
                            s = float(np.nanstd(np.asarray(vals, dtype=np.float32)))
                            mu_list.append(m)
                            lo_list.append(max(0.0, m - s))
                            hi_list.append(min(1.0, m + s))
                        per_g[gg] = {
                            'shared_energy_mean': torch.tensor(mu_list, dtype=torch.float32),
                            'shared_energy_lo': torch.tensor(lo_list, dtype=torch.float32),
                            'shared_energy_hi': torch.tensor(hi_list, dtype=torch.float32),
                            'names': list(axis_names_bars),
                        }
                    shared_stats_ranks[rr] = per_g

                plot_shared_bars_multi_rank_axes(
                    shared_stats_ranks,
                    list(axis_names_bars),
                    str(ckpt_summary / 'shared_bars_multi_rank_datasets.pdf'),
                    title='Shared Energy Percentage by Dataset',
                    inflate_ci=False,
                )

                with open(ckpt_summary / 'shared_energy_mean_std.csv', 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['rank', 'group', 'axis', 'mean', 'std'])
                    for rr in ranks_sorted:
                        for gg in sorted(groups_seen):
                            for aa in axis_names_bars:
                                vals = by_key.get((rr, gg, aa), [])
                                if not vals:
                                    continue
                                m = float(np.nanmean(np.asarray(vals, dtype=np.float32)))
                                s = float(np.nanstd(np.asarray(vals, dtype=np.float32)))
                                w.writerow([int(rr), str(gg), str(aa), m, s])
        except Exception:
            pass

        # Dataset evolution aggregation: mean±std across seeds.
        try:
            tables: List[SeriesTable] = []
            for d in per_seed_dirs:
                p = d / 'dataset_evolution.csv'
                if not p.exists():
                    continue
                tables.append(read_wide_series_csv(p))
            if tables:
                steps, names, mean_arr, std_arr = aggregate_wide_series(tables)
                if steps and names and mean_arr.size > 0:
                    # One subplot per dataset name (same behavior as per-seed).
                    series_mean = [mean_arr[:, j].tolist() for j in range(len(names))]
                    series_std = [std_arr[:, j].tolist() for j in range(len(names))]
                    plot_series_with_ema(
                        steps,
                        series_mean,
                        [str(n).upper() for n in names],
                        str(ckpt_summary / 'dataset_evolution.pdf'),
                        y_label='Mean Cosine Similarity',
                        ema_beta=float(args.ema_beta),
                        alpha_raw=0.12,
                        std_list=series_std,
                    )
                    # Persist mean/std as wide CSV.
                    with open(ckpt_summary / 'dataset_evolution_mean.csv', 'w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(['step'] + [str(n) for n in names])
                        for i, st in enumerate(steps):
                            w.writerow([int(st)] + [f"{float(mean_arr[i, j]):.6f}" if np.isfinite(mean_arr[i, j]) else '' for j in range(len(names))])
                    with open(ckpt_summary / 'dataset_evolution_std.csv', 'w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(['step'] + [str(n) for n in names])
                        for i, st in enumerate(steps):
                            w.writerow([int(st)] + [f"{float(std_arr[i, j]):.6f}" if np.isfinite(std_arr[i, j]) else '' for j in range(len(names))])
        except Exception:
            pass


def parse_args() -> RunArgs:
    ap = argparse.ArgumentParser(description='Former dataset-wise encoder gradient similarity under finetune classification')
    ap.add_argument('--conf', type=str, required=True, help='Former YAML config file (abs path or relative to assets/conf)')
    ap.add_argument('--ckpts', type=str, nargs='+', required=True, help='One or more checkpoint paths (.pt/.pth)')
    ap.add_argument('--checkpoint-mode', type=str, default='finetune', choices=['pretrained', 'finetune'])
    ap.add_argument('--run-dir', type=str, help='Root run directory (must not exist; will create)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[102, 103, 104], help='One or more seeds to run; results saved under seed_{seed}/')
    ap.add_argument('--steps', type=int, default=128, help='Consecutive optimization steps per dataset')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--proj-dim', type=int, default=512, help='Dim of hashing projection before storing gradients; set >0 to enable')
    ap.add_argument('--subspace-k', type=int, nargs='+', default=[3, 4, 5, 6], help='One or more top-k values for subspace affinity plots')
    ap.add_argument('--shared-ranks', type=int, nargs='+', default=None, help='Ranks to show in shared-bars multi-rank plot (defaults to --subspace-k)')
    ap.add_argument('--r-sweep-ranks', type=int, nargs='+', default=None, help='Ranks to evaluate in r-sweep curve (defaults to 1..10)')
    ap.add_argument('--max-cloud-points', type=int, default=2000)
    ap.add_argument('--split', type=str, default='train', choices=['train', 'validation'])
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--log-interval', type=int, default=16)
    ap.add_argument('--ema-beta', type=float, default=0.9, help='EMA beta for smoothing evolution curves')
    ap.add_argument('--group-mode', type=str, default='patch+backbone', choices=['patch+backbone', 'backbone', 'encoder'])

    ns = ap.parse_args()

    seen = set()
    ckpts = [c for c in ns.ckpts if not (c in seen or seen.add(c))]
    subspace_k = sorted({int(max(1, k)) for k in ns.subspace_k}) or [3]
    shared_ranks = sorted({int(max(1, r)) for r in ns.shared_ranks}) if ns.shared_ranks else list(subspace_k)
    r_sweep_ranks = sorted({int(max(1, r)) for r in ns.r_sweep_ranks}) if ns.r_sweep_ranks else list(range(1, 11))
    seeds = [int(s) for s in ns.seeds]
    if not seeds:
        raise ValueError('Must provide at least one seed via --seeds')
    # de-dup while preserving order
    seen_s = set()
    seeds = [s for s in seeds if not (s in seen_s or seen_s.add(s))]

    return RunArgs(
        conf=ns.conf,
        ckpts=ckpts,
        seeds=seeds,
        run_dir=ns.run_dir,
        checkpoint_mode=str(ns.checkpoint_mode),
        steps=int(ns.steps),
        batch_size=int(ns.batch_size),
        proj_dim=int(ns.proj_dim),
        subspace_k=subspace_k,
        shared_ranks=shared_ranks,
        r_sweep_ranks=r_sweep_ranks,
        max_cloud_points=int(ns.max_cloud_points),
        split=str(ns.split),
        lr=float(ns.lr),
        log_interval=int(ns.log_interval),
        ema_beta=float(ns.ema_beta),
        group_mode=str(ns.group_mode),
    )


if __name__ == '__main__':
    main()
