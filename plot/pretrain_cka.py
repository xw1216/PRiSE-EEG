#!/usr/bin/env python3

from __future__ import annotations

import argparse
import fnmatch
import json
import logging
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import datasets
import numpy as np
import torch
from omegaconf import OmegaConf

from analysis.compute import compute_all_feature_metrics
from analysis.utils import HashingProjector
from analysis.plot import (
    plot_feature_heatmaps,
    plot_feature_heatmaps_by_step,
    plot_layer_step_alignment,
)
from common.path import get_conf_file_path
from common.type import EncoderTaskType, PretrainTaskListType, TrainStage
from common.utils import setup_yaml
from model.conf import FormerSetupArgs
from model.model import Former
from training.distributed.loader import create_pretrain_concat_loader
from training.utils.loss import RMSELoss

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DEFAULT_LAYER_PATTERNS = [
    r"r:^channel_qformer\.\d+$",
    r"r:^channel_transformer\.\d+$",
    r"r:^temporal_transformer\.\d+$",
    r"r:^anti_qformer\.\d+$",
]


class InMemoryFeatureReader:
    def __init__(
        self,
        layers: list[str],
        conditions: list[str],
        projection_dim: int,
        projection_seed: int,
    ):
        self.layers = list(layers)
        self.conditions = list(conditions)
        self.feature_projection_dim = int(projection_dim)
        self._vectors: dict[str, dict[str, list[torch.Tensor]]] = {
            layer: {condition: [] for condition in self.conditions}
            for layer in self.layers
        }
        self._steps: dict[str, dict[str, list[int]]] = {
            layer: {condition: [] for condition in self.conditions}
            for layer in self.layers
        }
        self._projector = HashingProjector(projection_dim, projection_seed)

    def collect_features(
        self,
        features: dict[str, torch.Tensor],
        condition: str,
        step: int,
    ) -> None:
        for layer_name, feat in features.items():
            if layer_name not in self._vectors:
                continue

            feat = feat.detach().cpu()
            if feat.dim() == 1:
                feat = feat.unsqueeze(0)

            for idx in range(feat.shape[0]):
                flat = feat[idx].flatten().to(torch.float32)
                if self.feature_projection_dim > 0:
                    projected = self._projector.project_and_norm(flat, key=layer_name)
                else:
                    norm = torch.norm(flat)
                    projected = flat / (norm + 1e-12) if norm > 1e-8 else torch.zeros_like(flat)
                self._vectors[layer_name][condition].append(projected.cpu())
                self._steps[layer_name][condition].append(int(step))

    def load_features(self, layer: str, condition: str) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        vectors = self._vectors[layer][condition]
        if len(vectors) == 0:
            return None, None
        stacked = torch.stack(vectors, dim=0).numpy()
        steps = np.asarray(self._steps[layer][condition], dtype=np.int32)
        return stacked, steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Former pretrain CKA layer-step analysis")
    parser.add_argument("--conf-file", required=True, help="Former YAML config path")
    parser.add_argument("--run-dir", default=None, help="Output directory; default adds a timestamp under plot/former/feature")
    parser.add_argument("--steps", type=int, default=128, help="Number of pretrain optimization steps to run")
    parser.add_argument("--collect-every", type=int, default=16, help="Collect probe features every N train steps")
    parser.add_argument("--probe-batches", type=int, default=32, help="Number of fixed probe batches per task")
    parser.add_argument("--probe-split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size for train/probe loaders")
    parser.add_argument("--num-workers", type=int, default=0, help="Override dataloader workers")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--tasks", type=str, default=None, help="Optional comma-separated pretrain tasks, e.g. GPT,MAE_TP,MAE_CH")
    parser.add_argument("--layers", nargs="*", default=None, help="Layer names or wildcard patterns to hook")
    parser.add_argument("--feature-proj-dim", type=int, default=1024, help="Feature projection dim before CKA")
    parser.add_argument("--feature-proj-seed", type=int, default=42)
    parser.add_argument("--collect-step0", action="store_true", help="Also collect probe features before training starts")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate for the short pretrain run")
    parser.add_argument("--figure-format", choices=["pdf", "png"], default="pdf")
    return parser.parse_args()


def _infer_autocast_dtype(dtype_arg: str) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype_arg]


def load_setup_args(conf_file: str, batch_size: Optional[int], num_workers: int) -> FormerSetupArgs:
    setup_yaml()
    base_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    file_cfg = OmegaConf.load(get_conf_file_path(conf_file))
    merged = OmegaConf.merge(base_cfg, file_cfg)
    merged = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    args = FormerSetupArgs.model_validate(merged)
    args.stage = TrainStage.PRETRAIN
    args.model.is_finetune = False
    if batch_size is not None:
        args.data.batch_size = int(batch_size)
    args.data.num_workers = int(num_workers)
    return args


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path_str).resolve()


def resolve_pretrain_tasks(args: FormerSetupArgs, tasks_arg: Optional[str]) -> tuple[list[EncoderTaskType], dict[EncoderTaskType, float]]:
    weight_map = {
        EncoderTaskType.GPT: float(args.optim.loss_scale_gpt),
        EncoderTaskType.MAE_TP: float(args.optim.loss_scale_mae_tp),
        EncoderTaskType.MAE_CH: float(args.optim.loss_scale_mae_ch),
    }

    if tasks_arg:
        tasks = [EncoderTaskType[name.strip()] for name in tasks_arg.split(",") if name.strip()]
    elif args.optim.pretrain_task_list_type == PretrainTaskListType.ALL:
        tasks = [EncoderTaskType.GPT, EncoderTaskType.MAE_TP, EncoderTaskType.MAE_CH]
    elif args.optim.pretrain_task_list_type == PretrainTaskListType.GPT:
        tasks = [EncoderTaskType.GPT]
    elif args.optim.pretrain_task_list_type == PretrainTaskListType.MAE:
        tasks = [EncoderTaskType.MAE_TP, EncoderTaskType.MAE_CH]
    else:
        raise ValueError(f"Unsupported pretrain_task_list_type: {args.optim.pretrain_task_list_type}")

    if len(tasks) < 2:
        raise ValueError("CKA layer-step analysis requires at least two pretrain tasks")

    raw_weights = torch.tensor([weight_map[task] for task in tasks], dtype=torch.float32)
    raw_weights = raw_weights / raw_weights.sum().clamp_min(1e-12)
    return tasks, {task: float(weight) for task, weight in zip(tasks, raw_weights.tolist())}


def build_model(args: FormerSetupArgs, device: torch.device) -> Former:
    model = Former(args.model)
    model.reset_parameters()

    pos_bank_path = resolve_path(args.pos_bank_ckpt_path)
    if pos_bank_path.exists():
        pos_bank = torch.load(pos_bank_path, weights_only=True, map_location="cpu")
        model.ch_pos_enc.pos_bank[:] = pos_bank.to(dtype=model.ch_pos_enc.pos_bank.dtype)
    else:
        logger.warning("pos_bank checkpoint not found: %s", pos_bank_path)

    return model.to(device).train()


def build_optimizer(model: Former, args: FormerSetupArgs, lr_override: Optional[float]) -> torch.optim.Optimizer:
    router_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "router.weight" in name:
            router_params.append(param)
        else:
            other_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": other_params, "weight_decay": float(args.optim.weight_decay)},
            {"params": router_params, "weight_decay": 0.0},
        ],
        lr=float(lr_override if lr_override is not None else args.optim.lr),
    )


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def cycle_loader(loader: torch.utils.data.DataLoader):
    while True:
        for batch in loader:
            yield batch


def sample_probe_batches(loader: torch.utils.data.DataLoader, max_batches: int) -> list[dict]:
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= max_batches:
            break
    return batches


def resolve_split(split_name: str) -> datasets.NamedSplit:
    mapping = {
        "train": datasets.Split.TRAIN,
        "validation": datasets.Split.VALIDATION,
        "test": datasets.Split.TEST,
    }
    return mapping[split_name]


def extract_tensor(obj) -> Optional[torch.Tensor]:
    if torch.is_tensor(obj):
        return obj
    if isinstance(obj, (list, tuple)):
        for item in obj:
            tensor = extract_tensor(item)
            if tensor is not None:
                return tensor
        return None
    for attr in ("last_hidden_state", "hidden_states", "embeddings", "features", "x", "logits"):
        if hasattr(obj, attr):
            tensor = extract_tensor(getattr(obj, attr))
            if tensor is not None:
                return tensor
    return None


def resolve_hook_modules(model: Former, patterns: list[str]) -> list[tuple[str, torch.nn.Module]]:
    named_modules = list(model.named_modules())
    resolved: list[tuple[str, torch.nn.Module]] = []
    seen = set()

    for pattern in patterns:
        matches = []
        if pattern.startswith("r:"):
            regex = re.compile(pattern[2:])
            matches = [(name, module) for name, module in named_modules if name and regex.search(name)]
        elif any(token in pattern for token in "*?[]"):
            matches = [(name, module) for name, module in named_modules if name and fnmatch.fnmatch(name, pattern)]
        else:
            matches = [(name, module) for name, module in named_modules if name == pattern]

        if not matches:
            logger.warning("Layer pattern matched nothing: %s", pattern)
            continue

        for name, module in matches:
            if name in seen:
                continue
            resolved.append((name, module))
            seen.add(name)

    if not resolved:
        raise ValueError("No feature hook modules were resolved")
    return resolved


def register_feature_hooks(model: Former, patterns: list[str]) -> tuple[dict[str, torch.Tensor], list, list[str]]:
    current_features: dict[str, torch.Tensor] = {}
    handles = []
    resolved = resolve_hook_modules(model, patterns)

    def make_hook(name: str):
        def _hook(_module, _inputs, output):
            tensor = extract_tensor(output)
            if tensor is not None:
                current_features[name] = tensor.detach()
        return _hook

    for name, module in resolved:
        handles.append(module.register_forward_hook(make_hook(name)))

    return current_features, handles, [name for name, _ in resolved]


@torch.no_grad()
def collect_probe_features(
    model: Former,
    probe_batches: list[dict],
    tasks: list[EncoderTaskType],
    reader: InMemoryFeatureReader,
    current_features: dict[str, torch.Tensor],
    step: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> None:
    was_training = model.training
    model.eval()
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    for task in tasks:
        for batch in probe_batches:
            current_features.clear()
            batch_gpu = move_batch_to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                _ = model(
                    x=batch_gpu["data"].to(device, dtype=torch.float32),
                    chs=batch_gpu["chs"].to(device),
                    task_type=task,
                    montage=batch_gpu["montage"][0],
                )
            if current_features:
                reader.collect_features(current_features, task.name, step)

    current_features.clear()
    if was_training:
        model.train()


def run_train_step(
    model: Former,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    tasks: list[EncoderTaskType],
    task_weights: dict[EncoderTaskType, float],
    moe_aux_coef: float,
    rmse_loss_fn: RMSELoss,
    device: torch.device,
    amp_dtype: torch.dtype,
    grad_clip: float,
) -> dict[str, float]:
    batch_gpu = move_batch_to_device(batch, device)
    x = batch_gpu["data"].to(device, dtype=torch.float32)
    chs = batch_gpu["chs"].to(device)
    montage = batch_gpu["montage"][0]

    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    losses = {}

    optimizer.zero_grad(set_to_none=True)
    for task in tasks:
        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            y_hat, y, moe_aux = model(x=x, chs=chs, task_type=task, montage=montage)
            rmse = rmse_loss_fn(y_hat, y)
            loss = rmse * float(task_weights[task])
            if moe_aux is not None:
                loss = loss + moe_aux.to(dtype=torch.float32) * moe_aux_coef * float(task_weights[task])

        loss.backward()
        losses[task.name] = float(rmse.detach().cpu())

    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    return losses


def main() -> None:
    cli = parse_args()
    device = torch.device(cli.device if cli.device == "cpu" or torch.cuda.is_available() else "cpu")
    amp_dtype = _infer_autocast_dtype(cli.dtype)
    args = load_setup_args(cli.conf_file, batch_size=cli.batch_size, num_workers=cli.num_workers)
    tasks, task_weights = resolve_pretrain_tasks(args, cli.tasks)

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cli.run_dir or (REPO_ROOT / "plot" / "former" / "feature" / f"former_pretrain_cka_{ts}"))
    run_dir.mkdir(parents=True, exist_ok=False)

    logger.info("Building Former pretrain model")
    model = build_model(args, device=device)
    optimizer = build_optimizer(model, args, cli.lr)
    rmse_loss_fn = RMSELoss(reduction="mean")

    _, _, train_loader = create_pretrain_concat_loader(args, world_size=1, rank=0, split=datasets.Split.TRAIN)
    probe_split = resolve_split(cli.probe_split)
    try:
        _, _, probe_loader = create_pretrain_concat_loader(args, world_size=1, rank=0, split=probe_split)
    except Exception as exc:
        logger.warning("Probe split %s unavailable (%s); falling back to train", cli.probe_split, exc)
        probe_loader = train_loader

    probe_batches = sample_probe_batches(probe_loader, cli.probe_batches)
    if len(probe_batches) == 0:
        raise ValueError("No probe batches were collected")

    layer_patterns = list(cli.layers) if cli.layers else list(DEFAULT_LAYER_PATTERNS)
    current_features, handles, registered_layers = register_feature_hooks(model, layer_patterns)
    reader = InMemoryFeatureReader(
        layers=registered_layers,
        conditions=[task.name for task in tasks],
        projection_dim=int(cli.feature_proj_dim),
        projection_seed=int(cli.feature_proj_seed),
    )

    if cli.collect_step0:
        logger.info("Collecting probe features at step 0")
        collect_probe_features(model, probe_batches, tasks, reader, current_features, 0, device, amp_dtype)

    train_iter = cycle_loader(train_loader)
    for step in range(1, int(cli.steps) + 1):
        losses = run_train_step(
            model=model,
            optimizer=optimizer,
            batch=next(train_iter),
            tasks=tasks,
            task_weights=task_weights,
            moe_aux_coef=float(args.optim.moe_seq_aux_global_coef),
            rmse_loss_fn=rmse_loss_fn,
            device=device,
            amp_dtype=amp_dtype,
            grad_clip=float(args.optim.clip),
        )

        if step % max(1, int(cli.collect_every)) == 0 or step == int(cli.steps):
            logger.info("Collecting probe features at train step %d", step)
            collect_probe_features(model, probe_batches, tasks, reader, current_features, step, device, amp_dtype)

        if step % max(1, int(cli.collect_every)) == 0 or step == int(cli.steps):
            logger.info("Train step %d/%d losses=%s", step, int(cli.steps), losses)

    for handle in handles:
        handle.remove()

    metrics = compute_all_feature_metrics(reader=reader, cka_kernel="linear", device="cpu")
    feature_dir = run_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    plot_feature_heatmaps(
        metrics.cka,
        reader.conditions,
        str(feature_dir),
        "cka",
        figure_format=cli.figure_format,
    )
    plot_feature_heatmaps_by_step(
        metrics.cka,
        reader.conditions,
        str(feature_dir),
        "cka",
        figure_format=cli.figure_format,
    )
    plot_layer_step_alignment(
        metrics.cka,
        reader.conditions,
        output_path=str(feature_dir / f"cka_layer_step.{cli.figure_format}"),
        metric_name="cka",
    )

    step_counts = defaultdict(dict)
    for layer in registered_layers:
        for condition in reader.conditions:
            step_counts[layer][condition] = len(reader._steps[layer][condition])

    summary = {
        "conf_file": cli.conf_file,
        "run_dir": str(run_dir),
        "device": str(device),
        "dtype": cli.dtype,
        "steps": int(cli.steps),
        "collect_every": int(cli.collect_every),
        "probe_batches": int(cli.probe_batches),
        "probe_split": cli.probe_split,
        "tasks": reader.conditions,
        "task_weights": {task.name: task_weights[task] for task in tasks},
        "registered_layers": registered_layers,
        "layer_patterns": layer_patterns,
        "feature_projection_dim": int(cli.feature_proj_dim),
        "step_counts": step_counts,
        "figures": {
            "cka_layer_step": str(feature_dir / f"cka_layer_step.{cli.figure_format}"),
            "cka_by_step_dir": str(feature_dir / "cka_by_step"),
        },
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Former pretrain CKA analysis saved to %s", run_dir)


if __name__ == "__main__":
    main()