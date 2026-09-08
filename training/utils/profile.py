import argparse
import logging
import math
import os
import sys
import time
from contextlib import AbstractContextManager
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch import autocast
from torch.profiler import ProfilerActivity, profile, schedule

from common.path import get_conf_file_path
from common.type import EncoderTaskType
from common.utils import setup_yaml
from model.conf import FormerSetupArgs
from model.model import Former
from model.attention import MixtureOfExperts


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Profile Former model size and throughput")
    parser.add_argument("--conf-file", type=str, default=None,
                        help="YAML config file (abs path or relative to assets/conf)")
    parser.add_argument("--task", type=str, default="MAE_CH", choices=[t.name for t in EncoderTaskType],
                        help="Task type for forward pass (used when --tasks not set)")
    parser.add_argument("--tasks", type=str, default='GPT,MAE_TP,MAE_CH',
                        help="Comma-separated task list to compare, e.g. GPT,MAE_TP,MAE_CH")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for profiling")
    parser.add_argument("--channels", type=int, default=20, help="Number of EEG channels")
    parser.add_argument("--duration-sec", type=float, default=10.0, help="Signal duration in seconds")
    parser.add_argument("--fs", type=int, default=256, help="Sampling rate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp32", "fp16", "bf16"],
                        help="Autocast dtype for forward benchmark")
    parser.add_argument("--flops", action="store_true", help="Estimate FLOPs with torch.profiler")
    parser.add_argument("--benchmark", action="store_true", help="Run forward throughput benchmark")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations for benchmark")
    parser.add_argument("--iters", type=int, default=30, help="Benchmark iterations")

    parser.add_argument("--profile", action="store_true", help="Run torch.profiler timing for a few forward steps")
    parser.add_argument("--profile-wait", type=int, default=2, help="Profiler wait steps")
    parser.add_argument("--profile-warmup", type=int, default=2, help="Profiler warmup steps")
    parser.add_argument("--profile-active", type=int, default=6, help="Profiler active steps")
    parser.add_argument("--profile-repeat", type=int, default=1, help="Profiler schedule repeats")
    parser.add_argument("--profile-sort", type=str, default="cuda", choices=["cuda", "cpu"],
                        help="Sort key for profiler table")
    parser.add_argument("--profile-export", type=str, default='trace.json',
                        help="Export Chrome trace to this path (e.g., trace.json)")
    parser.add_argument("--profile-module-level", type=str, default="top", choices=["none", "top", "all"],
                        help="Add module-level record_function ranges (none/top/all)")
    return parser.parse_args()


def load_model_cfg(conf_file: Optional[str]) -> FormerSetupArgs:
    """Load FormerModelArgs the same way main.py composes config."""
    setup_yaml()

    base_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    file_cfg = OmegaConf.load(get_conf_file_path(conf_file)) if conf_file else OmegaConf.create({})
    merged = OmegaConf.merge(base_cfg, file_cfg)
    merged = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)

    setup_args = FormerSetupArgs.model_validate(merged)
    return setup_args


def count_parameters(model: nn.Module):
    rows: list[tuple[str, int, int, Optional[int], int]] = []

    def fmt_row(name: str, params: int, trainable: int, activated: Optional[int], depth: int):
        rows.append((name, params, trainable, activated, depth))

    def module_stats(module: nn.Module) -> tuple[int, int, Optional[int]]:
        params = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        activated = None
        if isinstance(module, MixtureOfExperts) and module.num_experts > 0:
            ratio = module.num_experts_selected / module.num_experts
            activated = int(params * ratio)
        return params, trainable, activated

    def visit(name: str, module: nn.Module, depth: int = 0):
        if module is None:
            return
        params, trainable, activated = module_stats(module)
        fmt_row(name, params, trainable, activated, depth)

        for child_name, child in module.named_children():
            child_display = f"{name}.{child_name}"
            # ModuleList: enumerate to get stable names
            if isinstance(child, nn.ModuleList):
                for idx, layer in enumerate(child):
                    visit(f"{child_display}[{idx}]", layer, depth + 1)
            else:
                visit(child_display, child, depth + 1)

    # top-level modules to traverse
    top_modules = [
        "ch_pos_enc",
        "rope_pos_enc",
        "patchify",
        "patch_embed",
        "st_corr",
        "channel_qformer",
        "channel_transformer",
        "temporal_transformer",
        "anti_qformer",
        "decoder_norm",
        "recon_t",
        "recon_f",
        "decoder_query",
        "qformer_queries",
        "dynamic_queries",
        "ch_qformer_attn_delta",
    ]

    for name in top_modules:
        module = getattr(model, name, None)
        if module is None:
            continue
        # tensors/parameters at top level
        if isinstance(module, (torch.Tensor, nn.Parameter)):
            fmt_row(name, module.numel(), module.numel() if getattr(module, "requires_grad", False) else 0, None, 0)
        elif isinstance(module, nn.Module):
            visit(name, module, depth=0)

    total_params = sum(p.numel() for p in model.parameters())
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_activated = sum(r[3] for r in rows if r[3] is not None)
    rows_root_params = sum(r[1] for r in rows if r[4] == 0)
    rows_root_trainable = sum(r[2] for r in rows if r[4] == 0)

    print("\nModel Parameter Breakdown:")
    name_col_width = 70
    header = f"{'Module':<{name_col_width}} {'Params':>15} {'Trainable':>15} {'M Params':>10} {'Activated(MOE)':>15}"
    print(header)
    print("-" * len(header))
    for name, params, trainable, activated, depth in rows:
        m_params = params / 1e6
        activated_str = f"{activated/1e6:.2f}M" if activated is not None else "-"
        indent = "  " * depth
        display_name = f"{indent}{name}"
        print(f"{display_name:<{name_col_width}} {params:15,} {trainable:15,} {m_params:10.2f} {activated_str:>15}")

    print("-" * len(header))
    activated_total_str = f"{total_activated/1e6:.2f}M" if total_activated else "-"
    print(f"{'Total(model)':50} {total_params:15,} {total_trainable:15,} {total_params/1e6:10.2f} {activated_total_str:>15}")
    print(f"{'Total(top-level rows)':50} {rows_root_params:15,} {rows_root_trainable:15,} {rows_root_params/1e6:10.2f} {'-':>15}")

    if rows_root_params != total_params:
        logger.warning("Top-level row sum does not match model total; check for missing components.")

    return total_params


def make_dummy_batch(
        batch_size: int,
        n_channel: int,
        duration_sec: float,
        fs: int,
        patch_size: int,
        device: str, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor, list[str]]:
    # ensure sample length is divisible by patch_size for patchify
    n_samples_raw = duration_sec * fs
    n_samples = int(math.ceil(n_samples_raw / patch_size) * patch_size)
    x = torch.randn(batch_size, n_channel, n_samples, device=device, dtype=dtype)
    chs = torch.arange(n_channel, device=device, dtype=torch.int64).unsqueeze(0).expand(batch_size, -1)
    ds_name = ['seed/10_10' for _ in range(batch_size)]
    return x, chs, ds_name


def estimate_flops(model: nn.Module, x: torch.Tensor, chs: torch.Tensor, task_type: EncoderTaskType,
                   ds_name: list[str]):
    activities = [ProfilerActivity.CPU]
    if x.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    model = model.to(x.device).eval()

    with torch.no_grad():
        with profile(activities=activities, with_flops=True, record_shapes=False) as prof:
            with torch.autograd.profiler.record_function("forward"):
                with autocast(device_type=x.device.type, enabled=True, dtype=torch.bfloat16 if x.device.type == "cuda" else torch.float32):
                    _ = model(x=x, chs=chs, task_type=task_type, ds_name=ds_name)

    total_flops = sum(e.flops for e in prof.key_averages() if e.flops is not None)
    if total_flops == 0:
        logger.warning("Profiler did not return FLOPs. Ensure PyTorch was built with with_flops support.")
        return

    per_sample = total_flops / x.shape[0]
    print(f"Estimated FLOPs: {total_flops/1e9:.3f} GFLOPs | Per-sample: {per_sample/1e9:.3f} GFLOPs")


def benchmark_forward(
        model: nn.Module,
        x: torch.Tensor,
        chs: torch.Tensor,
        task_type: EncoderTaskType,
        amp_dtype: torch.dtype,
        warmup: int,
        iters: int,
        ds_name: list[str]
):
    model = model.to(x.device).eval()
    use_amp = amp_dtype != torch.float32

    if x.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def run_once():
        with autocast(device_type=x.device.type, enabled=use_amp, dtype=amp_dtype):
            out = model(x=x, chs=chs, task_type=task_type, ds_name=ds_name)
        return out

    for _ in range(warmup):
        run_once()
        if x.device.type == "cuda":
            torch.cuda.synchronize()

    import time
    start = time.perf_counter()
    for _ in range(iters):
        run_once()
    if x.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    avg_ms = elapsed * 1000 / iters
    bps = x.shape[0] / (elapsed / iters)

    peak_mem = None
    if x.device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / 1024 / 1024

    print(f"Throughput: {bps:.2f} samples/s | Latency: {avg_ms:.2f} ms/iter | AMP: {use_amp} ({amp_dtype})")
    if peak_mem is not None:
        print(f"Peak CUDA memory: {peak_mem:.1f} MB")


class _RecordFunctionCtx(AbstractContextManager):
    def __init__(self, name: str):
        self._name = name
        self._ctx = None

    def __enter__(self):
        # torch.profiler.record_function exists in newer PyTorch; fallback to autograd profiler.
        try:
            self._ctx = torch.profiler.record_function(self._name)
        except Exception:
            self._ctx = torch.autograd.profiler.record_function(self._name)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._ctx.__exit__(exc_type, exc, tb)


def _install_module_record_hooks(model: nn.Module, mode: str) -> list:
    """Add record_function ranges around module forwards so torch.profiler can attribute time to modules."""
    if mode == "none":
        return []

    top_prefixes = {
        "ch_pos_enc",
        "rope_pos_enc",
        "patchify",
        "patch_embed",
        "st_corr",
        "channel_qformer",
        "channel_transformer",
        "temporal_transformer",
        "anti_qformer",
        "decoder_norm",
        "recon_t",
        "recon_f",
    }

    ctx_by_module: Dict[int, _RecordFunctionCtx] = {}
    handles = []

    def should_track(module_name: str, module_obj: nn.Module) -> bool:
        if mode == "all":
            # skip extremely small/no-op leaves to reduce overhead
            if isinstance(module_obj, (nn.Dropout, nn.Identity)):
                return False
            return module_name != ""
        # mode == "top": only top-level buckets or their immediate children
        if module_name == "":
            return False
        root = module_name.split(".")[0]
        return root in top_prefixes

    for name, module in model.named_modules():
        if not should_track(name, module):
            continue

        def make_pre(nm: str):
            def _pre_hook(mod, inp):
                ctx = _RecordFunctionCtx(f"module::{nm}")
                ctx.__enter__()
                ctx_by_module[id(mod)] = ctx
            return _pre_hook

        def make_post():
            def _post_hook(mod, inp, out):
                ctx = ctx_by_module.pop(id(mod), None)
                if ctx is not None:
                    ctx.__exit__(None, None, None)
            return _post_hook

        handles.append(module.register_forward_pre_hook(make_pre(name)))
        handles.append(module.register_forward_hook(make_post()))

    return handles


def profile_forward_timing(
        model: nn.Module,
        x: torch.Tensor,
        chs: torch.Tensor,
        task_type: EncoderTaskType,
        amp_dtype: torch.dtype,
        ds_name: list[str],
        wait: int,
        warmup: int,
        active: int,
        repeat: int,
        sort_by: str,
        export_path: Optional[str],
        module_level: str,
):
    model = model.to(x.device).eval()
    use_amp = amp_dtype != torch.float32

    activities = [ProfilerActivity.CPU]
    if x.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    handles = _install_module_record_hooks(model, module_level)

    prof_schedule = schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)
    steps = (wait + warmup + active) * repeat

    def run_once():
        with _RecordFunctionCtx(f"task::{task_type.name}"):
            with autocast(device_type=x.device.type, enabled=use_amp, dtype=amp_dtype):
                _ = model(x=x, chs=chs, task_type=task_type, ds_name=ds_name)

    # warmup outside profiler to stabilize kernels
    for _ in range(5):
        run_once()
    if x.device.type == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        with profile(
            activities=activities,
            schedule=prof_schedule,
            record_shapes=False,
            profile_memory=True,
            with_stack=False,
            with_flops=False,
        ) as prof:
            for _ in range(steps):
                run_once()
                prof.step()

    for h in handles:
        h.remove()

    if export_path:
        export_path = os.path.abspath(export_path)
        prof.export_chrome_trace(export_path)
        print(f"Chrome trace exported to: {export_path}")

    sort_key = "cuda_time_total" if (sort_by == "cuda" and x.device.type == "cuda") else "cpu_time_total"
    print("\nProfiler Summary (operators and/or module::... ranges):")
    print(prof.key_averages().table(sort_by=sort_key, row_limit=60))


def _infer_autocast_dtype(dtype_arg: str) -> torch.dtype:
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[dtype_arg]


def _parse_tasks_arg(task: str, tasks: Optional[str]) -> List[EncoderTaskType]:
    if tasks is None or tasks.strip() == "":
        return [EncoderTaskType[task]]
    names = [t.strip() for t in tasks.split(",") if t.strip()]
    return [EncoderTaskType[n] for n in names]


def _export_path_for_task(base: str, task_name: str) -> str:
    base = os.path.abspath(base)
    root, ext = os.path.splitext(base)
    if ext.lower() == ".json":
        return f"{root}.{task_name}.json"
    return f"{base}.{task_name}.json"


def main():
    args = parse_args()
    device = args.device
    amp_dtype = _infer_autocast_dtype(args.dtype)

    print("Initializing Former model for profiling...")
    cfg = load_model_cfg(args.conf_file)
    model = Former(cfg.model)
    pos_bank = torch.load(cfg.pos_bank_ckpt_path)
    model.ch_pos_enc.pos_bank[:] = pos_bank.to(device=model.ch_pos_enc.pos_bank.device,
                                              dtype=model.ch_pos_enc.pos_bank.dtype)
    model.to(device)
    model.reset_parameters()
    count_parameters(model)

    x, chs, ds_name = make_dummy_batch(
        batch_size=args.batch_size,
        n_channel=args.channels,
        duration_sec=args.duration_sec,
        fs=args.fs,
        patch_size=cfg.model.patch_size,
        device=device,
        dtype=torch.float32,
    )

    task_list = _parse_tasks_arg(args.task, args.tasks)

    if args.flops:
        logger.info("Estimating FLOPs with torch.profiler (single forward)...")
        estimate_flops(model, x.to(device), chs.to(device), task_list[0], ds_name)

    if args.profile:
        logger.info("Running torch.profiler timing...")
        for tt in task_list:
            logger.info(f"Profiling task: {tt.name}")
            export_path = None
            if args.profile_export:
                export_path = _export_path_for_task(args.profile_export, tt.name)
            profile_forward_timing(
                model=model,
                x=x.to(device),
                chs=chs.to(device),
                task_type=tt,
                amp_dtype=amp_dtype,
                ds_name=ds_name,
                wait=args.profile_wait,
                warmup=args.profile_warmup,
                active=args.profile_active,
                repeat=args.profile_repeat,
                sort_by=args.profile_sort,
                export_path=export_path,
                module_level=args.profile_module_level,
            )
        return

    if args.benchmark:
        logger.info("Running forward throughput benchmark...")
        results = []
        for tt in task_list:
            print(f"\n=== Benchmark task: {tt.name} ===")
            t0 = time.perf_counter()
            benchmark_forward(model, x.to(device), chs.to(device), tt, amp_dtype, args.warmup, args.iters, ds_name)
            results.append((tt.name, time.perf_counter() - t0))
        if len(results) > 1:
            print("\nWall-time (includes warmup+iters) summary:")
            for name, sec in results:
                print(f"  {name:<8s}: {sec:.2f}s")
    else:
        logger.info("Running a single forward pass for sanity check...")
        with torch.no_grad():
            with autocast(device_type=device.split(":")[0], enabled=amp_dtype != torch.float32, dtype=amp_dtype):
                _ = model(x=x.to(device), chs=chs.to(device), task_type=task_list[0], ds_name=ds_name)
        logger.info("Forward pass completed.")


if __name__ == "__main__":
    sys.exit(main())
