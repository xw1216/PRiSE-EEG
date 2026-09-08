import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Any

import datasets
import debugpy
import numpy as np
import torch
import wandb
from torch import autocast, nn, GradScaler, Tensor
from torch.utils.data import DataLoader
import plotly.graph_objects as go

from common.log import setup_log, format_console_log_dict
from common.path import RUN_ROOT
from common.type import EncoderTaskType
from common.utils import set_seed, get_num_params
from model.conf import FormerSetupArgs
from common.conf import BaseLoRAArgs
from model.model import Former

from model.attention import MixtureOfExperts
from model import lora as lora_utils

from training.distributed.env import get_train_io_path, get_is_torch_run, get_is_slurm_job, get_is_master
from training.distributed.loader import create_pretrain_concat_loader, DistributedGroupBatchSampler
from training.utils.phase_control import PhaseController
from training.distributed.setup import setup_env_args, setup_torch_distributed, clean_torch_distributed

logger = logging.getLogger()


class BaseTrainer(ABC):
    def __init__(self, args: FormerSetupArgs, control: PhaseController):
        self.args: FormerSetupArgs = args
        self.control: PhaseController = control
        self.fs: float = args.fs

        self.model: nn.Module = nn.Identity()
        self.optimizer = None
        self.scaler = None
        self.scheduler = None

        self.world_size: int = 1
        self.rank: int = 0
        self.local_rank: int = 0
        self.device: torch.device

        self.ckpt_dir: str
        self.log_dir: str

        self.epoch: int = 0
        self.cur_train_step: int = 0
        self.cur_eval_step: int = 0

        self.train_task_list: list[EncoderTaskType] = []

        self.use_amp = self.args.dist.use_amp
        self.use_moe = self.args.model.use_moe

    def reset_state(self):
        self.epoch = 0
        self.cur_train_step = 0
        self.cur_eval_step = 0

    def _init_log(self):
        log_dir, ckpt_dir = get_train_io_path(self.args.log)
        if not self.args.dist.use_cpu:
            ckpt_dir = self.broadcast_str(ckpt_dir, max_length=512, rank=self.rank)
            log_dir = self.broadcast_str(log_dir, max_length=512, rank=self.rank)

        self.ckpt_dir = ckpt_dir
        self.log_dir = log_dir
        # file handler is only attached to master
        setup_log(os.path.join(log_dir, "master.log"))

        logger.info(os.environ)
        if get_is_torch_run():
            logger.info(f"Run launched with torchrun, local rank: {self.local_rank}, global rank: {self.rank}")
        elif get_is_slurm_job():
            logger.info(f"Run launched with slurm, local rank: {self.local_rank}, global rank: {self.rank}")
        else:
            logger.info(
                f"Single {'GPU' if not self.args.dist.use_cpu else 'CPU'} job: {self.local_rank}, global rank: {self.rank}")

        return logger

    def encode_str(self, s: str, max_length=512):
        encoded = s.encode()[:max_length]
        encoded += b'\0' * (max_length - len(encoded))
        return torch.ByteTensor(list(encoded)).to(self.device)

    def broadcast_str(self, s, max_length=512, rank=0):
        if rank == 0:
            tensor = self.encode_str(s, max_length)
        else:
            tensor = torch.zeros(max_length, dtype=torch.uint8, device=self.device)
        torch.distributed.broadcast(tensor, src=0)

        bytes_list = tensor.cpu().numpy().tobytes()
        string = bytes_list.split(b'\0')[0].decode()
        return string

    @staticmethod
    def add_wandb_metric_groups(group_metric: list[str]):
        for metric in group_metric:
            idx = metric.rfind('/')
            if idx == -1:
                raise ValueError('No prefix to set metric')
            wandb.define_metric(metric)
            group = metric[:idx]
            wandb.define_metric(f'{group}/*', step_metric=metric)

    def _init_master_env(self):
        if get_is_master():
            self.args.dump_to_yaml(str(Path(self.log_dir, "config.yaml")))
            logger.info(f"log dir: {self.log_dir}, checkpoint dir: {self.ckpt_dir}")

        logger.info(f"Starting job: {self.args.model_type}")
        # system level environment variables
        setup_env_args(self.args.env)
        # random Seed
        set_seed(self.args.dist.seed, self.args.dist.deterministic)
        torch.distributed.barrier()

    def _init_wandb_env(self, metrics: list, group: Optional[str] = None, project: Optional[str] = None):
        if get_is_master() and self.args.log.use_cloud:
            wandb_dir = os.path.join(RUN_ROOT, 'wandb')

            if project is None:
                if self.args.log.cloud.project is None:
                    self.args.log.cloud.project = self.args.model_type
                project = self.args.log.cloud.project

            info_dict = self.args.log.cloud.model_dump()
            info_dict['project'] = project
            run_name = os.path.basename(self.log_dir)
            info_dict['name'] = run_name

            wandb.init(
                dir=wandb_dir,
                group=group,
                config=self.args.model_dump(),
                **info_dict
            )
            self.add_wandb_metric_groups(metrics)

    def _finish_wandb_env(self):
        if get_is_master() and self.args.log.use_cloud:
            wandb.finish()

    def _init_distributed_env(self):
        rank, local_rank, world_size = setup_torch_distributed(self.args.dist)
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        self.world_size = world_size
        self.rank = rank
        self.local_rank = local_rank

        if self.args.dist.use_cpu:
            self.device = torch.device('cpu')
        else:
            self.device = device

        return device

    def _clean_distributed_env(self):
        clean_torch_distributed(self.local_rank)

    def create_loader(self, split: datasets.NamedSplit):
        dataset, sampler, loader = create_pretrain_concat_loader(
            self.args, self.world_size, self.rank, split)
        return dataset, sampler, loader

    @abstractmethod
    def build_model(self, **kwargs):
        model = Former(self.args.model)
        model.reset_parameters()

        # Loading pos bank ckpt
        pos_bank = torch.load(self.args.pos_bank_ckpt_path, weights_only=True, map_location='cpu')
        model.ch_pos_enc.pos_bank[:] = pos_bank

        logger.info(f"Model built")

        if get_is_master():
            n_model_params = get_num_params(model)
            logger.info(f"Model is built, number of parameters: {n_model_params}")

        model = model.to(self.device)

        if not self.args.dist.use_cpu and torch.distributed.is_available() and torch.distributed.is_initialized():
            # DDP defaults `broadcast_buffers=True` and syncs registered buffers via in-place `copy_` at the start of *every* forward.
            # These buffers are constant (not BN running stats), so disabling broadcast is safe and faster.
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.local_rank],
                find_unused_parameters=True,
                broadcast_buffers=False,
            )
        self.model = model
        return model

    @abstractmethod
    def create_optimizer(self, model: nn.Module, train_loader: DataLoader, **kwargs):
        n_steps = int(len(train_loader) * self.args.optim.epochs)
        n_warmup_steps = int(len(train_loader) * self.args.optim.warmup)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.args.optim.lr,
            weight_decay=self.args.optim.weight_decay
        )

        self.scaler = GradScaler(enabled=self.args.dist.use_amp)

        warm_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=self.args.optim.warmup_lr_factor,
            end_factor=1.0,
            total_iters=n_warmup_steps
        )
        cos_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=n_steps - n_warmup_steps,
            eta_min=self.args.optim.min_lr
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warm_scheduler, cos_scheduler],
            milestones=[n_warmup_steps]
        )
        return self.optimizer, self.scaler, self.scheduler

    def create_default_scheduler(self, n_steps: int, n_warmup_steps: int):
        warm_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=self.args.optim.warmup_lr_factor,
            end_factor=1.0,
            total_iters=n_warmup_steps
        )
        cos_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=n_steps - n_warmup_steps,
            eta_min=self.args.optim.min_lr
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warm_scheduler, cos_scheduler],
            milestones=[n_warmup_steps]
        )
        return scheduler

    @abstractmethod
    def run(self):
        pass

    @abstractmethod
    def train_epoch(self, loader_train: DataLoader, sampler_train: DistributedGroupBatchSampler):
        pass

    @abstractmethod
    def evaluate(self, loader_valid: DataLoader, **kwargs):
        pass

    @abstractmethod
    def eval_epoch(self, loader_eval: DataLoader, **kwargs):
        pass

    def debug_server_attach(self):
        if self.args.dist.debug:
            rank = int(os.environ.get('RANK', '0'))
            local_rank = int(os.environ.get('LOCAL_RANK', str(rank)))

            host = os.environ.get('DEBUGPY_HOST', '127.0.0.1')
            port_base = int(os.environ.get('DEBUGPY_PORT_BASE', '5678'))
            # Use LOCAL_RANK to avoid very large ports on multi-node runs.
            port = port_base + local_rank

            debugpy.listen((host, port))
            print(f'[debugpy] rank={rank} local_rank={local_rank} listening on {host}:{port}', flush=True)

            debugpy.wait_for_client()
            debugpy.breakpoint()

    def debug_input_batch(self, x: Tensor, chs: Tensor):
        if self.args.dist.debug:
            test = x.detach().clone()
            logger.info(
                f'input x check: {test.shape} '
                f'nan={torch.sum(test.isnan())} '
                f'inf={torch.sum(test.isinf())} '
                f'{test.shape[1] * test.shape[2] / 256}'
            )

            m = self.model.module if hasattr(self.model, "module") else self.model
            if hasattr(m, "max_n_channel"):
                n_ch = int(m.max_n_channel)
                chs_detach = chs.detach()
                chs_min = int(chs_detach.min().item())
                chs_max = int(chs_detach.max().item())
                if not (0 <= chs_min and chs_max < n_ch):
                    raise RuntimeError(
                        f"[DEBUG] `chs` out of range: min={chs_min}, max={chs_max}, max_n_channel={n_ch}. "
                        f"This will crash CUDA when indexing channel embeddings/masks."
                    )

    def debug_param_grads(self):
        if self.args.dist.debug and get_is_master():
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    logger.info(
                        f"{name} "
                        f"Range: [{param.grad.min():.8f}, {param.grad.max():.8f}], "
                        f"Scale: {param.grad.abs().mean():.8f} "
                        f"Dtype: {param.grad.dtype}"
                    )

    def update_gumbel_temperature(self) -> None:
        cfg = self.args.model
        if not cfg.use_gumbel_query_selection:
            return

        m = self.model.module if hasattr(self.model, "module") else self.model
        selector = m.encoder.gumbel_selector
        if selector is None:
            return

        init_temp = float(cfg.gumbel_temperature_init)
        min_temp = float(cfg.gumbel_temperature_min)
        decay = float(cfg.gumbel_temperature_decay)
        temp = max(min_temp, init_temp * (decay ** self.epoch))
        selector.set_temperature(temp)

    def _common_step(self, batch: dict, train_task: EncoderTaskType):
        x = batch['data'].to(self.device, dtype=torch.float32)
        chs = batch['chs'].to(self.device)
        montage = batch['montage'][0]  # e.g., 'tuab/01_tcp_ar'

        self.debug_input_batch(x, chs)

        with autocast(device_type='cuda', enabled=self.use_amp, dtype=torch.bfloat16):
            outputs = self.model(x=x, chs=chs, task_type=train_task, montage=montage)
            if self.args.model.is_finetune:
                y_hat, y, logits, moe_loss, cls_feature = outputs
            else:
                y_hat, y, moe_loss = outputs

        y_hat = y_hat.to(dtype=y.dtype)
        moe_loss = moe_loss.to(dtype=torch.float32) if moe_loss is not None else None

        if self.args.model.is_finetune:
            # [batch_size, spec_token + signal_len, dim]
            logits = logits.to(dtype=torch.float32)
            return y_hat, y, logits, moe_loss, cls_feature
        else:
            # y & y_hat [batch_size, time_step, channel, ~]
            return y_hat, y, moe_loss

    # -----------------
    # LoRA methods
    # -----------------
    def apply_lora(self, model: nn.Module, lora_args: BaseLoRAArgs) -> nn.Module:
        """
        Apply LoRA to the model based on the provided configuration.
        This should be called BEFORE wrapping the model with DDP.

        Args:
            model: The model to apply LoRA to
            lora_args: LoRA configuration

        Returns:
            The model with LoRA layers injected
        """
        if not lora_args.use_lora:
            logger.info("LoRA is disabled, skipping LoRA injection")
            return model

        # Inject LoRA layers
        model, injected_names = lora_utils.inject_lora(
            model=model,
            target_modules=lora_args.lora_target_modules,
            r=lora_args.lora_r,
            lora_alpha=int(lora_args.lora_alpha),
            lora_dropout=lora_args.lora_dropout
        )

        # Freeze non-LoRA parameters (keep classifier/fusion trainable)
        use_fusion = self.args.model.classifier_args.use_fusion
        lora_utils.freeze_non_lora_params(
            model,
            train_classifier=True,
            train_fusion=use_fusion,
        )

        # Log statistics
        lora_params, total_params = lora_utils.get_lora_param_count(model)
        if get_is_master():
            logger.info(f"LoRA applied: {len(injected_names)} layers injected")
            logger.info(f"LoRA trainable params: {lora_params:,} / {total_params:,} "
                       f"({100 * lora_params / total_params:.2f}%)")

        return model

    def get_lora_optimizer_params(
        self,
        model: nn.Module,
        lora_args: BaseLoRAArgs,
        head_module: Optional[nn.Module] = None,
        fusion_module: Optional[nn.Module] = None,
        head_lr_scale: float = 10.0,
        fusion_lr_scale: float = 5.0,
        base_lr: float = 1e-4,
    ) -> list[dict]:
        """
        Create parameter groups for LoRA training.
        - LoRA parameters: base_lr
        - Head parameters: base_lr * head_lr_scale
        - Fusion parameters: base_lr * fusion_lr_scale

        Args:
            model: The model with LoRA layers
            lora_args: LoRA configuration
            head_module: Optional classifier head module
            fusion_module: Optional fusion module
            head_lr_scale: Learning rate multiplier for head
            fusion_lr_scale: Learning rate multiplier for fusion
            base_lr: Base learning rate

        Returns:
            List of parameter groups for optimizer
        """
        if not lora_args.use_lora:
            raise ValueError("get_lora_optimizer_params called but LoRA is not enabled")

        # Collect parameter IDs for head and fusion
        head_param_ids = set()
        fusion_param_ids = set()

        if head_module is not None:
            head_param_ids = {id(p) for p in head_module.parameters() if p.requires_grad}
        if fusion_module is not None:
            fusion_param_ids = {id(p) for p in fusion_module.parameters() if p.requires_grad}

        # Categorize parameters
        lora_params = []
        head_params = []
        fusion_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            param_id = id(param)

            if param_id in head_param_ids:
                head_params.append(param)
            elif param_id in fusion_param_ids:
                fusion_params.append(param)
            elif 'lora_' in name:
                lora_params.append(param)
            # Other trainable params are ignored (should not exist with proper freezing)

        # Build parameter groups
        param_groups = []

        if head_params:
            param_groups.append({
                'params': head_params,
                'lr': base_lr * head_lr_scale,
                'name': 'head'
            })
        if fusion_params:
            param_groups.append({
                'params': fusion_params,
                'lr': base_lr * fusion_lr_scale,
                'name': 'fusion'
            })
        if lora_params:
            param_groups.append({
                'params': lora_params,
                'lr': base_lr,
                'name': 'lora',
                # LoRA matrices are typically sensitive to AdamW decoupled weight decay.
                # Keeping weight_decay=0 here often improves finetune stability and final metrics.
                'weight_decay': 0.0,
            })

        if get_is_master():
            logger.info(f"Optimizer param groups: "
                       f"head={len(head_params)}, "
                       f"fusion={len(fusion_params)}, "
                       f"lora={len(lora_params)}")

        return param_groups

    def save_lora_checkpoint(self, suffix: str = "", metric: Optional[float] = None):
        """
        Save only LoRA weights to a checkpoint file.

        Args:
            suffix: Optional suffix for the checkpoint filename
            metric: Optional metric value to include
        """
        if not hasattr(self.args, 'ft') or not self.args.ft.lora.use_lora:
            logger.warning("LoRA is not enabled, skipping LoRA checkpoint save")
            return None

        filename = f"lora_{self.args.model_type}"
        if suffix:
            filename += f"_{suffix}"
        filename += f"_e_{self.epoch}_s_{self.cur_train_step}.pt"

        save_path = os.path.join(self.ckpt_dir, filename)

        if get_is_master():
            m = self.model.module if hasattr(self.model, "module") else self.model
            lora_state = lora_utils.get_lora_state_dict(m)

            checkpoint = {
                'lora_state_dict': lora_state,
                'lora_config': self.args.ft.lora.model_dump(),
                'epoch': self.epoch,
                'step': self.cur_train_step,
                'metric': metric,
            }
            torch.save(checkpoint, save_path)
            logger.info(f"LoRA checkpoint saved to {save_path}")

        torch.distributed.barrier()
        return save_path

    def load_lora_checkpoint(self, model: nn.Module, path: str, strict: bool = True):
        """
        Load LoRA weights from a checkpoint file.

        Args:
            model: The model with LoRA layers
            path: Path to the LoRA checkpoint
            strict: Whether to strictly enforce that all keys match
        """
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        lora_state = checkpoint.get('lora_state_dict', checkpoint)

        missing, unexpected = lora_utils.load_lora_state_dict(model, lora_state, strict=strict)

        if get_is_master():
            if missing:
                logger.warning(f"Missing LoRA keys: {missing}")
            if unexpected:
                logger.warning(f"Unexpected LoRA keys: {unexpected}")
            logger.info(f"LoRA weights loaded from {path}")

        return missing, unexpected

    def _clip_grad_norm_(self):
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.optim.clip)
        return grad_norm.detach().cpu().item()

    def _get_named_lrs(self) -> dict[str, float]:
        """Return scheduler LRs keyed by optimizer param-group name.

        Rationale: relying on param group indices is brittle when new groups are added.
        are added. We attach a stable `name` field to each param group and resolve LRs by name.
        """
        if self.optimizer is None or self.scheduler is None:
            return {}

        lrs = self.scheduler.get_last_lr()
        groups = getattr(self.optimizer, "param_groups", [])
        if len(lrs) != len(groups):
            # Should not happen, but keep a safe fallback
            return {f"group_{i}": float(lr) for i, lr in enumerate(lrs)}

        out: dict[str, float] = {}
        dup_cnt: dict[str, int] = {}
        for i, (pg, lr) in enumerate(zip(groups, lrs)):
            base = str(pg.get("name", f"group_{i}"))
            if base in out:
                dup_cnt[base] = dup_cnt.get(base, 1) + 1
                key = f"{base}_{dup_cnt[base]}"
            else:
                key = base
            out[key] = float(lr)
        return out

    def _log_metrics(self, log_data, prefix: str, commit: bool = True):
        if get_is_master():
            logger.info(format_console_log_dict(log_data, prefix=prefix))

            if self.args.log.use_cloud:
                wandb.log(log_data, commit=commit)

    @staticmethod
    def calc_uniform_save_indices(loader: DataLoader):
        ckpt_uniform_indices = np.linspace(start=0, stop=len(loader) - 1, num=3, dtype=int, endpoint=True)
        logger.info(f'Ckpt for uniform will be saved at step {ckpt_uniform_indices.tolist()}')
        return ckpt_uniform_indices

    # -----------------
    # MoE monitoring (shared across pretrain/finetune)
    # DeepSeek V3 style: bias-based load balancing
    # -----------------
    # def _set_moe_bias_update_speed(self, speed: float) -> None:
    #     """Set bias update speed for DeepSeek V3 style load balancing."""
    #     for layer in self._iter_moe_layers():
    #         if hasattr(layer, "set_bias_update_speed"):
    #             layer.set_bias_update_speed(speed)
    #         elif hasattr(layer, "bias_update_speed"):
    #             layer.bias_update_speed = speed

    def _sync_moe_expert_bias(self) -> None:
        """Synchronize expert_bias across all DDP ranks.

        Since broadcast_buffers=False is set in DDP to avoid graph issues,
        we need to manually sync expert_bias after each optimizer step.
        This ensures consistent routing decisions across all GPUs.
        """
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return
        for layer in self._iter_moe_layers():
            layer.sync_expert_bias()

    def _iter_moe_layers(self) -> list[MixtureOfExperts]:
        m = self.model.module if hasattr(self.model, "module") else self.model
        return [x for x in m.modules() if isinstance(x, MixtureOfExperts)]

    @torch.no_grad()
    def _read_moe_stats_scalar(self) -> dict[str, float]:
        """Read current MoE monitoring buffers and aggregate across layers (scalars only)."""
        moe_layers = self._iter_moe_layers()
        if len(moe_layers) == 0:
            return {
                "num_layers": 0.0,
                "load_cv_mean": 0.0,
                "load_cv_max": 0.0,
                "router_entropy_mean": 0.0,
                "top1_prob_mean": 0.0,
                "active_experts_mean": 0.0,
                "expert_bias_mean": 0.0,
                "expert_bias_std": 0.0,
                "expert_bias_max": 0.0,
                "expert_bias_min": 0.0,
                "load_deviation_max": 0.0,
            }

        def _stack_attr(name: str, is_vector: bool = False) -> Tensor:
            """Stack attributes across MoE layers.

            Args:
                name: Attribute name to collect from each layer.
                is_vector: If True, use torch.cat for vector attributes (e.g., expert_bias);
                           If False, reshape to scalar and use torch.stack.
            """
            vals = []
            for layer in moe_layers:
                if hasattr(layer, name):
                    v = getattr(layer, name)
                    if isinstance(v, Tensor) and (not is_vector or v.dim() >= 1):
                        val = v.detach().to(dtype=torch.float32)
                        vals.append(val if is_vector else val.reshape(()))
            if len(vals) == 0:
                return torch.zeros(1 if is_vector else (), device=self.device, dtype=torch.float32)
            return torch.cat(vals, dim=0) if is_vector else torch.stack(vals, dim=0)

        load_cv = _stack_attr("batch_load_cv")
        entropy = _stack_attr("batch_router_entropy")
        top1 = _stack_attr("batch_top1_prob")
        active = _stack_attr("batch_active_experts")

        # DeepSeek V3: bias and load deviation stats
        bias_all = _stack_attr("expert_bias", is_vector=True)
        load_dev_all = _stack_attr("batch_load_deviation", is_vector=True)

        return {
            "moe_layers": float(len(moe_layers)),
            "load_cv_mean": load_cv.mean().cpu().item(),
            "load_cv_max": load_cv.max().cpu().item(),
            "router_entropy_mean": entropy.mean().cpu().item(),
            "top1_prob_mean": top1.mean().cpu().item(),
            "active_experts_mean": active.mean().cpu().item(),
            "expert_bias_mean": bias_all.mean().cpu().item(),
            "expert_bias_std": bias_all.std(unbiased=False).cpu().item(),
            "expert_bias_max": bias_all.max().cpu().item(),
            "expert_bias_min": bias_all.min().cpu().item(),
            "load_deviation_max": load_dev_all.abs().max().cpu().item(),
        }

    @staticmethod
    def _aggregate_moe_stats(forward_stats: list[dict[str, float]]) -> dict[str, float]:
        """Aggregate MoE stats across multiple forwards in the same batch.

        Each entry in `forward_stats` is an output of `BaseTrainer._read_moe_stats_scalar()`.
        We average the key metrics across forwards so that:
          - per-batch logging reflects the whole batch (3 forwards)
          - DeepSeek V3 style bias updates use accurate load deviation signals
        """
        if len(forward_stats) == 0:
            return {}

        def _mean_or_zero(xs: list[float]) -> float:
            if len(xs) == 0:
                return 0.0
            return float(sum(xs) / float(len(xs)))

        keys = forward_stats[0].keys()
        out: dict[str, float] = {}
        for k in keys:
            out[k] = _mean_or_zero([float(s.get(k, 0.0)) for s in forward_stats])
        return out

    @torch.no_grad()
    def _create_moe_log_data(self, moe_stats: dict[str, float], is_train: bool = False):
        prefix = "moe" if is_train else "moe_eval_batch"
        log_data: dict[str, Any] = {
            f"{prefix}/step": self.cur_train_step if is_train else self.cur_eval_step,
            f"{prefix}/epoch": self.epoch,
        }

        for k, v in moe_stats.items():
            log_data.update({f"{prefix}/{k}": v})

        return log_data

    @staticmethod
    def reduce_max_tensor(t: Tensor) -> Tensor:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            x = t.clone()
            torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.MAX)
            return x
        return t


    @staticmethod
    def reduce_sum_tensor(t: Tensor):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tensor = t.clone()
            torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
            return tensor
        return t

    @staticmethod
    def reduce_all_avg_tensor(*args: Tensor) -> list[Tensor]:
        for arg in args:
            torch.distributed.all_reduce(arg, op=torch.distributed.ReduceOp.AVG)
        return list(args)

    @staticmethod
    @torch.no_grad()
    def all_reduce_losses(local_n_sample: Tensor, global_n_sample: Tensor, *losses: Tensor):
        device = losses[0].device
        w = local_n_sample.to(device=device, dtype=torch.float64)
        g = global_n_sample.to(device=device, dtype=torch.float64)

        shapes = [x.shape for x in losses]
        lens = [x.numel() for x in losses]

        buf = torch.cat([x.reshape(-1).to(torch.float64) for x in losses]) * w
        torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
        buf /= g

        outs, i = [], 0
        for shp, n in zip(shapes, lens):
            elem = buf[i:i + n].reshape(shp).detach()
            outs.append(elem)
            i += n

        return outs[0] if len(outs) == 1 else tuple(outs)

    def _gather_tensor_to_master(self, tensor: Tensor, max_length: int) -> Optional[list[Tensor]]:
        exist_mask = torch.tensor([tensor.shape[0]], dtype=torch.int32, device=self.device)
        mask_gather_list = [torch.zeros_like(exist_mask) for _ in range(self.world_size)] \
            if get_is_master() else None
        torch.distributed.gather(exist_mask, gather_list=mask_gather_list, dst=0)

        tensor_pad = torch.zeros([max_length, *(tensor.shape[1:])], dtype=tensor.dtype, device=tensor.device)
        tensor_pad[:tensor.shape[0]] = tensor
        gather_list = [torch.zeros_like(tensor_pad) for _ in range(self.world_size)] \
            if get_is_master() else None
        torch.distributed.gather(tensor_pad, gather_list=gather_list, dst=0)

        if get_is_master():
            for i in range(len(gather_list)):
                gather_list[i] = gather_list[i][:mask_gather_list[i]]

        return gather_list

    def save_checkpoint(self, is_best=False, is_milestone=False, metric=None):
        """
        Checkpoint will only be saved by master process.
        You can affect ckpt filename by SetupArgs name and bool parameters
        """
        # return save_path for all process for switch stage
        if self.args.model.is_finetune and is_milestone:
            filename = f"ckpt_{self.args.model_type}_milestone.pt"
        else:
            filename = f"ckpt_{'best_' if is_best else ''}{self.args.model_type}_e_{self.epoch}_s_{self.cur_train_step}.pt"

        save_path = os.path.join(self.ckpt_dir, filename)

        if get_is_master():
            config = self.args.model_dump(mode='json')
            if is_best:
                checkpoint = {
                    'conf': config,
                    'epoch': self.epoch,
                    'step': self.cur_train_step,
                    'model_state_dict': self.model.state_dict(),
                    'metric': metric,
                }
            else:
                # model_state_dict = {k: v.to(torch.bfloat16) for k, v in self.model.state_dict().items()}
                checkpoint = {
                    'conf': config,
                    'epoch': self.epoch,
                    'step': self.cur_train_step,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scaler_state_dict': self.scaler.state_dict()
                }

            torch.save(checkpoint, save_path)
            # with gzip.open(save_path, 'wb') as f:
            #     # noinspection PyTypeChecker
            #     torch.save(checkpoint, f)
            logger.info(f"Checkpoint saved to {save_path}")

        torch.distributed.barrier()
        return save_path

    @staticmethod
    def _calc_confusion_matrix(pred: Tensor, target: Tensor, n_class: int) -> Tensor:
        pred, target = pred.long(), target.long()

        linear_indices = target * n_class + pred
        conf_matrix_flat = torch.bincount(linear_indices, minlength=n_class * n_class)
        conf_matrix = conf_matrix_flat.reshape(n_class, n_class)

        return conf_matrix

    @staticmethod
    def _classification_report(matrix: Tensor, labels: list[str]):
        report = {}
        n_class = len(labels)
        confusion_matrix = matrix.clone().cpu()

        for i, label_name in enumerate(labels):
            tp = confusion_matrix[i, i].item()
            fp = confusion_matrix[:, i].sum().item() - tp
            fn = confusion_matrix[i, :].sum().item() - tp
            support = confusion_matrix[i, :].sum().item()

            precision = tp / (tp + fp) if (tp + fp) != 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) != 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0.0

            report[str(label_name)] = {
                'precision': precision,
                'recall': recall,
                'f1-score': f1,
                'support': support
            }

        # overall statistics
        total_samples = confusion_matrix.sum().item()
        accuracy = confusion_matrix.diag().sum().item() / total_samples if total_samples != 0 else 0.0

        n_tp = torch.diag(confusion_matrix).sum().item()
        cohen_p_observe = n_tp / total_samples if total_samples != 0 else 0.0

        pe = (confusion_matrix.sum(dim=1).float() @ confusion_matrix.sum(dim=0).float()).item()
        cohen_p_expect = pe / (total_samples ** 2) if total_samples != 0 else 0.0
        cohen_kappa = (cohen_p_observe - cohen_p_expect) / (1 - cohen_p_expect) if 1 - cohen_p_expect > 1e-6 else 0.0

        # macro average
        macro_precision = sum(v['precision'] for v in report.values()) / n_class
        macro_recall = sum(v['recall'] for v in report.values()) / n_class
        macro_f1 = sum(v['f1-score'] for v in report.values()) / n_class

        # weighted average
        weighted_precision = sum(
            v['precision'] * v['support'] for v in report.values()) / total_samples if total_samples != 0 else 0.0
        weighted_recall = sum(
            v['recall'] * v['support'] for v in report.values()) / total_samples if total_samples != 0 else 0.0
        weighted_f1 = sum(
            v['f1-score'] * v['support'] for v in report.values()) / total_samples if total_samples != 0 else 0.0

        report['macro avg'] = {
            'precision': macro_precision,
            'recall': macro_recall,
            'f1-score': macro_f1,
            'support': total_samples
        }
        report['weighted avg'] = {
            'precision': weighted_precision,
            'recall': weighted_recall,
            'f1-score': weighted_f1,
            'support': total_samples
        }
        report['accuracy'] = accuracy
        report['cohen kappa'] = cohen_kappa

        return report

    @staticmethod
    def _draw_html_confusion_matrix(confusion_matrix: Tensor, class_names: list[str]):
        confusion_matrix = confusion_matrix.cpu().numpy()
        row_sums = confusion_matrix.sum(axis=1)
        row_sums[row_sums == 0] = 1
        confusion_matrix_percent = confusion_matrix.astype('float') / row_sums[:, np.newaxis] * 100

        annotations = []
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                text = f"{confusion_matrix[i, j]}\n({confusion_matrix_percent[i, j]:.1f}%)"
                annotations.append(
                    dict(
                        x=j, y=i,
                        text=text,
                        font=dict(color="white" if i == j else "black", size=12),  # White text on diagonal
                        showarrow=False
                    )
                )

        fig = go.Figure(data=go.Heatmap(
            z=confusion_matrix,
            x=class_names,
            y=class_names,
            colorscale="Blues",  # Common palettes: Blues, Viridis, Greys
            colorbar=dict(title="Counts"),  # Use "Percentage" for percent scale
            hoverongaps=False,
            text=confusion_matrix,  # Hover shows raw values
            hoverinfo="x+y+text"
        ))

        # Layout adjustments
        fig.update_layout(
            title="Confusion Matrix",
            xaxis=dict(title="Predicted Label", tickfont=dict(size=12), constrain="domain"),
            yaxis=dict(title="True Label", tickfont=dict(size=12), autorange="reversed"),
            annotations=annotations,
            font=dict(family="Arial", size=12),  # Use a readable font
            margin=dict(l=80, r=50, b=80, t=50),
            width=600,  # Figure width
            height=600,  # Figure height
            autosize=False
        )

        # Highlight diagonal (optional)
        # for i in range(len(class_names)):
        #     fig.add_shape(
        #         type="rect",
        #         x0=i - 0.5, y0=i - 0.5, x1=i + 0.5, y1=i + 0.5,
        #         line=dict(color="gold", width=2),  # Gold box for diagonal
        #         opacity=0.3
        #     )

        fig.update_layout(title="Confusion Matrix")
        return fig.to_html()
