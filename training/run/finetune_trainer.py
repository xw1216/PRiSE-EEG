import logging
import os
import re
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Optional

import datasets
import pandas as pd
import torch
import wandb
from sklearn.metrics import roc_auc_score, average_precision_score
from torch import nn, GradScaler, Tensor
from torch.nn.functional import softmax
from torch.utils.data import DataLoader

from common.log import format_console_log_dict
from common.type import EncoderTaskType
from data.processor.wrapper import get_dataset_n_class, get_dataset_category, get_dataset_shape_info
from model.conf import FormerSetupArgs
from model.model import FormerMixedFinetune
from training.distributed.env import get_is_master
from training.distributed.loader import create_finetune_single_loader, DistributedGroupBatchSampler
from training.utils.phase_control import PhaseController
from training.utils.trainer import BaseTrainer
from training.utils.loss import RMSELoss


logger = logging.getLogger()


class FinetuneTrainer(BaseTrainer):
    def __init__(self, args: FormerSetupArgs, control: PhaseController):
        super().__init__(args, control)
        self.orig_args = args.model_copy()

        self.train_task_list: list[EncoderTaskType] = [EncoderTaskType.CLS]
        self.datasets: list[str] = list(args.ft.datasets.keys())
        self.loss_fns: list = [torch.nn.CrossEntropyLoss(reduction='mean'), RMSELoss(reduction="mean")]
        self.loss_fns_name = ['ce', 'rmse']

        self.encoder = None
        self.fusion = None
        self.classifier = None

        self.cur_dataset = None
        self.cur_dataset_config = None
        self.cur_dataset_category = None

        # DeepSeek V3 style: sequence-wise auxiliary loss scaling (for MoE finetune)
        self.moe_seq_aux_global_coef = self.args.optim.moe_seq_aux_global_coef
        
        # MoE logic unification: disable MoE balance when encoder is frozen or LoRA is used
        # This is determined after model building when we know the finetune config
        self.moe_finetune_enabled = False  # Will be set in build_model

        # Encoder freeze schedule (epoch-based)
        self._encoder_frozen: bool = False

    def prepare_finetune_config(self, ds_name: str, ds_config: str):
        args = self.orig_args.model_copy()
        args.model_type += f"_ft_{ds_name}_{ds_config}"

        args.optim.epochs = args.ft.epochs
        args.optim.warmup = args.ft.warmup
        args.optim.lr = args.ft.lr
        args.optim.clip = args.ft.clip
        args.optim.min_lr = args.ft.min_lr
        args.optim.warmup_lr_factor = args.ft.warmup_lr_factor

        args.model.is_finetune = True
        args.model.classifier_args.n_class = get_dataset_n_class(ds_name, ds_config)

        args.data.batch_size = args.ft.batch_size
        args.data.sample_ratio = args.ft.sample_ratio

        args.log.log_train_step_interval = args.ft.log_train_step_interval
        args.log.log_valid_step_interval = args.ft.log_valid_step_interval

        args.log.ckpt_epoch_interval = args.ft.ckpt_epoch_interval
        args.log.ckpt_step_ratio_interval_epoch = args.ft.ckpt_step_ratio_interval_epoch

        self.args = args
        return args

    @staticmethod
    def reduce_all_avg_tensor(*args: list[Tensor]):
        for arg in args:
            torch.distributed.all_reduce(arg, op=torch.distributed.ReduceOp.AVG)
        return args

    def create_single_loader(self, ds_name: str, ds_config: str, split: datasets.NamedSplit):
        dataset, sampler, loader, weight = create_finetune_single_loader(
            self.args, ds_name, ds_config, self.world_size, self.rank, split)
        return dataset, sampler, loader, weight[0]

    def _compute_dataset_shape(self, ds_name: str, ds_config: str) -> dict[str, tuple[int, int, int]]:
        """Compute input shape (n_patches, n_queries, embed_dim) for all montages in a dataset.
        
        Note:
            FlattenMLPHead consumes encoder context shaped as [B, T, Q, D],
            where Q is the number of query groups (static + dynamic). It does
            not depend on raw channel count.
        
        Returns:
            Dictionary mapping montage_key to (n_patches, n_queries, embed_dim)
        """
        patch_size = self.args.model.patch_size
        embed_dim = self.args.model.dim
        fs = self.args.fs
        n_queries = self._calc_query_groups()
        
        # Get shape info for all montages
        shape_info_raw = get_dataset_shape_info(ds_name, ds_config, fs)
        
        ds_shape_info = {}
        for montage_key, (n_timepoints, _) in shape_info_raw.items():
            n_patches = n_timepoints // patch_size
            ds_shape_info[montage_key] = (n_patches, n_queries, embed_dim)
            logger.info(f"Dataset {ds_name} montage {montage_key}: "
                       f"n_patches={n_patches}, n_queries={n_queries}, embed_dim={embed_dim}")
        
        return ds_shape_info

    def _calc_query_groups(self) -> int:
        cfg = self.args.model
        n_queries = cfg.n_query_channel_groups
        if cfg.use_query_dynamic:
            if cfg.use_gumbel_query_selection:
                n_queries += cfg.gumbel_top_k
            else:
                n_queries += cfg.n_query_dynamic_groups
        return n_queries

    def build_model(self, **kwargs):
        ds_name = kwargs["ds_name"]
        ds_config = kwargs["ds_config"]
        assert (ds_name in self.args.ft.datasets.keys() and
                ds_config == self.args.ft.datasets[ds_name])

        if self.args.ft.checkpoint:
            load_path = self.args.ft.checkpoint
            logger.info(f"Pretrained weights will be loaded from specified path: {self.args.ft.checkpoint}")
        else:
            load_path = self.control.best_pretrain_path
            logger.info(f"Pretrained weights will be loaded from auto saved best in pretrain: {self.control.best_pretrain_path}")

        # Compute input shape for FLATTEN_MLP (classifier path)
        hybrid_mode = self.args.model.classifier_args.hybrid_mode
        classifier_head_type = self.args.model.classifier_args.classifier_head_type
        use_montage_heads = self.args.model.classifier_args.use_montage_heads
        in_shape = None
        if use_montage_heads:
            in_shape = self._compute_dataset_shape(ds_name, ds_config)
            for montage_key, shape in in_shape.items():
                logger.info(f"FLATTEN_MLP shape for {montage_key}: {shape}")
        
        ds_n_class = int(self.args.model.classifier_args.n_class)
        ds_dict = {ds_name: ds_n_class}

        ds_shape_info = in_shape if use_montage_heads else None

        model = FormerMixedFinetune(
            cfg=self.args.model,
            ds_dict=ds_dict,
            ds_shape_info=ds_shape_info,
        )
        model.load_pretrained_weights(load_path)
        logger.info(
            "Finetune Model built with "
            f"classifier_head_type={classifier_head_type.value}, "
            f"fusion_head_type={self.args.model.classifier_args.fusion_head_type.value}, "
            f"hybrid_mode={hybrid_mode.value}"
        )
        logger.info(f"ClassifierHeader for dataset {ds_name}-{ds_config} added")

        self.encoder = model.encoder
        self.fusion = model.fusion
        self.classifier = model.classifier

        # Apply LoRA if enabled (must be before DDP and after loading pretrained weights)
        if self.args.ft.lora.use_lora:
            # Note: apply_lora also freezes non-LoRA params,
            # so freeze_encoder is effectively overridden when LoRA is used
            model = self.apply_lora(model, self.args.ft.lora)
        elif self.args.ft.freeze_encoder:
            # Freeze backbone for the whole run if needed (only when LoRA is not used).
            for param in model.encoder.parameters():
                param.requires_grad = False

        model = model.to(self.device)

        if not self.args.dist.use_cpu and torch.distributed.is_available() and torch.distributed.is_initialized():
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.local_rank],
                find_unused_parameters=(not self.args.ft.with_reconstruct),
                # See BaseTrainer.build_model for rationale.
                broadcast_buffers=False,
            )
        self.model = model
        logger.info(f"Finetune model initialized")
        
        # MoE logic unification: disable MoE balance update when encoder is frozen or LoRA is used
        # In these modes, the MoE experts are not being trained, so balance updates are meaningless
        if self.use_moe:
            if self.args.ft.lora.use_lora or self.args.ft.freeze_encoder:
                self.moe_finetune_enabled = False
                logger.info("MoE balance disabled: encoder is frozen or LoRA mode")
            else:
                self.moe_finetune_enabled = True
        else:
            self.moe_finetune_enabled = False

        if self.args.dist.debug:
            for name, param in model.named_parameters():
                if self.args.ft.freeze_encoder and 'classifier' not in name:
                    continue
                print(f"{name} param scale: {param.abs().mean().item():.6f}")

        return model

    def _should_freeze_encoder(self) -> bool:
        """Runtime freeze decision for current epoch."""
        if self.args.ft.lora.use_lora:
            return False
        if self.args.ft.freeze_encoder:
            return True
        freeze_epochs = int(getattr(self.args.ft, "freeze_encoder_epochs", 0) or 0)
        return freeze_epochs > 0 and self.epoch < freeze_epochs

    def _set_encoder_frozen(self, freeze: bool) -> None:
        """Apply encoder train/eval + requires_grad to the underlying (possibly DDP-wrapped) model."""
        m = self.model.module if hasattr(self.model, "module") else self.model
        if not hasattr(m, "encoder"):
            return

        if freeze:
            m.encoder.eval()
            for p in m.encoder.parameters():
                p.requires_grad = False
        else:
            m.encoder.train()
            for p in m.encoder.parameters():
                p.requires_grad = True

        self._encoder_frozen = freeze

        # Keep MoE balance consistent with whether experts are actually being trained
        if self.use_moe:
            self.moe_finetune_enabled = (not freeze)
        else:
            self.moe_finetune_enabled = False

    def _maybe_update_freeze_state(self) -> None:
        desired = self._should_freeze_encoder()
        if desired != self._encoder_frozen:
            self._set_encoder_frozen(desired)
            logger.info(f"Encoder freeze state changed: {desired} (epoch={self.epoch})")


    def create_optimizer(self, model: nn.Module, train_loader: DataLoader, **kwargs):
        n_steps = len(train_loader) * self.args.optim.epochs
        n_warmup_steps = len(train_loader) * self.args.optim.warmup

        # Use LoRA-specific optimizer params if LoRA is enabled
        use_fusion = self.args.model.classifier_args.use_fusion

        if self.args.ft.lora.use_lora:
            # Get LoRA-aware parameter groups
            # Note: model may be wrapped in DDP, need to get the underlying module
            m = model.module if hasattr(model, "module") else model
            params = self.get_lora_optimizer_params(
                model=m,
                lora_args=self.args.ft.lora,
                head_module=self.classifier,
                fusion_module=self.fusion if use_fusion else None,
                head_lr_scale=self.args.ft.head_lr_scale,
                fusion_lr_scale=self.args.ft.fusion_lr_scale,
                base_lr=self.args.optim.lr,
            )
        else:
            # Original parameter grouping
            params = [{
                'params': self.classifier.parameters(),
                'lr': self.args.optim.lr * self.args.ft.head_lr_scale,
                'name': 'head'
            },]

            if use_fusion:
                params.append({
                    'params': self.fusion.parameters(),
                    'lr': self.args.optim.lr * self.args.ft.fusion_lr_scale,
                    'name': 'fusion'
                })

            if not self.args.ft.freeze_encoder:
                params.append({
                    'params': self.encoder.parameters(),
                    'lr': self.args.optim.lr,
                    'name': 'encoder'
                })

        self.optimizer = torch.optim.AdamW(
            params,
            # lr=self.args.optim.lr,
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

    def _gather_result(self, logits: Tensor, targets: Tensor) -> tuple[Optional[Tensor], Optional[Tensor]]:
        logit = logits.detach()
        target = targets.detach()

        logits_list = self._gather_tensor_to_master(logit, self.args.data.batch_size)
        target_list = self._gather_tensor_to_master(target, self.args.data.batch_size)

        if get_is_master():
            all_logits = torch.cat(logits_list, dim=0)
            all_target = torch.cat(target_list, dim=0)
            return all_logits.cpu(), all_target.cpu()
        return None, None
    
    @staticmethod
    def _all_reduce_sample_loss(*args: Tensor, op=torch.distributed.ReduceOp.SUM):
        for i in range(len(args)):
            torch.distributed.all_reduce(args[i], op)
        return args
        
    def train_epoch(self, loader_train: DataLoader, sampler_train: DistributedGroupBatchSampler):
        n_class = self.args.model.classifier_args.n_class

        self.model.train()
        # Ensure encoder freeze state matches schedule (and keeps dropout/bn behavior stable)
        if self._encoder_frozen and not self.args.ft.lora.use_lora:
            m = self.model.module if hasattr(self.model, "module") else self.model
            m.encoder.eval()

        sampler_train.set_epoch(self.epoch)
        self.update_gumbel_temperature()

        ckpt_step_indices = self.calc_uniform_save_indices(loader_train)

        for step_in_epoch, batch in enumerate(loader_train):
            batch: dict
            self.optimizer.zero_grad(set_to_none=True)

            labels = batch['label'].to(self.device)
            y_hat, y, logits, moe_loss, cls_feature = self._common_step(batch, self.train_task_list[0])

            if n_class <= 1:
                pred = logits.squeeze(-1).to(dtype=torch.float32)
                tgt = labels.to(dtype=torch.float32).view_as(pred)
                loss_task = self.loss_fns[1](pred, tgt)
            else:
                loss_task = self.loss_fns[0](logits, labels.to(dtype=torch.int64))

            if self.args.ft.with_reconstruct:
                loss_recon = self.loss_fns[1](y_hat, y)
                loss = (loss_task * (1 - self.args.ft.lambda_recon) +
                        loss_recon * self.args.ft.lambda_recon)
            else:
                loss_recon = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss = loss_task
            
            # Add MoE auxiliary loss if enabled and in full finetune mode
            loss_moe = torch.tensor(0.0, dtype=torch.float32, device=self.device)
            if self.moe_finetune_enabled and moe_loss is not None:
                loss_moe = moe_loss * self.moe_seq_aux_global_coef
                loss = loss + loss_moe

            moe_stats = self._read_moe_stats_scalar() if self.use_moe else {}

            # Backward pass
            self.scaler.scale(loss).backward()
            if self.args.dist.debug:
                for name, param in self.model.named_parameters():
                    if get_is_master() and param.grad is not None:
                        logger.info(
                            f"{name} "
                            f"Range: [{param.grad.min():.8f}, {param.grad.max():.8f}], "
                            f"Scale: {param.grad.abs().mean():.8f}")

            # Gradient clipping
            grad_norm = self._clip_grad_norm_()
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # DeepSeek V3: Sync expert bias across DDP ranks after optimizer step
            # Only sync when MoE finetune is enabled (full encoder training)
            if self.moe_finetune_enabled:
                self._sync_moe_expert_bias()

            # Logging
            if self.cur_train_step % self.args.log.log_train_step_interval == 0:
                with torch.no_grad():
                    loss_items = [loss, loss_task, loss_recon]
                    if self.moe_finetune_enabled:
                        loss_items.append(loss_moe)
                    loss_list = self.reduce_all_avg_tensor(*loss_items)
                    loss_all = torch.stack(loss_list, dim=0)

                    if get_is_master():
                        vals = loss_all.detach().cpu().tolist()
                        use_fusion = self.args.model.classifier_args.use_fusion

                        base = "train"
                        log_data = {
                            f"{base}/epoch": self.epoch,
                            f"{base}/step": self.cur_train_step,
                            f"{base}/loss": vals[0],
                            f"{base}/loss_task": vals[1],
                            f"{base}/loss_recon": vals[2],
                            f"{base}/grad_norm": grad_norm,
                            f"{base}/gram": torch.cuda.memory_allocated(self.device) / 1e9,
                        }

                        lrs = self._get_named_lrs()
                        if self.moe_finetune_enabled and len(vals) > 3:
                            log_data.update({f"{base}/loss_moe": vals[3]})
                        if 'head' in lrs:
                            log_data.update({f"{base}/header_lr": lrs['head']})
                        if use_fusion:
                            if 'fusion' in lrs:
                                log_data.update({f"{base}/fusion_lr": lrs['fusion']})
                        
                        # LoRA mode: show lora_lr; Non-LoRA mode: show encoder_lr if not frozen
                        if self.args.ft.lora.use_lora:
                            if 'lora' in lrs:
                                log_data.update({f"{base}/lora_lr": lrs['lora']})
                        elif not self._encoder_frozen:
                            if 'encoder' in lrs:
                                log_data.update({f"{base}/encoder_lr": lrs['encoder']})
                        # Classification-only metrics
                        if n_class > 1:
                            all_logits, all_target = self._gather_result(logits, labels)
                            all_pred = all_logits.argmax(dim=1).cpu()
                            cm = self._calc_confusion_matrix(all_pred, all_target, len(self.cur_dataset_category))
                            report = self._classification_report(cm, self.cur_dataset_category)
                            log_data.update({
                                f"{base}/accuracy": report['accuracy'],
                                f"{base}/cohen_kappa": report['cohen kappa'],
                                f"{base}/f1": report['weighted avg']['f1-score'],
                                f"{base}/pr": report['weighted avg']['precision'],
                                f"{base}/recall": report['macro avg']['recall'],
                            })
                            if n_class == 2:
                                try:
                                    all_target_np = all_target.numpy()
                                    all_probs = softmax(all_logits, dim=1)[:, 1].numpy()
                                    log_data.update({
                                        f"{base}/auroc": roc_auc_score(all_target_np, all_probs),
                                        f"{base}/auc_pr": average_precision_score(all_target_np, all_probs),
                                    })
                                except ValueError as e:
                                    logger.warning(f'Error in calculating AUROC/AUC-PR: {e}')

                        if self.use_moe:
                            log_moe_data = self._create_moe_log_data(moe_stats, is_train=True)
                            self._log_metrics(log_moe_data, prefix="moe", commit=False)

                        self._log_metrics(log_data, prefix="train", commit=True)

            # if step_in_epoch in ckpt_step_indices:
            #     self.save_checkpoint()

            self.cur_train_step += 1
            self.scheduler.step()

    def eval_epoch(self, loader_eval: DataLoader, **kwargs):
        prefix = kwargs.get('prefix', 'eval')
        self.model.eval()
        logits_store, labels_store = [], []

        with torch.no_grad():
            n_class = self.args.model.classifier_args.n_class
            n_sample = torch.tensor(0, dtype=torch.int64, device=self.device)
            n_losses = 4 if self.moe_finetune_enabled else 3
            total_loss = torch.zeros([n_losses], dtype=torch.float64, device=self.device)
            total_confusion_matrix = torch.zeros(
                (n_class, n_class), dtype=torch.int64, device=self.device)

            use_amp = self.args.dist.use_amp
            for batch in loader_eval:
                labels = batch['label'].to(self.device)
                y_hat, y, logits, moe_loss, cls_feature = self._common_step(batch, self.train_task_list[0])
                if self.use_moe and (self.cur_eval_step % self.args.log.log_valid_step_interval == 0):
                    moe_stats = self._read_moe_stats_scalar()
                    log_moe_data = self._create_moe_log_data(moe_stats, is_train=False)
                    self._log_metrics(log_moe_data, prefix="moe_eval_batch", commit=False)

                if n_class <= 1:
                    pred = logits.squeeze(-1).to(dtype=torch.float32)
                    tgt = labels.to(dtype=torch.float32).view_as(pred)
                    loss_task = self.loss_fns[1](pred, tgt)
                else:
                    loss_task = self.loss_fns[0](logits, labels.to(dtype=torch.int64))

                if self.args.ft.with_reconstruct:
                    loss_recon = self.loss_fns[1](y_hat, y)
                    loss = (loss_task * (1 - self.args.ft.lambda_recon) +
                            loss_recon * self.args.ft.lambda_recon)
                else:
                    loss_recon = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                    loss = loss_task

                loss_moe = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                if self.moe_finetune_enabled and moe_loss is not None:
                    loss_moe = moe_loss * self.moe_seq_aux_global_coef
                    loss = loss + loss_moe

                cnt = torch.tensor(labels.size(0), dtype=torch.int32, device=self.device)
                loss_parts = [loss, loss_task, loss_recon]
                if self.moe_finetune_enabled:
                    loss_parts.append(loss_moe)
                loss_sum = torch.stack(loss_parts, dim=0) * cnt

                cnt, loss_sum = self._all_reduce_sample_loss(cnt, loss_sum)
                n_sample += cnt
                total_loss += loss_sum

                if n_class > 1:
                    all_logits, all_target = self._gather_result(logits, labels)
                    if get_is_master():
                        all_pred = torch.argmax(all_logits, dim=1).detach()
                        cm = self._calc_confusion_matrix(all_pred, all_target, n_class)
                        total_confusion_matrix += cm.to(total_confusion_matrix.device)

                        # collect logits and labels for auc-pr and auroc
                        if n_class == 2:
                            logits_store.append(all_logits)
                            labels_store.append(all_target)

                self.cur_eval_step += 1

            loss = total_loss / n_sample if n_sample != 0 else 0.0
            if get_is_master():
                loss_list = loss.detach().cpu().tolist()
                use_fusion = self.args.model.classifier_args.use_fusion

                base = f"{prefix}"
                log_data = {
                    f"{base}/epoch": self.epoch,
                    f"{base}/gram": torch.cuda.memory_allocated(self.device) / 1e9,
                    f"{base}/loss": loss_list[0],
                    f"{base}/loss_task": loss_list[1],
                    f"{base}/loss_recon": loss_list[2],
                }

                lrs = self._get_named_lrs()
                if self.moe_finetune_enabled and len(loss_list) > 3:
                    log_data.update({f"{base}/loss_moe": loss_list[3]})
                if 'head' in lrs:
                    log_data.update({f"{base}/header_lr": lrs['head']})
                if use_fusion:
                    if 'fusion' in lrs:
                        log_data.update({f"{base}/fusion_lr": lrs['fusion']})
                
                # LoRA mode: show lora_lr; Non-LoRA mode: show encoder_lr if not frozen
                if self.args.ft.lora.use_lora:
                    if 'lora' in lrs:
                        log_data.update({f"{base}/lora_lr": lrs['lora']})
                elif not self._encoder_frozen:
                    if 'encoder' in lrs:
                        log_data.update({f"{base}/encoder_lr": lrs['encoder']})
                if n_class > 1:
                    report = self._classification_report(total_confusion_matrix, self.cur_dataset_category)
                    log_data.update({
                        f"{base}/accuracy": report['accuracy'],
                        f"{base}/cohen_kappa": report['cohen kappa'],
                        f"{base}/f1": report['weighted avg']['f1-score'],
                        f"{base}/pr": report['weighted avg']['precision'],
                        f"{base}/recall": report['macro avg']['recall'],
                    })
                    if n_class == 2:
                        all_target_np = torch.concat(labels_store, dim=0).numpy() if labels_store else None
                        all_logits_cat = torch.concat(logits_store, dim=0) if logits_store else None
                        if all_target_np is not None and all_logits_cat is not None:
                            all_probs = softmax(all_logits_cat, dim=1)[:, 1].numpy()
                            try:
                                log_data.update({
                                    f"{base}/auroc": roc_auc_score(all_target_np, all_probs),
                                    f"{base}/auc_pr": average_precision_score(all_target_np, all_probs),
                                })
                            except ValueError as e:
                                logger.warning(f'Error in calculating AUROC/AUC-PR: {e}')

                    metric = torch.tensor(report['accuracy'], dtype=torch.float32, device=self.device)
                else:
                    # Regression: higher-is-better metric for existing control logic
                    metric = torch.tensor(-float(loss_list[1]), dtype=torch.float32, device=self.device)

                # Keep console logs scalar-only, but log confusion matrices to wandb like multitask trainer.
                logger.info(format_console_log_dict(log_data, prefix=base))

                if self.args.log.use_cloud:
                    wandb_data = deepcopy(log_data)
                    if n_class > 1:
                        matrix = total_confusion_matrix.detach().cpu().numpy()
                        df = pd.DataFrame(matrix, columns=self.cur_dataset_category)
                        wandb_data.update({f"{base}/cm": wandb.Table(dataframe=df)})
                        if prefix == 'test':
                            wandb_data.update({f"{base}/plot": wandb.Html(self._draw_html_confusion_matrix(
                                total_confusion_matrix.detach().cpu(), class_names=self.cur_dataset_category
                            ))})
                    wandb.log(wandb_data, commit=True)
            else:
                metric = torch.empty([1], dtype=torch.float32, device=self.device)

            torch.distributed.broadcast(metric, src=0)
            return metric.cpu().item()

    def evaluate(self, loader_valid: DataLoader, **kwargs):
        return self.eval_epoch(loader_valid, **kwargs)

    def _create_ft_wandb_log_data(self, log_data: dict, prefix: str, report: dict, confusion_matrix: Tensor):
        if prefix == 'train':
            return log_data

        # eval epoch metrics
        wandb_data = deepcopy(log_data)
        report_table = wandb.Table(columns=["Class", "Precision", "Recall", "F1-Score", "Support"])
        for idx, class_name in enumerate(self.cur_dataset_category):
            row = [
                class_name,
                report[class_name]['precision'],
                report[class_name]['recall'],
                report[class_name]['f1-score'],
                report[class_name]['support']
            ]
            report_table.add_data(*row)

        for avg_type in ['macro avg', 'weighted avg']:
            row = [
                avg_type,
                report[avg_type]['precision'],
                report[avg_type]['recall'],
                report[avg_type]['f1-score'],
                report[avg_type]['support']
            ]
            report_table.add_data(*row)
        wandb_data.update({f"{prefix}/report": report_table})

        matrix = confusion_matrix.cpu().numpy()
        df = pd.DataFrame(matrix, columns=self.cur_dataset_category)
        confusion_table = wandb.Table(dataframe=df)

        wandb_data.update({f"{prefix}/cm": confusion_table})

        if prefix == 'test':
            wandb_data.update({f"{prefix}/plot": wandb.Html(self._draw_html_confusion_matrix(
                confusion_matrix, class_names=self.cur_dataset_category))})

        return wandb_data

    def _create_ft_log_data(self, prefix, loss_all, report, step=0, grad_norm=0.0,):
        loss, loss_cls, loss_recon = loss_all.detach().cpu().tolist()

        log_data =  {
            f"{prefix}/epoch": self.epoch,
            f"{prefix}/step": step,
            f"{prefix}/loss": loss,
            f"{prefix}/loss_ce": loss_cls,
            f"{prefix}/loss_rmse": loss_recon,
            f"{prefix}/grad_norm": grad_norm,
            f"{prefix}/gram": torch.cuda.memory_allocated(self.device) / 1e9,
            f"{prefix}/accuracy": report['accuracy'],
            f"{prefix}/cohen_kappa": report['cohen kappa'],
            f"{prefix}/f1": report['weighted avg']['f1-score'],
            f"{prefix}/pr": report['weighted avg']['precision'],
            f"{prefix}/recall": report['macro avg']['recall'],
        }

        if 'auroc' in report.keys():
            log_data.update({
                f"{prefix}/auroc": report['auroc'],
                f"{prefix}/auc_pr": report['auc_pr'],
            })

        if prefix != 'train':
            log_data.pop(f"{prefix}/grad_norm")
            log_data.pop(f"{prefix}/step")

        # Report learning rates based on parameter groups
        use_fusion = self.args.model.classifier_args.use_fusion

        lrs = self._get_named_lrs()
        if 'head' in lrs:
            log_data.update({f"{prefix}/header_lr": lrs['head']})
        if use_fusion and 'fusion' in lrs:
            log_data.update({f"{prefix}/fusion_lr": lrs['fusion']})
        if self.args.ft.lora.use_lora and 'lora' in lrs:
            log_data.update({f"{prefix}/lora_lr": lrs['lora']})
        elif (not self._encoder_frozen) and 'encoder' in lrs:
            log_data.update({f"{prefix}/encoder_lr": lrs['encoder']})
        return log_data

    def load_single_dataset(self, ds_name, ds_config):
        dataset_train, sampler_train, loader_train, weight_train = self.create_single_loader(
            ds_name, ds_config, datasets.Split.TRAIN)
        dataset_valid, _, loader_valid, weight_valid = self.create_single_loader(
            ds_name, ds_config, datasets.Split.VALIDATION)
        dataset_test, _, loader_test, weight_test = self.create_single_loader(
            ds_name, ds_config, datasets.Split.TEST)

        n_class = int(get_dataset_n_class(ds_name, ds_config))

        # Regression datasets: skip class weight computation
        if n_class <= 1:
            for name in ['train', 'valid', 'test']:
                logger.info(f'Sample distribution for {ds_name} {name}: regression (n_class=1)')
            return loader_train, loader_valid, loader_test, sampler_train, None

        for name, distri in zip(['train', 'valid', 'test'], [weight_train, weight_valid, weight_test]):
            logger.info(f'Sample distribution for {ds_name} {name}: {distri}')

        if ds_name == 'seed':
            class_weights = torch.tensor([1.2, 1.5, 1]).float()
        # elif ds_name == 'workload':
        #     class_weights = torch.tensor([1.0, 5.0]).float()
        else:
            if self.args.ft.loss_weight_type == 'sqrt':
                class_weights = len(dataset_train) / torch.sqrt(weight_train.float() + 1)
            elif self.args.ft.loss_weight_type == 'log':
                class_weights = len(dataset_train) / torch.log(weight_train.float() + 1)
            elif self.args.ft.loss_weight_type == 'absolute':
                class_weights = len(dataset_train) / (weight_train.float() + 1)
            else:
                raise ValueError(f'{self.args.ft.loss_weight_type} is not supported.')

        logger.info(f'Class weights: {class_weights}')
        class_weights = class_weights.to(device=self.device)
        return loader_train, loader_valid, loader_test, sampler_train, class_weights

    def list_sorted_ft_ckpt(self, ds_name: str, ds_config: str):
        pattern = re.compile(
            r"^ckpt_(?:best_)?allee_local_ft_"  # Match with or without best prefix
            rf"(?P<ds_name>{re.escape(ds_name)})_"
            rf"(?P<ds_config>{re.escape(ds_config)})"
            r"_e_(?P<e>\d+)_s_(?P<s>\d+)\.pt\.gz$"
        )

        matched_files = []
        for file_path in Path(self.ckpt_dir).iterdir():
            if not file_path.is_file():
                continue

            match = pattern.match(file_path.name)
            if match:
                groups = match.groupdict()
                e = int(groups["e"])
                s = int(groups["s"])
                matched_files.append((e, s, file_path.resolve()))

        sorted_files = sorted(matched_files, key=lambda x: (x[0], x[1]))
        sorted_files = [str(item[2]) for item in sorted_files]

        return sorted_files

    def run(self):
        try:
            self._init_distributed_env()
            self._init_log()
            self._init_master_env()
            
            self.control.switch_to_finetune()
            self.control.reset_best()

            dataset_names = [key for key in self.args.ft.datasets.keys()]
            builder_configs = [val for val in self.args.ft.datasets.values()]

            # One wandb run per dataset. Project name is suffixed with dataset name.
            base_project = self.args.log.cloud.project or self.orig_args.model_type
            group = f"{self.orig_args.model_type}_ft_sep"

            # Metrics are not namespaced by dataset anymore.
            wandb_metrics: list[str] = [
                "train/step",
                "eval/epoch",
                "test/epoch",
            ]
            if self.use_moe:
                wandb_metrics.extend([
                    "moe/step",
                    "moe_eval_batch/step",
                ])

            for ds_name, ds_config in zip(dataset_names, builder_configs):
                logger.info(f'--- Starting finetune on {ds_name}-{ds_config} ---')
                self.cur_dataset = ds_name
                self.cur_dataset_config = ds_config
                self.cur_dataset_category = get_dataset_category(self.cur_dataset, self.cur_dataset_config)
                self.prepare_finetune_config(ds_name, ds_config)

                # Init wandb for this dataset (and finish after dataset training)
                project = f"{base_project}_{ds_name}"
                self._init_wandb_env(wandb_metrics, group=group, project=project)

                loader_train, loader_valid, loader_test, sampler_train, class_weights = (
                    self.load_single_dataset(ds_name, ds_config))

                if class_weights is not None:
                    self.loss_fns[0] = torch.nn.CrossEntropyLoss(reduction='mean', weight=class_weights)

                self.build_model(ds_name=ds_name, ds_config=ds_config)

                # Initialize encoder freeze state (epoch=0) and build optimizer accordingly
                self._set_encoder_frozen(self._should_freeze_encoder())
                self.create_optimizer(self.model, loader_train)

                for epoch in range(self.args.optim.epochs):
                    # Update freeze state at epoch boundary (may rebuild optimizer/scheduler)
                    self._maybe_update_freeze_state()
                    self.train_epoch(loader_train, sampler_train)
                    metric = self.evaluate(loader_valid, prefix='eval')
                    if metric > self.control.best_metric:
                        # save ckpt function ensures only master can access file
                        # but other processes will log path and metric for user to check cuda synchronize
                        ckpt_path = self.save_checkpoint(is_best=True, metric=metric)
                        self.control.update_best(metric, ckpt_path)
                    else:
                        if (epoch + 1) % self.args.log.ckpt_epoch_interval == 0:
                            self.save_checkpoint()

                    self.evaluate(loader_test, prefix='test')
                    self.epoch += 1

                self.save_checkpoint(is_milestone=True)
                # self.test_all_ckpt(ds_name, ds_config, loader_test)

                # Finish this dataset's wandb run
                self._finish_wandb_env()

                self.reset_state()
                self.control.reset_best()

                logger.info(f'--- Ending finetune on {ds_name}-{ds_config} ---')

        except Exception:
            # Critical for DDP/SLURM debugging: without this, one-rank failures look like a hang.
            rank = getattr(self, "rank", -1)
            local_rank = getattr(self, "local_rank", -1)
            logger.error(
                "Finetune crashed (rank=%s, local_rank=%s, pid=%s). Full traceback follows.",
                rank,
                local_rank,
                os.getpid(),
            )
            logger.error("%s", traceback.format_exc())
            raise
        finally:
            logger.info("Cleaning distributed environment")
            self._clean_distributed_env()
            logger.info("Finetune finished")
