import logging
import os
import traceback
from copy import deepcopy
from typing import Optional, Any

import torch
from torch import nn, GradScaler, Tensor
from torch.nn.functional import softmax
from torch.utils.data import DataLoader

import wandb
import datasets
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

from common.log import format_console_log_dict
from common.type import EncoderTaskType
from data.processor.wrapper import get_dataset_n_class, get_dataset_category, get_dataset_shape_info
from model.conf import FormerSetupArgs
from model.model import FormerMixedFinetune
from training.distributed.loader import DistributedGroupBatchSampler
from training.distributed.env import get_is_master
from training.distributed.loader import create_finetune_mixed_loader, create_finetune_loader_list
from training.utils.phase_control import PhaseController
from training.utils.trainer import BaseTrainer
from training.utils.loss import RMSELoss


logger = logging.getLogger()


class FinetuneMultiTaskTrainer(BaseTrainer):
    def __init__(self, args: FormerSetupArgs, control: PhaseController):
        super().__init__(args, control)

        self.train_task_list: list[EncoderTaskType] = [EncoderTaskType.CLS]
        self.datasets: list[str] = list(args.ft.datasets.keys())
        self.ce_loss_fns: list = []
        self.ce_loss_fns_name = []
        self.rmse_loss_fn = RMSELoss(reduction="mean")

        self.ds_dict = {}

        self.enable_moe_balance = self.args.ft.enable_moe_balance
        self.moe_seq_aux_global_coef = self.args.ft.moe_seq_aux_global_coef
        
        # MoE logic unification: will be auto-set in build_model based on freeze_encoder and use_lora
        self.moe_finetune_enabled = False
        
        # Encoder freeze schedule (epoch-based)
        self._encoder_frozen: bool = False

    def _should_freeze_encoder(self) -> bool:
        if self.args.ft.lora.use_lora:
            return False
        if self.args.ft.freeze_encoder:
            return True
        freeze_epochs = self.args.ft.freeze_encoder_epochs
        return freeze_epochs > 0 and self.epoch < freeze_epochs

    def _set_encoder_frozen(self, freeze: bool) -> None:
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

        # MoE balance only meaningful when experts are trained
        if self.use_moe:
            self.moe_finetune_enabled = (not freeze) and bool(self.enable_moe_balance)
        else:
            self.moe_finetune_enabled = False

    def _maybe_update_freeze_state(self) -> None:
        desired = self._should_freeze_encoder()
        if desired != self._encoder_frozen:
            self._set_encoder_frozen(desired)
            logger.info(f"Encoder freeze state changed: {desired} (epoch={self.epoch})")

    # noinspection DuplicatedCode
    def apply_finetune_config(self):
        self.args.model_type += f"_ft_multitask"
        self.args.model.is_finetune = True

        self.args.optim.epochs = self.args.ft.epochs
        self.args.optim.warmup = self.args.ft.warmup
        self.args.optim.lr = self.args.ft.lr
        self.args.optim.clip = self.args.ft.clip
        self.args.optim.min_lr = self.args.ft.min_lr
        self.args.optim.warmup_lr_factor = self.args.ft.warmup_lr_factor

        self.args.data.batch_size = self.args.ft.batch_size
        self.args.data.sample_ratio = self.args.ft.sample_ratio

        self.args.log.log_train_step_interval = self.args.ft.log_train_step_interval
        self.args.log.log_valid_step_interval = self.args.ft.log_valid_step_interval

        self.args.log.ckpt_epoch_interval = self.args.ft.ckpt_epoch_interval
        self.args.log.ckpt_step_ratio_interval_epoch = self.args.ft.ckpt_step_ratio_interval_epoch

    def collect_dataset_info(self):
        """Collect dataset information including shape info for FLATTEN_MLP head."""
        patch_size = self.args.model.patch_size
        embed_dim = self.args.model.dim
        fs = self.args.fs
        n_queries = self._calc_query_groups()
        
        self.ds_dict = {}
        for idx, (ds_name, ds_config) in enumerate(self.args.ft.datasets.items()):
            # Get shape info for each montage: (n_timepoints, n_channels)
            shape_info_raw = get_dataset_shape_info(ds_name, ds_config, fs)
            
            # Convert to (n_patches, n_channels, embed_dim)
            shape_info = {}
            for montage_key, (n_timepoints, _) in shape_info_raw.items():
                n_patches = n_timepoints // patch_size
                shape_info[montage_key] = (n_patches, n_queries, embed_dim)

            self.ds_dict[ds_name] = {
                'idx': idx,
                'config': ds_config,
                'n_class': get_dataset_n_class(ds_name, ds_config),
                'category': get_dataset_category(ds_name, ds_config),
                'shape_info': shape_info,
            }
            
            # Log shape info
            for montage_key, (n_p, n_q, d) in self.ds_dict[ds_name]['shape_info'].items():
                logger.info(
                    f"Dataset {ds_name} montage {montage_key}: "
                    f"n_patches={n_p}, n_queries={n_q}, embed_dim={d}"
                )

    def _calc_query_groups(self) -> int:
        cfg = self.args.model
        n_queries = cfg.n_query_channel_groups
        if cfg.use_query_dynamic:
            if cfg.use_gumbel_query_selection:
                n_queries += cfg.gumbel_top_k
            else:
                n_queries += cfg.n_query_dynamic_groups
        return n_queries

    def get_ds_idx(self, ds_name):
        return self.ds_dict[ds_name]['idx']

    def get_ds_n_class(self, ds_name):
        return self.ds_dict[ds_name]['n_class']

    def get_ds_category(self, ds_name):
        return self.ds_dict[ds_name]['category']

    def create_loader(self, split: datasets.NamedSplit):
        return create_finetune_mixed_loader(self.args, self.world_size, self.rank, split)

    def create_loader_list(self, split: datasets.NamedSplit):
        return create_finetune_loader_list(self.args, self.world_size, self.rank, split)

    def load_dataset(self):
        # weight_option = self.args.ft.loss_weight_type
        # if self.args.ft.loss_scale_per_dataset:
        #     self.args.ft.loss_weight_type = 'statistics'

        _, sampler_train, loader_train, weight_train = self.create_loader(datasets.Split.TRAIN)
        _, _, loader_list_valid, _ = self.create_loader_list(datasets.Split.VALIDATION)
        _, _, loader_list_test, _ = self.create_loader_list(datasets.Split.TEST)

        # if self.args.ft.loss_scale_per_dataset:
        #     self.args.ft.loss_weight_type = weight_option

        for weight, ds_name in zip(weight_train, self.ds_dict.keys()):
            self.ds_dict[ds_name].update({'weight': weight})

        return loader_train, loader_list_valid, loader_list_test, sampler_train

    def build_loss_fns(self):
        smooth = self.args.ft.label_smoothing

        ds_sample_cnt = []
        for ds_name in self.ds_dict.keys():
            weight = self.ds_dict[ds_name]['weight'].to(device=self.device)
            # cnt = weight.sum().item()
            # ds_sample_cnt.append(cnt)
            # weight = calc_distribution_weight(cnt, weight, self.args.ft.loss_weight_type).to(device=self.device)
            self.ce_loss_fns.append(nn.CrossEntropyLoss(reduction='mean', weight=weight, label_smoothing=smooth))
            self.ce_loss_fns_name.append(f'ce_{ds_name}')

        if self.args.ft.loss_scale_per_dataset:
            # portion = torch.tensor(ds_sample_cnt, device='cpu')
            # portion = portion.sum() / portion
            # portion = (portion / portion.max()).tolist()
            # logger.info('Loss scale per dataset enabled:')
            # for ds_name, p in zip(self.ds_dict.keys(), portion):
            for ds_name in self.ds_dict.keys():
                if ds_name == 'tuab':
                    p = 0.1
                else:
                    p = 1.0
                self.ds_dict[ds_name]['loss_scale'] = p
                logger.info(f'\t{ds_name} loss scale: {p}')

        # self.loss_fns.append(RMSELoss(reduction='mean'))
        # self.loss_fns_name.append(f'rmse')

    def build_model(self):
        if self.args.ft.checkpoint:
            load_path = self.args.ft.checkpoint
            logger.info(f"Pretrained weights will be loaded from specified path: {self.args.ft.checkpoint}")
        else:
            load_path = self.control.best_pretrain_path
            logger.info(f"Pretrained weights will be loaded from auto saved best in pretrain: {self.control.best_pretrain_path}")

        ds_n_class_dict = {ds_name: info['n_class'] for ds_name, info in self.ds_dict.items()}
        
        # Build ds_shape_info for FLATTEN_MLP (classifier path)
        hybrid_mode = self.args.model.classifier_args.hybrid_mode
        classifier_head_type = self.args.model.classifier_args.classifier_head_type
        use_montage_heads = self.args.model.classifier_args.use_montage_heads

        ds_shape_info = None
        if use_montage_heads:
            ds_shape_info = {}
            for ds_name, info in self.ds_dict.items():
                # Add all montages, not just the first one
                for montage_key, shape in info['shape_info'].items():
                    ds_shape_info[montage_key] = shape
                    logger.info(f"FLATTEN_MLP shape for {montage_key}: {shape}")
        
        model = FormerMixedFinetune(
            cfg=self.args.model, 
            ds_dict=ds_n_class_dict,
            ds_shape_info=ds_shape_info,
        )
        missing, unexpected = model.load_pretrained_weights(load_path)

        logger.info(
            "Multitask finetune Model built with "
            f"classifier_head_type={classifier_head_type.value}, "
            f"fusion_head_type={self.args.model.classifier_args.fusion_head_type.value}, "
            f"hybrid_mode={hybrid_mode.value}"
        )
        if missing:
            logger.warning(f"Missing keys in pretrained weights: {missing}")
        if unexpected:
            logger.warning(f"Unexpected keys in pretrained weights: {unexpected}")

        # Apply LoRA if enabled (must be before DDP and after loading pretrained weights)
        if self.args.ft.lora.use_lora:
            # Note: apply_lora also freezes non-LoRA params,
            # so freeze_encoder is effectively overridden when LoRA is used
            model = self.apply_lora(model, self.args.ft.lora)
        elif self.args.ft.freeze_encoder:
            # Freeze encoder if needed (only when LoRA is not used)
            for param in model.encoder.parameters():
                param.requires_grad = False

        model = model.to(self.device)

        if not self.args.dist.use_cpu and torch.distributed.is_available() and torch.distributed.is_initialized():
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self.local_rank],
                find_unused_parameters=True,
                broadcast_buffers=False,
            )

        self.model = model
        logger.info(f"Finetune model initialized")
        
        # MoE logic unification: auto-determine whether to enable MoE balance
        # Disable when encoder is frozen or LoRA is used (experts not being trained)
        if self.use_moe:
            if self.args.ft.lora.use_lora or self.args.ft.freeze_encoder:
                self.moe_finetune_enabled = False
                logger.info("MoE balance auto-disabled: encoder is frozen or LoRA mode")
            else:
                # Use config flag if explicitly set, otherwise enable
                self.moe_finetune_enabled = self.enable_moe_balance
                if self.moe_finetune_enabled:
                    logger.info("MoE balance enabled for full encoder finetuning")
        else:
            self.moe_finetune_enabled = False
        
        if self.args.dist.debug:
            for name, param in model.named_parameters():
                if self.args.ft.freeze_encoder and 'encoder' in name:
                    continue
                print(f"{name} param scale: {param.abs().mean().item():.6f}")

        return model

    def create_optimizer(self, model: nn.Module, train_loader: DataLoader, **kwargs):
        n_steps = len(train_loader) * self.args.optim.epochs
        n_warmup_steps = len(train_loader) * self.args.optim.warmup

        # Get underlying model (unwrap DDP if needed)
        m = model.module if hasattr(model, "module") else model
        
        use_fusion = self.args.model.classifier_args.use_fusion

        # Build parameter groups based on LoRA mode
        if self.args.ft.lora.use_lora:
            # LoRA mode: use LoRA-aware parameter groups
            params = self.get_lora_optimizer_params(
                model=m,
                lora_args=self.args.ft.lora,
                head_module=m.classifier,
                fusion_module=m.fusion if use_fusion else None,
                head_lr_scale=self.args.ft.head_lr_scale,
                fusion_lr_scale=self.args.ft.fusion_lr_scale,
                base_lr=self.args.optim.lr,
            )
        else:
            # Non-LoRA mode: build parameter groups from model
            params = [{
                    'name': 'head',
                    'params': m.classifier.parameters(),
                    'lr': self.args.optim.lr * self.args.ft.head_lr_scale,
            }]
            if use_fusion:
                params.append({
                        'name': 'fusion',
                        'params': m.fusion.parameters(),
                        'lr': self.args.optim.lr * self.args.ft.fusion_lr_scale,
                })
            if not self.args.ft.freeze_encoder:
                params.append({
                        'name': 'encoder',
                        'params': m.encoder.parameters(),
                        'lr': self.args.optim.lr,
                })

        self.optimizer = torch.optim.AdamW(
            params,
            # lr=self.args.optim.lr,
            weight_decay=self.args.optim.weight_decay
        )

        self.scaler = GradScaler(enabled=self.args.dist.use_amp)
        self.scheduler = self.create_default_scheduler(n_steps, n_warmup_steps)

        return self.optimizer, self.scaler, self.scheduler

    def _gather_result(self, logits: Tensor, targets: Tensor) -> tuple[Optional[Tensor], Optional[Tensor]]:
        logits_list = self._gather_tensor_to_master(logits, self.args.data.batch_size)
        target_list = self._gather_tensor_to_master(targets, self.args.data.batch_size)

        if get_is_master():
            all_logits = torch.cat(logits_list, dim=0)
            all_target = torch.cat(target_list, dim=0)
            return all_logits.cpu(), all_target.cpu()
        return None, None
    
    @staticmethod
    def _all_reduce_sample_loss(*args: list[Tensor], op=torch.distributed.ReduceOp.SUM):
        for i in range(len(args)):
            torch.distributed.all_reduce(args[i], op)
        return args
        
    def train_epoch(self, loader_train: DataLoader, sampler_train: DistributedGroupBatchSampler):
        self.model.train()
        if self._encoder_frozen and not self.args.ft.lora.use_lora:
            m = self.model.module if hasattr(self.model, "module") else self.model
            m.encoder.eval()

        sampler_train.set_epoch(self.epoch)
        self.update_gumbel_temperature()
        ckpt_step_indices = self.calc_uniform_save_indices(loader_train)

        batch: dict[str, Any]
        for step_in_epoch, batch in enumerate(loader_train):
            self.optimizer.zero_grad(set_to_none=True)

            labels = batch['label'].to(self.device)
            ds_name = batch['ds_name'][0]

            y_hat, y, logits, moe_loss, cls_feature = self._common_step(batch, EncoderTaskType.CLS)

            n_class = int(self.get_ds_n_class(ds_name))
            if n_class > 1:
                # Classification task
                loss_task = self.ce_loss_fns[self.get_ds_idx(ds_name)](logits, labels.to(dtype=torch.int64))
            else:
                # Regression task
                pred = logits.squeeze(-1).to(dtype=torch.float32)
                tgt = labels.to(dtype=torch.float32).view_as(pred)
                loss_task = self.rmse_loss_fn(pred, tgt)

            if self.args.ft.with_reconstruct:
                loss_recon = self.rmse_loss_fn(y_hat, y)
                loss = (loss_task * (1 - self.args.ft.lambda_recon) + loss_recon * self.args.ft.lambda_recon)
            else:
                loss_recon = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                loss = loss_task
            
            if self.use_moe:
                moe_stats = self._read_moe_stats_scalar()
                if self.moe_finetune_enabled and moe_loss is not None:
                    moe_loss = moe_loss * self.moe_seq_aux_global_coef
                    loss += moe_loss
            else:
                moe_stats = {}

            if self.args.ft.loss_scale_per_dataset:
                loss = loss * self.ds_dict[ds_name]['loss_scale']

            # Backward pass
            self.scaler.scale(loss).backward()

            with torch.no_grad():
                self.debug_param_grads()

            # Gradient clipping
            grad_norm = self._clip_grad_norm_()
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Only sync MoE expert bias when finetune is enabled (full encoder training)
            if self.moe_finetune_enabled:
                self._sync_moe_expert_bias()

            # Logging
            if self.cur_train_step % self.args.log.log_train_step_interval == 0:
                with torch.no_grad():
                    # Be cautious, large batch_size may cause cuda memory run out
                    loss_list = self.reduce_all_avg_tensor(
                        loss.detach().clone(),
                        loss_task.detach().clone(),
                        loss_recon.detach().clone()
                    )
                    if self.use_moe and self.enable_moe_balance:
                        loss_list.extend(self.reduce_all_avg_tensor(
                            moe_loss.detach().clone()
                        ))
                    loss_all = torch.stack(loss_list, dim=0)

                    if self.use_moe:
                        log_moe_data = self._create_moe_log_data(moe_stats, is_train=True)
                        self._log_metrics(log_moe_data, prefix="moe", commit=False)

                    log_data = self._create_ft_train_log_data('train', loss_all, self.cur_train_step, grad_norm)
                    self._log_metrics(log_data, prefix="train")

            # if step_in_epoch in ckpt_step_indices:
            #     self.save_checkpoint()

            self.cur_train_step += 1
            self.scheduler.step()

    @torch.no_grad()
    def eval_epoch(self, loader_list_eval: list[DataLoader], **kwargs):
        prefix = kwargs.get('prefix', 'eval')
        self.model.eval()
        ds_metrics = {}
        for ds_name in self.ds_dict.keys():
            n_class = self.get_ds_n_class(ds_name)
            ds_metrics[ds_name] = {
                'loss_sum': torch.zeros([4 if self.use_moe and self.enable_moe_balance else 3], dtype=torch.float64, device=self.device),
                'cnt': torch.zeros(1, dtype=torch.int64, device=self.device),
                'cm': torch.zeros((n_class, n_class), dtype=torch.int64, device=self.device) if n_class > 1 else None,
                'logits': [] if n_class == 2 else None,
                'labels': [] if n_class == 2 else None,
            }

        for loader_eval in loader_list_eval:
            for batch in loader_eval:
                ds_name = batch['ds_name'][0]
                labels = batch['label'].to(self.device)

                y_hat, y, logits, moe_loss, cls_feature = self._common_step(batch, self.train_task_list[0])
                if self.use_moe and (self.cur_eval_step % self.args.log.log_valid_step_interval == 0):
                    moe_stats = self._read_moe_stats_scalar()
                    log_moe_data = self._create_moe_log_data(moe_stats, is_train=False)
                    self._log_metrics(log_moe_data, prefix="moe_eval_batch", commit=False)

                n_class = int(self.get_ds_n_class(ds_name))
                if n_class > 1:
                    # Classification task
                    loss_task = self.ce_loss_fns[self.get_ds_idx(ds_name)](logits, labels.to(dtype=torch.int64))
                    label = labels.detach()
                    pred = torch.argmax(logits, dim=1).detach()
                    cm = self._calc_confusion_matrix(pred, label, n_class)
                else:
                    # Regression task
                    pred_reg = logits.squeeze(-1).to(dtype=torch.float32)
                    tgt_reg = labels.to(dtype=torch.float32).view_as(pred_reg)
                    loss_task = self.rmse_loss_fn(pred_reg, tgt_reg)
                    cm = None

                if self.args.ft.with_reconstruct:
                    loss_recon = self.rmse_loss_fn(y_hat, y)
                    loss = (loss_task * (1 - self.args.ft.lambda_recon) + loss_recon * self.args.ft.lambda_recon)
                else:
                    loss_recon = torch.tensor(0.0, dtype=torch.float32, device=self.device)
                    loss = loss_task

                if self.use_moe and self.enable_moe_balance:
                        moe_loss = moe_loss * self.moe_seq_aux_global_coef

                if n_class == 2:
                    # collect logits for auc-pr and auroc
                    logits_across, labels_across = self._gather_result(logits.detach(), labels.detach())
                    if get_is_master():
                        ds_metrics[ds_name]['logits'].append(logits_across.cpu())
                        ds_metrics[ds_name]['labels'].append(labels_across.cpu())

                if self.use_moe and self.enable_moe_balance:
                    loss_sum = torch.stack([loss, loss_task, loss_recon, moe_loss], dim=0) * labels.size(0)
                else:
                    loss_sum = torch.stack([loss, loss_task, loss_recon], dim=0) * labels.size(0)

                ds_metrics[ds_name]['cnt'] += labels.size(0)
                ds_metrics[ds_name]['loss_sum'] += loss_sum
                if cm is not None:
                    ds_metrics[ds_name]['cm'] += cm

                self.cur_eval_step += 1

        for ds_name in self.ds_dict.keys():
            torch.distributed.all_reduce(ds_metrics[ds_name]['loss_sum'], op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(ds_metrics[ds_name]['cnt'], op=torch.distributed.ReduceOp.SUM)
            if ds_metrics[ds_name]['cm'] is not None:
                torch.distributed.all_reduce(ds_metrics[ds_name]['cm'], op=torch.distributed.ReduceOp.SUM)

            ds_metrics[ds_name]['loss'] = ds_metrics[ds_name]['loss_sum'] / ds_metrics[ds_name]['cnt'].float()

        if get_is_master():
            for ds_name in self.ds_dict.keys():
                n_class = int(self.get_ds_n_class(ds_name))
                if n_class > 1:
                    ds_metrics[ds_name]['report'] = self._classification_report(
                        ds_metrics[ds_name]['cm'], self.get_ds_category(ds_name))

                # calculate auc-pr and auroc for binary classification
                if n_class == 2:
                    labels_all = torch.concat(ds_metrics[ds_name]['labels'], dim=0).numpy()
                    logits_all = torch.concat(ds_metrics[ds_name]['logits'], dim=0)
                    ds_metrics[ds_name].update({'logits': None, 'labels': None})
                    all_probs = softmax(logits_all, dim=1)[:, 1].numpy()
                    try:
                        auroc = roc_auc_score(labels_all, all_probs)
                        ds_metrics[ds_name].update({'auroc': auroc})
                    except ValueError as e:
                        logger.warning(f'Error calculating AUROC for {ds_name}: {e}')
                        ds_metrics[ds_name].update({'auroc': 0.0})

                    try:
                        auc_pr = average_precision_score(labels_all, all_probs)
                        ds_metrics[ds_name].update({'auc_pr': auc_pr})
                    except ValueError as e:
                        logger.warning(f'Error calculating AUC-PR for {ds_name}: {e}')
                        ds_metrics[ds_name].update({'auc_pr': 0.0})

            log_data = self._create_ft_eval_log_data(prefix, ds_metrics)
            if self.args.log.use_cloud:
                wandb_data = self._create_ft_wandb_log_data(log_data, prefix, ds_metrics)
                wandb.log(wandb_data)
            logger.info(format_console_log_dict(log_data, prefix=prefix))

        torch.distributed.barrier()

    def evaluate(self, loader_list_eval: list[DataLoader], **kwargs):
        self.eval_epoch(loader_list_eval, **kwargs)

    def _create_ft_wandb_log_data(self, log_data: dict, prefix: str, ds_metric: dict):
        # eval epoch metrics
        wandb_data = deepcopy(log_data)

        for ds_name in ds_metric.keys():
            if ds_metric[ds_name]['cm'] is None:
                continue
            matrix = ds_metric[ds_name]['cm'].cpu().numpy()
            df = pd.DataFrame(matrix, columns=self.get_ds_category(ds_name))
            confusion_table = wandb.Table(dataframe=df)

            wandb_data.update({f"{ds_name}/{prefix}/cm": confusion_table})

        if prefix == 'test':
            for ds_name in ds_metric.keys():
                if ds_metric[ds_name]['cm'] is None:
                    continue
                cm = ds_metric[ds_name]['cm'].cpu()
                wandb_data.update({f"{ds_name}/{prefix}/plot": wandb.Html(self._draw_html_confusion_matrix(
                    cm, self.get_ds_category(ds_name)))
                })

        return wandb_data

    def _create_ft_train_log_data(self, prefix, loss_all, step=0, grad_norm=0.0,):
        vals = loss_all.detach().cpu().tolist()
        loss = vals[0]
        loss_task = vals[1] if len(vals) > 1 else 0.0
        loss_recon = vals[2] if len(vals) > 2 else 0.0
        loss_moe = vals[3] if len(vals) > 3 else 0.0

        log_data = {
            f"{prefix}/step": step,
            f"{prefix}/epoch": self.epoch,
            f"{prefix}/loss": loss,
            f"{prefix}/loss_task": loss_task,
            f"{prefix}/loss_recon": loss_recon,
            f"{prefix}/loss_moe": loss_moe,
            f"{prefix}/grad_norm": grad_norm,
            f"{prefix}/gram": torch.cuda.memory_allocated(self.device) / 1e9,
        }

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

        # LoRA mode: show lora_lr; Non-LoRA mode: show encoder_lr if not frozen
        if self.args.ft.lora.use_lora and 'lora' in lrs:
            log_data.update({f"{prefix}/lora_lr": lrs['lora']})
        elif (not self._encoder_frozen) and 'encoder' in lrs:
            log_data.update({f"{prefix}/encoder_lr": lrs['encoder']})
        return log_data

    def _create_ft_eval_log_data(self, prefix, ds_metric: dict):
        log_data = {}
        for ds_name in ds_metric.keys():
            n_class = int(self.get_ds_n_class(ds_name))
            lrs = self._get_named_lrs()
            log_data.update({
                f"{ds_name}/{prefix}/epoch": self.epoch,
                f"{ds_name}/{prefix}/gram": torch.cuda.memory_allocated(self.device) / 1e9,
            })
            if 'head' in lrs:
                log_data.update({f"{ds_name}/{prefix}/header_lr": lrs['head']})

            use_fusion = self.args.model.classifier_args.use_fusion
            if use_fusion and 'fusion' in lrs:
                log_data.update({f"{ds_name}/{prefix}/fusion_lr": lrs['fusion']})

            # LoRA mode: show lora_lr; Non-LoRA mode: show encoder_lr if not frozen
            if self.args.ft.lora.use_lora and 'lora' in lrs:
                log_data.update({f"{ds_name}/{prefix}/lora_lr": lrs['lora']})
            elif (not self._encoder_frozen) and 'encoder' in lrs:
                log_data.update({f"{ds_name}/{prefix}/encoder_lr": lrs['encoder']})
            loss = ds_metric[ds_name]['loss'].detach().cpu().tolist()
            log_data.update({
                f"{ds_name}/{prefix}/loss": loss[0],
                f"{ds_name}/{prefix}/loss_task": loss[1],
                f"{ds_name}/{prefix}/loss_recon": loss[2],
            })
            if self.use_moe and self.enable_moe_balance and len(loss) > 3:
                log_data.update({f"{ds_name}/{prefix}/loss_moe": loss[3]})

            if n_class > 1:
                report = ds_metric[ds_name]['report']
                log_data.update({
                    f"{ds_name}/{prefix}/accuracy": report['accuracy'],
                    f"{ds_name}/{prefix}/cohen_kappa": report['cohen kappa'],
                    f"{ds_name}/{prefix}/f1": report['weighted avg']['f1-score'],
                    f"{ds_name}/{prefix}/pr": report['weighted avg']['precision'],
                    f"{ds_name}/{prefix}/recall": report['macro avg']['recall'],
                })

                if n_class == 2:
                    log_data.update({
                        f"{ds_name}/{prefix}/auroc": ds_metric[ds_name]['auroc'],
                        f"{ds_name}/{prefix}/auc_pr": ds_metric[ds_name]['auc_pr']
                    })

        return log_data

    def run(self):
        try:
            self._init_distributed_env()
            self._init_log()
            self._init_master_env()
            
            self.control.switch_to_finetune()
            self.control.reset_best()

            logger.info(f'--- Starting multitask finetune ---')
            self.apply_finetune_config()
            self.collect_dataset_info()

            loader_train, loader_list_valid, loader_list_test, sampler_train = self.load_dataset()
            self.build_loss_fns()

            self.build_model()

            # Initialize encoder freeze state (epoch=0) and build optimizer accordingly
            self._set_encoder_frozen(self._should_freeze_encoder())
            self.create_optimizer(self.model, loader_train)

            wandb_metrics = ["train/step", "moe/step"]
            for ds_name in self.ds_dict.keys():
                wandb_metrics.append(f"{ds_name}/eval/epoch")
                wandb_metrics.append(f"{ds_name}/test/epoch")
            self._init_wandb_env(wandb_metrics)

            for epoch in range(self.args.optim.epochs):
                # if epoch < 2:
                #     for param in self.model.module.encoder.parameters():
                #         param.requires_grad = False
                # elif 2 <= epoch < 6:
                #     for param in self.model.module.encoder.latent_transformer.parameters():
                #         param.requires_grad = True
                # else:
                #     for param in self.model.module.encoder.parameters():
                #         param.requires_grad = True

                torch.distributed.barrier()

                # Update freeze state at epoch boundary (may rebuild optimizer/scheduler)
                self._maybe_update_freeze_state()

                self.train_epoch(loader_train, sampler_train)
                self.evaluate(loader_list_valid, prefix='eval')
                self.evaluate(loader_list_test, prefix='test')
                if (epoch + 1) % self.args.log.ckpt_epoch_interval == 0:
                    self.save_checkpoint()

                self.epoch += 1

            self.save_checkpoint(is_milestone=True)

            logger.info(f'--- Ending multitask finetune  ---')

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
            self._finish_wandb_env()

            logger.info("Cleaning distributed environment")
            self._clean_distributed_env()
            logger.info("Finetune finished")
