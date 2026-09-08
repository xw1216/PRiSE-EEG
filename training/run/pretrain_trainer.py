import os
import logging
import traceback

import torch
import datasets
import numpy as np
from torch import nn, Tensor, GradScaler
from torch.utils.data import DataLoader

from common.type import EncoderTaskType, PretrainTaskListType
from model.conf import FormerSetupArgs
from training.distributed.loader import DistributedGroupBatchSampler
from training.utils.phase_control import PhaseController
from training.utils.trainer import BaseTrainer
from training.utils.loss import RMSELoss


logger = logging.getLogger()


class PretrainTrainer(BaseTrainer):
    def __init__(self, args: FormerSetupArgs, control: PhaseController):
        super().__init__(args, control)
        self.train_task_list = []
        self.loss_scale = None
        self._init_pretrain_task()

        self.rmse_loss_fn = RMSELoss(reduction="mean")
        self.l1_loss_fn = nn.L1Loss(reduction="mean")
        self.loss_item_name: list[str] = ['all', 'rmse', 'l1']
        if self.use_moe:
            self.loss_item_name.append('moe_seq_aux')

        self.save_scaling_ckpt = self.args.log.save_scaling_ckpt

        # DeepSeek V3 style: sequence-wise auxiliary loss scaling
        self.moe_seq_aux_global_coef = self.args.optim.moe_seq_aux_global_coef

    def _init_pretrain_task(self):
        if self.args.optim.pretrain_task_list_type == PretrainTaskListType.ALL:
            self.train_task_list = [EncoderTaskType.GPT, EncoderTaskType.MAE_TP, EncoderTaskType.MAE_CH]
            self.loss_scale = torch.tensor(
                [self.args.optim.loss_scale_gpt, self.args.optim.loss_scale_mae_tp, self.args.optim.loss_scale_mae_ch],
                dtype=torch.float32,
            )
        elif self.args.optim.pretrain_task_list_type == PretrainTaskListType.GPT:
            self.train_task_list = [EncoderTaskType.GPT]
            self.loss_scale = torch.tensor(
                [self.args.optim.loss_scale_gpt],
                dtype=torch.float32,
            )
        elif self.args.optim.pretrain_task_list_type == PretrainTaskListType.MAE:
            self.train_task_list = [EncoderTaskType.MAE_TP, EncoderTaskType.MAE_CH]
            self.loss_scale = torch.tensor(
                [self.args.optim.loss_scale_mae_tp, self.args.optim.loss_scale_mae_ch],
                dtype=torch.float32,
            )
        else:
            raise ValueError('Unknown pretrain task list type')

        self.loss_scale = self.loss_scale / self.loss_scale.sum()

    def create_loader(self, split: datasets.NamedSplit):
        return super().create_loader(split)

    def create_optimizer(self, model: nn.Module, train_loader: DataLoader, **kwargs):
        n_steps = int(len(train_loader) * self.args.optim.epochs)
        n_warmup_steps = int(len(train_loader) * self.args.optim.warmup)

        # Separate parameters: disable weight decay for MoE router weights
        router_params = []
        other_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            # Match router weights in MoE layers
            if 'router.weight' in name:
                router_params.append(param)
                logger.info(f"MoE router parameter (no weight decay): {name}")
            else:
                other_params.append(param)
        
        param_groups = [
            {'params': other_params, 'weight_decay': self.args.optim.weight_decay},
            {'params': router_params, 'weight_decay': 0.0},
        ]
        
        logger.info(f"Optimizer: {len(other_params)} params with weight_decay={self.args.optim.weight_decay}, "
                   f"{len(router_params)} router params with weight_decay=0.0")

        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.args.optim.lr,
        )

        self.scaler = GradScaler(enabled=self.args.dist.use_amp)
        self.scheduler = self.create_default_scheduler(n_steps, n_warmup_steps)

        return

    def build_model(self, **kwargs):
        model = super().build_model(**kwargs)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"total parameters: {total_params}")

        self.loss_scale = self.loss_scale.to(device=self.device)
        if self.args.dist.debug:
            for name, param in model.named_parameters():
                print(f"{name} param scale: {param.abs().mean().item():.6f}")

        return model

    @staticmethod
    def calc_scaling_law_save_indices(loader: DataLoader):
        ckpt_scale_law_indices = np.logspace(start=0, stop=np.log10(len(loader)), num=10, base=10)

        ckpt_scale_law_indices = np.unique(np.round(ckpt_scale_law_indices).astype(int))
        ckpt_scale_law_indices = np.union1d(ckpt_scale_law_indices, [0, len(loader) - 1])

        logger.info(f'Ckpt for scaling law will be saved at step {ckpt_scale_law_indices.tolist()}')
        return ckpt_scale_law_indices

    def train_epoch(self, loader_train: DataLoader, sampler_train: DistributedGroupBatchSampler):
        self.model.train()
        sampler_train.set_epoch(self.epoch)

        if self.save_scaling_ckpt and self.epoch == 0:
            ckpt_step_indices = self.calc_scaling_law_save_indices(loader_train)
        else:
            ckpt_step_indices = self.calc_uniform_save_indices(loader_train)

        for step_in_epoch, batch in enumerate(loader_train):
            batch: dict
            rmse_items: list[Tensor] = []
            l1_items: list[Tensor] = []
            moe_items: list[Tensor] = []

            moe_stats: list[dict[str, float]] = []

            self.optimizer.zero_grad(set_to_none=True)

            for task_id, task in enumerate(self.train_task_list):
                y_hat, y, moe_aux = self._common_step(batch, task)

                rmse = self.rmse_loss_fn(y_hat, y)
                rmse_scaled = rmse * self.loss_scale[task_id]

                loss_i = rmse_scaled
                if not self.use_moe:
                    moe_aux = torch.zeros((), device=self.device, dtype=torch.float32)
                else:
                    # DeepSeek V3: moe_aux is computed inside the layer with seq_aux_loss
                    # Apply global coefficient for trainer-level scaling
                    moe_aux = moe_aux * self.moe_seq_aux_global_coef
                    moe_aux_scaled = moe_aux * self.loss_scale[task_id]
                    loss_i = rmse_scaled + moe_aux_scaled

                self.scaler.scale(loss_i).backward()

                # record items for monitor
                rmse_items.append(rmse.detach().clone())
                with torch.no_grad():
                    l1 = self.l1_loss_fn(y_hat.detach(), y.detach())
                    l1_items.append(l1.detach().clone())

                if self.use_moe:
                    moe_items.append(moe_aux.detach().clone())
                    # MoE monitoring buffers are updated during each forward, so we snapshot after each.
                    moe_stats.append(self._read_moe_stats_scalar())

            with torch.no_grad():
                self.debug_param_grads()

            # Gradient Clipping
            grad_norm = self._clip_grad_norm_()
            # Optimizer Step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # DeepSeek V3: Sync expert bias across DDP ranks after optimizer step
            # This is needed because broadcast_buffers=False, so we manually sync
            if self.use_moe:
                self._sync_moe_expert_bias()

            # Logging
            if self.cur_train_step % self.args.log.log_train_step_interval == 0:
                cur_batch_size = batch['data'].shape[0]
                log_loss_train, log_loss_train_parts = self.construct_log_losses(
                    rmse_items, l1_items, moe_items, cur_batch_size)

                if self.use_moe:
                    # Log averaged MoE stats over the N forwards in the current batch.
                    moe_stats_avg = self._aggregate_moe_stats(moe_stats)
                    log_moe_data = self._create_moe_log_data(moe_stats_avg, is_train=True)
                    self._log_metrics(log_moe_data, prefix="moe", commit=False)

                log_data = self._create_train_log_data(
                    loss_train=log_loss_train,
                    loss_train_parts=log_loss_train_parts,
                    grad_norm=grad_norm)
                self._log_metrics(log_data, prefix="train")

            # Save Checkpoint
            if self.save_scaling_ckpt and self.epoch == 0:
                if self.cur_train_step in ckpt_step_indices:
                    self.save_checkpoint()
            else:
                if step_in_epoch in ckpt_step_indices:
                    self.save_checkpoint()

            self.cur_train_step += 1
            self.scheduler.step()

    @torch.no_grad()
    def eval_epoch(self, loader_eval: DataLoader, **kwargs):
        n_task = len(self.train_task_list)
        n_losses = len(self.loss_item_name)
        promote_dtype = torch.float64

        n_local_epoch_samples = torch.tensor(0, dtype=torch.int64, device=self.device)
        loss_sum = torch.zeros(n_losses, dtype=promote_dtype, device=self.device)
        loss_parts_sum = torch.zeros((n_losses, n_task), dtype=promote_dtype, device=self.device)

        self.model.eval()
        for batch in loader_eval:
            rmse_items: list[Tensor] = []
            l1_items: list[Tensor] = []
            moe_items: list[Tensor] = []
            moe_stats: list[dict[str, float]] = []

            for task_id, task in enumerate(self.train_task_list):
                y_hat, y, moe_aux = self._common_step(batch, task)

                rmse = self.rmse_loss_fn(y_hat, y)
                l1 = self.l1_loss_fn(y_hat, y)

                # record items for monitor
                rmse_items.append(rmse)
                l1_items.append(l1)
                if self.use_moe:
                    # Apply same global coefficient as in training for consistent logging
                    moe_aux_scaled = moe_aux * self.moe_seq_aux_global_coef
                    moe_items.append(moe_aux_scaled)
                    moe_stats.append(self._read_moe_stats_scalar())

            cur_batch_size = batch['data'].shape[0]
            n_local_epoch_samples += cur_batch_size

            log_loss, log_loss_parts = self.construct_log_losses(
                rmse_items, l1_items, moe_items, cur_batch_size)
            loss_sum += log_loss * cur_batch_size
            loss_parts_sum += log_loss_parts * cur_batch_size

            # logging
            if self.cur_eval_step % self.args.log.log_valid_step_interval == 0:
                if self.use_moe:
                    moe_stats_avg = self._aggregate_moe_stats(moe_stats)
                    log_moe_data = self._create_moe_log_data(moe_stats_avg, is_train=False)
                    self._log_metrics(log_moe_data, prefix="moe_eval_batch", commit=False)

                log_data = self._create_eval_batch_log_data(log_loss, log_loss_parts)
                self._log_metrics(log_data, 'eval_batch')

            self.cur_eval_step += 1

        # Whole Eval Log Data Construction
        n_global_epoch_samples = self.reduce_sum_tensor(n_local_epoch_samples)
        loss_eval = self.reduce_sum_tensor(loss_sum) / n_global_epoch_samples
        loss_eval_parts = self.reduce_sum_tensor(loss_parts_sum) / n_global_epoch_samples

        return loss_eval, loss_eval_parts

    @torch.no_grad()
    def evaluate(self, loader_valid: DataLoader, **kwargs):
        loss_eval, loss_eval_parts = self.eval_epoch(loader_valid)

        log_data = self._create_eval_log_data(loss_eval, loss_eval_parts)
        self._log_metrics(log_data, prefix="eval")

        return loss_eval[0].cpu().item()

    def run(self):
        try:
            self._init_distributed_env()
            # self.debug_server_attach()

            self._init_log()
            self._init_master_env()

            logger.info(f'--- Starting Pretrain ---')

            _, sampler_train, loader_train = self.create_loader(datasets.Split.TRAIN)
            _, _, loader_valid = self.create_loader(datasets.Split.VALIDATION)

            self.build_model()
            self.create_optimizer(self.model, loader_train)
            self._init_wandb_env([
                "train/step",
                "eval/epoch",
                "eval_batch/step",
                "moe/step",
                "moe_eval_batch/step",
            ])

            for epoch in range(self.args.optim.epochs):
                self.train_epoch(loader_train, sampler_train)
                metric = self.evaluate(loader_valid)

                if metric < self.control.best_metric:
                    ckpt_path = self.save_checkpoint(is_best=True, metric=metric)
                    self.control.update_best(metric, ckpt_path)
                else:
                    if (epoch + 1) % self.args.log.ckpt_epoch_interval == 0:
                        self.save_checkpoint()

                self.epoch += 1
            
            logger.info(f'--- Ending Pretrain ---')
        except Exception:
            # Critical for DDP/SLURM debugging: without this, one-rank failures look like a hang.
            rank = getattr(self, "rank", -1)
            local_rank = getattr(self, "local_rank", -1)
            logger.error(
                "Training crashed (rank=%s, local_rank=%s, pid=%s). Full traceback follows.",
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
            logger.info("Training finished")

    # noinspection PyUnboundLocalVariable
    @torch.no_grad()
    def construct_log_losses(
            self,
            rmse_items: list[Tensor],
            l1_items: list[Tensor],
            moe_items: list[Tensor],
            cur_batch_size: int,
    ):
        rmse_vec = torch.stack(rmse_items, dim=0)
        rmse_loss = (rmse_vec * self.loss_scale).sum()
        l1_vec = torch.stack(l1_items, dim=0)
        l1_loss = (l1_vec * self.loss_scale).sum()

        total_vec = rmse_vec.clone()
        total_loss = rmse_loss.clone()
        if self.use_moe:
            moe_vec = torch.stack(moe_items, dim=0)
            moe_loss = (moe_vec * self.loss_scale).sum()
            total_vec = total_vec + moe_vec
            total_loss = total_loss + moe_loss

        # Synchronize
        local_n_sample = torch.tensor([cur_batch_size], dtype=torch.int64, device=self.device)
        global_n_sample = self.reduce_sum_tensor(local_n_sample)

        # all losses reduce, detach and move to cpu
        total_loss_all, total_vec_all, rmse_loss_all, rmse_vec_all, l1_loss_all, l1_vec_all = \
            self.all_reduce_losses(
                local_n_sample, global_n_sample,
                total_loss, total_vec, rmse_loss, rmse_vec, l1_loss, l1_vec)
        if self.use_moe:
            moe_loss_all, moe_vec_all = self.all_reduce_losses(
                local_n_sample, global_n_sample, moe_loss, moe_vec)

        log_loss = [total_loss_all, rmse_loss_all, l1_loss_all]
        log_loss_parts = [total_vec_all, rmse_vec_all, l1_vec_all]
        if self.use_moe:
            log_loss.append(moe_loss_all)
            log_loss_parts.append(moe_vec_all)

        log_loss = torch.stack(log_loss)
        log_loss_parts = torch.stack(log_loss_parts)

        return log_loss, log_loss_parts

    @torch.no_grad()
    def _create_train_log_data(
            self,
            loss_train: Tensor,
            loss_train_parts: Tensor,
            grad_norm: float,
    ):
        log_data = {
            "train/step": self.cur_train_step,
            "train/epoch": self.epoch,
            "train/lr": self.scheduler.get_last_lr()[0],
            "train/grad_norm": grad_norm,
            "train/gram": (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0,
        }
        log_data = self._update_loss_to_log_data(log_data, "train", loss_train, loss_train_parts)
        return log_data

    # MoE monitoring helpers are implemented in BaseTrainer for reuse.

    def _create_eval_batch_log_data(self, loss_batch, loss_parts_batch):
        log_data = {
            "eval_batch/step": self.cur_eval_step,
            "eval_batch/epoch": self.epoch,
        }
        log_data = self._update_loss_to_log_data(
            log_data, 'eval_batch', loss_batch, loss_parts_batch)
        return log_data

    def _create_eval_log_data(self, loss_eval, loss_eval_parts):
        log_data = {
            "eval/epoch": self.epoch,
            "eval/lr": self.scheduler.get_last_lr()[0],
            "eval/gram": torch.cuda.memory_allocated(self.device) / 1e9
        }
        log_data = self._update_loss_to_log_data(
            log_data, "eval", loss_eval, loss_eval_parts)

        return log_data

    @torch.no_grad()
    def _update_loss_to_log_data(
            self, log_data: dict, prefix: str,
            loss: Tensor, loss_parts: Tensor
    ):
        log_loss = loss.cpu()
        log_loss_parts = loss_parts.cpu()
        for i, name in enumerate(self.loss_item_name):
            log_data.update({f"{prefix}/{name}_loss": log_loss[i].item()})
            for j, task in enumerate(self.train_task_list):
                log_data.update({f"{prefix}/{name}_loss_{task.name.lower()}": log_loss_parts[i][j].item()})

        return log_data