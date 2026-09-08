import logging

import datasets
import torch
from torch import autocast, Tensor
from torch.utils.data import DataLoader

from common.type import EncoderTaskType
from model.conf import FormerSetupArgs
from model.model import FormerMixedFinetune
from plot.utils.base_visualizer import BaseVisualizer
from training.distributed.loader import create_finetune_single_loader

logger = logging.getLogger()


class FormerVisualizer(BaseVisualizer):
    def __init__(self, model_config: FormerSetupArgs, vis_args):
        super().__init__(model_config, vis_args)
        self.is_mixed_finetune = model_config.ft.multitask_mode

        # Mixed-head mode requires a dataset-to-class-count map.
        if self.is_mixed_finetune:
            self.ds_dict_for_model = {
                ds_name: ds_info['n_class']
                for ds_name, ds_info in self.ds_dict.items()
            }

    def build_model(self):
        logger.info(f"Building {self.vis_args.model_type} model for visualization")

        ds_dict_for_model = self.ds_dict_for_model if self.is_mixed_finetune else {
            ds_name: ds_info['n_class'] for ds_name, ds_info in self.ds_dict.items()
        }
        self.model = FormerMixedFinetune(
            cfg=self.cfg.model,
            ds_dict=ds_dict_for_model
        )
        
        self.model.eval()

        if self.vis_args.ckpt_path:
            self.load_checkpoint()
        
        self.model = self.model.to(self.device)
        return self.model

    def create_dataloader(self, ds_name, ds_config) -> DataLoader:
        if self.vis_args.split == 'train':
            split = datasets.Split.TRAIN
        elif self.vis_args.split == 'valid':
            split = datasets.Split.VALIDATION
        elif self.vis_args.split == 'test':
            split = datasets.Split.TEST
        else:
            raise ValueError(f"Unsupported split: {self.vis_args.split}")

        # Use the Former loader helper.
        dataset, sampler, loader, weight = create_finetune_single_loader(
            self.cfg, ds_name, ds_config, self.world_size, self.rank, split
        )
        return loader

    def extract_model_t_sne_features(self, ds_name: str) -> Tensor:
        """Extract features from the Former model."""
        if self.is_mixed_finetune and ds_name not in self.model.classifier.keys():
            raise ValueError(f"Unsupported dataset: {ds_name}")

        if self.model.last_cls_feature is None:
            raise ValueError("No cls_feature found. Run a forward pass before extracting features.")

        return self.model.last_cls_feature.clone().detach().cpu()

    def find_target_layer(self):
        model = self.get_model_from_ddp()
        return model.encoder

    def forward_step(self, batch):
        x = batch['data'].to(self.device, dtype=torch.float32)
        chs = batch['chs'].to(self.device)
        montage = batch['montage'][0]

        with autocast(device_type='cuda', enabled=True, dtype=torch.bfloat16):
            _, _, logits, _, _ = self.model(x=x, chs=chs, task_type=EncoderTaskType.CLS, montage=montage)
        return logits
