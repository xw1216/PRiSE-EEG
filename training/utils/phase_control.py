import logging
from typing import Optional

from common.conf import BaseSetupArgs
from common.type import TrainStage

logger = logging.getLogger()


class PhaseController:
    def __init__(self, args: BaseSetupArgs):
        self.args = args
        self.stage = args.stage  # See Enum TrainStage
        self.best_metric = float('inf')
        self.best_ckpt_path: Optional[str] = None
        self.best_pretrain_path: Optional[str] = None

    def should_pretrain(self):
        return self.stage in [TrainStage.PRETRAIN, TrainStage.ALL]

    def should_finetune(self):
        return self.stage in [TrainStage.FINETUNE, TrainStage.ALL]

    def update_best(self, metric: float, ckpt_path: str):
        self.best_metric = metric
        self.best_ckpt_path = ckpt_path
        logger.info(f"New best model at {ckpt_path} with metric {metric:.6f}")

    def switch_to_finetune(self):
        self.best_pretrain_path =  self.best_ckpt_path

    def reset_best(self):
        self.best_metric = float('inf')
        self.best_ckpt_path = None
