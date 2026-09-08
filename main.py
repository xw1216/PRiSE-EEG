from omegaconf import OmegaConf, DictConfig

from common.path import get_conf_file_path
from common.type import TrainStage
from common.utils import setup_yaml
from model.conf import FormerSetupArgs
from training.run.finetune_multitask_trainer import FinetuneMultiTaskTrainer
from training.run.finetune_trainer import FinetuneTrainer
from training.utils.phase_control import PhaseController
from training.run.pretrain_trainer import PretrainTrainer


def main(args: FormerSetupArgs):
    controller = PhaseController(args)

    if controller.should_pretrain():
        conf.stage = TrainStage.PRETRAIN
        trainer = PretrainTrainer(args, controller)
        trainer.run()

    if controller.should_finetune():
        conf.stage = TrainStage.FINETUNE
        if conf.ft.multitask_mode:
            trainer = FinetuneMultiTaskTrainer(args, controller)
        else:
            trainer = FinetuneTrainer(args, controller)
        trainer.run()


if __name__ == '__main__':
    # cli args
    # stage = [pretrain | finetune | eval | all]
    # conf_file = [abs path | rel path | file name]
    setup_yaml()

    cli_args: DictConfig = OmegaConf.from_cli()
    code_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    if 'conf_file' in cli_args.keys():
        file_cfg = OmegaConf.load(get_conf_file_path(cli_args.conf_file))
    else:
        file_cfg = OmegaConf.create({})

    cfg = OmegaConf.merge(code_cfg, file_cfg, cli_args)
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    conf = FormerSetupArgs.model_validate(cfg)

    main(conf)

