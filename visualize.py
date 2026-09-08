import sys
import logging
from pathlib import Path
from omegaconf import OmegaConf

from common.log import setup_log
from common.path import get_conf_file_path
from common.utils import setup_yaml, set_seed
from model.conf import FormerSetupArgs
from plot.utils.conf import load_vis_conf_dict
from plot.visualizer import FormerVisualizer


logger = logging.getLogger()


def load_model_config(config_path: str) -> FormerSetupArgs:
    """Load Former model config for visualization (baseline models are excluded)."""
    config_path = get_conf_file_path(config_path)
    file_cfg = OmegaConf.load(config_path)

    model_type = str(file_cfg.get('model_type', ''))
    if 'former' not in model_type:
        raise ValueError("Only Former model configs are supported in this open-source build.")

    code_cfg = OmegaConf.create(FormerSetupArgs().model_dump())
    cfg = OmegaConf.merge(code_cfg, file_cfg)
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    cfg = FormerSetupArgs.model_validate(cfg)
    logger.info('change batch_size forcefully to 1')
    cfg.data.batch_size = 1
    logger.info('change mode to finetune forcefully for former')
    cfg.model.is_finetune = True
    return cfg


def main():
    """Main visualization function."""
    if len(sys.argv) != 4:
        print("Usage: python visualize.py <vis_type> <model_config> <vis_config>")
        print("  vis_type: 't_sne', 'grad_cam', or 'integrated_gradients'")
        print("  model_config: path to Former model configuration file")
        print("  vis_config: path to visualization configuration file")
        print("")
        sys.exit(1)
    
    vis_type = sys.argv[1]
    model_config_path = sys.argv[2]
    vis_config_path = sys.argv[3]
    
    # Setup logging
    setup_log()
    setup_yaml()


    logger.info(f"Starting {vis_type} visualization")
    logger.info(f"Model config: {model_config_path}")
    logger.info(f"Visualization config: {vis_config_path}")

    if not Path(vis_config_path).exists():
        raise FileNotFoundError(f"Visualization config file not found: {vis_config_path}")

    # Load model configuration
    model_config = load_model_config(model_config_path)
    logger.info(f"Loaded {type(model_config).__name__} configuration")

    # Import and run appropriate visualizer
    if vis_type == 't_sne':
        vis_config = load_vis_conf_dict(vis_config_path, vis_type)
        model_config.model.t_sne = True
    elif vis_type == 'grad_cam':
        vis_config = load_vis_conf_dict(vis_config_path, vis_type)
        model_config.model.grad_cam = True
        model_config.model.grad_cam_target = vis_config.grad_cam_target
    elif vis_type == 'integrated_gradients':
        vis_config = load_vis_conf_dict(vis_config_path, vis_type)
    else:
        raise ValueError(f"Unsupported visualization type: {vis_type}. Use 't_sne', 'grad_cam', or 'integrated_gradients'")

    logger.info(f'visualization config {vis_config}')
    logger.info(f'target model config {model_config}')

    model_config.dist.seed = vis_config.seed

    set_seed(vis_config.seed, deterministic=False)
    visualizer = FormerVisualizer(model_config, vis_config)
    visualizer.run()

    logger.info(f"{vis_type} visualization completed successfully")



if __name__ == "__main__":
    main() 