# PRiSE-EEG

PRiSE is an **EEG Foundation Model** research with an end-to-end workflow.

Key features:
- Config-first workflow (YAML + CLI overrides)
- Traceable run artifacts (logs, checkpoints, exported configs)
- Scalable execution (single node, `torchrun`, and Slurm)

## Quick Start

### 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 2) Configure project paths (required)

This project **does not auto-detect data/log paths**. Before running preprocessing/training/visualization, you must set paths in `common/path.py`.

Fill in the following fields in `common/path.py`:

- `PLATFORM`: e.g. `local`
- `RUN_ROOT`: training outputs (logs, checkpoints, wandb, etc.)
- `LOG_ROOT`: preprocessing logs
- `CONF_ROOT`: root directory for YAML config files
- `DATABASE_RAW_ROOT`: raw datasets
- `DATABASE_PROC_ROOT`: processed datasets (Arrow cache)
- `DATABASE_CACHE_ROOT`: middle cache (can be `s3://...`)

Example (local filesystem):

```python
# common/path.py
PLATFORM = 'local'

RUN_ROOT = '/abs/path/to/PRiSE_runs'
LOG_ROOT = '/abs/path/to/PRiSE_logs'
CONF_ROOT = '/abs/path/to/PRiSE_confs'

DATABASE_RAW_ROOT = '/abs/path/to/eeg_raw'
DATABASE_PROC_ROOT = '/abs/path/to/eeg_proc'
DATABASE_CACHE_ROOT = '/abs/path/to/eeg_cache'
```

If the middle cache uses S3 (`DATABASE_CACHE_ROOT` starts with `s3://`), preprocessing will load an S3 config from:

```
${CONF_ROOT}/s3/s3_local.yaml     (when PLATFORM == 'local')
${CONF_ROOT}/s3/s3_remote.yaml   (otherwise)
```

### 3) Run preprocessing

Preprocessing entrypoint: `preproc.py`.

```bash
python preproc.py conf_file=preproc.yaml
```

A minimal `preproc.yaml` example:

```yaml
fs: 256

# choose datasets by name; configs are resolved by each dataset builder
pretrain_datasets:
  - hbn

# map: dataset_name -> config_name
finetune_datasets:
  tuab: finetune

clean_middle_cache: false
clean_shared_info: false
num_preproc_arrow_writers: 4
num_preproc_mid_workers: 6
```

Outputs (high level):
- processed data under `DATABASE_PROC_ROOT/`
- middle cache under `DATABASE_CACHE_ROOT/` (local or S3)
- preprocessing logs under `LOG_ROOT/`

### 4) Run training / finetuning

Training entrypoint: `main.py`.

```bash
python main.py conf_file=train.yaml stage=pretrain
# or
python main.py conf_file=train.yaml stage=finetune
```

By default, training will create a run directory under `RUN_ROOT` (or `log.run_dir` if set) and export the resolved config (for reproducibility).

## Configuration System (YAML + CLI)

### Config classes

Runtime configs are validated by Pydantic config classes:
- Training config schema: `model/conf.py`
- Preprocess config schema: `common/conf.py`
- Visualization config schema: `plot/utils/conf.py`

### `conf_file` resolution

Both `main.py` and `preproc.py` accept `conf_file=...`. The path is resolved by `common/path.get_conf_file_path`:

- Absolute path: used directly
- Relative path with subdirectory (contains `/`): resolved under `CONF_ROOT`
- File name only: resolved as `${CONF_ROOT}/${name}`

Suggested config organization:

```text
${CONF_ROOT}/
  train/
    base.yaml
    debug.yaml
  preproc/
    preproc.yaml
  vis/
    tsne.yaml
```

### Precedence rules

Configuration is merged in this order:

1) Code defaults (from the Pydantic schema)
2) YAML config file (`conf_file`)
3) CLI overrides (`python main.py optim.lr=3e-4 dist.seed=123 ...`)

## Visualization

Visualization entrypoint: `visualize.py`.

```bash
python visualize.py t_sne train.yaml vis/tsne.yaml
python visualize.py grad_cam train.yaml vis/grad_cam.yaml
python visualize.py integrated_gradients train.yaml vis/ig.yaml
```

A minimal visualization config (`vis/tsne.yaml`):

```yaml
ckpt_path: /abs/path/to/checkpoint.pt
output_dir: /abs/path/to/output_dir
seed: 42

split: test
datasets:
  tuab: finetune

num_batch: 500
perplexity: 30
use_pca: false
```

## Repository Layout

```text
common/        shared utilities, config schemas, and path routing
data/          dataset definitions + preprocessing builders
model/         model implementations
training/      trainers, distributed setup, and run utilities
plot/          visualization utilities (t-SNE, Grad-CAM, IG)
analysis/      analysis scripts
main.py        training/finetune entrypoint
preproc.py     preprocessing entrypoint
visualize.py   visualization entrypoint
```

## Notes for Academic Usage

- Reproducibility: the resolved training config is exported to the run log directory as `config.yaml`.
- Config hygiene: prefer committing your YAML configs (under `CONF_ROOT`) and overriding only small changes via CLI.
- Paths are explicit by design: you must set `common/path.py` to match your lab/cluster storage layout.
