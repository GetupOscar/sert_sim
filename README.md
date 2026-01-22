# SeRT Simulation (TCOM/TWC-style)

This project reproduces the core simulation pipeline for "SeRT: Semantic-aware Reliable Token Communication" with CIFAR-10 debug and ImageNet-100 main experiments. The pipeline is fully reproducible: token caches, model checkpoints, calibration artifacts, results tables, and all figures are saved under `runs/<exp_name>/`.

## Quick start (CIFAR-10)

1) Install deps:

```bash
pip install -r requirements.txt
```

2) Run end-to-end (CIFAR-10):

```bash
python scripts/00_setup_check.py
python scripts/01_cache_tokens.py --config configs/cifar10.yaml
python scripts/02_train_task.py --config configs/cifar10.yaml
python scripts/03_train_completion.py --config configs/cifar10.yaml
python scripts/04_compute_utility_maps.py --config configs/cifar10.yaml
python scripts/05_calibrate_profiles_and_tau.py --config configs/cifar10.yaml
python scripts/06_eval_all.py --config configs/cifar10.yaml
python scripts/07_plot_paper_figs.py --run_dir runs/<exp_name>/
```

Optional: train a simplified DeepJSCC baseline and point `model.deepjscc.pretrained_path` to the checkpoint:

```bash
python scripts/02_train_deepjscc.py --config configs/cifar10.yaml
```

Then set `model.deepjscc.pretrained_path: runs/<exp_name>/artifacts/checkpoints/deepjscc.pt` in your config to enable the baseline.

Each script creates or reuses `runs/<exp_name>/` from the config and appends logs to `logs.txt`.

## ImageNet-100

To switch to ImageNet-100, edit `configs/imagenet100.yaml` and set `data_root` to your ImageNet-100 folder. Expected ImageFolder structure:

```
<DATA_ROOT>/
  train/
    class_a/xxx.jpg
    class_b/yyy.jpg
  val/
    class_a/zzz.jpg
    class_b/www.jpg
```

Then rerun the same scripts with `--config configs/imagenet100.yaml`.

## Config overrides

All scripts support `--override key=value` to change config fields on the fly, e.g.:

```bash
python scripts/06_eval_all.py --config configs/cifar10.yaml \
  --override exp_name=my_run snr_grid=[0,5,10] N_grid=[128,256]
```

## Outputs

Each experiment run saves:

- `runs/<exp_name>/configs.yaml` (snapshot)
- `runs/<exp_name>/results.csv` (long table)
- `runs/<exp_name>/figs/*.pdf` and `*.png`
- `runs/<exp_name>/artifacts/` (token cache, checkpoints, utility maps, grouping, UEP profiles, tau)
- `runs/<exp_name>/logs.txt`

## Notes

- The tokenizer defaults to a VQ-VAE fallback for CIFAR-10 if no pretrained tokenizer is supplied.
- The deepjscc baseline will run only if a pretrained JSCC model is provided; otherwise it is skipped and logged.
