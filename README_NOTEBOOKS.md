# AllClear Cloud Removal — Notebooks (Google Colab)

## Setup in Colab

1. Upload your project folder (or clone) and ensure:
   - `allclear_subset/` (or your dataset root) contains `roiXXX/YYYY_M/s2_toa/*.tif` and `s1/*.tif`
   - `allclear_test_metadata.json` is in the project root
   - `config.yaml` is in the project root

2. Install dependencies (first cell in each notebook or run once):
   ```bash
   !pip install rasterio pyyaml wandb
   ```

3. Set `DATA_ROOT` in each notebook to your dataset path, e.g.:
   - Local: `ROOT / "allclear_subset"`
   - Drive: `Path("/content/drive/MyDrive/Cloud Removal/allclear_subset")`

## Notebook order

1. **01_config_and_dataloader.ipynb** — Load config, build train/val/test splits, create datasets and dataloaders. Writes `output/config_resolved.yaml` with channel counts.

2. **02_training.ipynb** — Train U-Net with:
   - Checkpoints every N epochs and `last.pt`
   - Best model saved to `output/best_model.pt`
   - Early stopping
   - W&B: train/val loss (and optionally val PSNR/SSIM)
   - Logging to `output/logs/train.log`
   - Saves `output/loss_history.json` for plotting in 03

3. **03_evaluation.ipynb** — Load best model, run on test and val:
   - Writes `output/evaluation_report.txt`, `output/metrics_test.json`, `output/metrics_val.json`
   - Plots `output/training_loss_curves.png` (if loss_history.json exists)
   - Plots `output/comparison_truth_pred_diff.png` and `output/comparison_band*.png` (truth vs predicted vs diff)

## Config (`config.yaml`)

- **paths**: `data_root`, `metadata_json`, `output_dir`, `checkpoint_dir`, `best_model_path`, `log_dir`
- **dataset**: `crop_size`, `max_s2_dates`, `max_s1_dates`, `s2_bands`, `s1_bands`, split ratios, `metadata_path_prefix`
- **model**: `features`, `use_attention`, `dropout`, `normalization` (in_channels/out_channels set from data in 01)
- **training**: `batch_size`, `epochs`, `learning_rate`, `early_stopping_patience`, `save_every_n_epochs`, `gradient_clip_norm`
- **wandb**: `project`, `entity`, `name`, `log_interval`
- **evaluation**: `num_visualization_samples`, `plot_dpi`

## Output directory layout

```
output/
  config_resolved.yaml
  best_model.pt
  loss_history.json
  evaluation_report.txt
  metrics_test.json
  metrics_val.json
  training_loss_curves.png
  comparison_truth_pred_diff.png
  comparison_band0.png, comparison_band2.png, ...
  checkpoints/
    last.pt
    epoch_5.pt, epoch_10.pt, ...
  logs/
    train.log
```
