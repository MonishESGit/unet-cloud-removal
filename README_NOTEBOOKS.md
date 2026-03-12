# AllClear Cloud Removal — Single Notebook (Colab)

One notebook (**`run_all.ipynb`**) runs in a single Colab runtime. All logic is in **`src/`** and imported by the notebook (no multiple Colab files).

## Setup in Colab

1. Upload the repo (or clone) so that the project root contains:
   - `run_all.ipynb`
   - `config.yaml`
   - `src/` (all Python modules)
   - `allclear_test_metadata.json` (download from AllClear)
   - Your data folder (e.g. `allclear_subset/`) with `roiXXX/YYYY_M/s2_toa/*.tif` and `s1/*.tif`

2. In **`run_all.ipynb`**, set **`DATA_ROOT`** in the “Paths and config” cell, e.g.:
   - Local: `ROOT / "allclear_subset"`
   - Colab + Drive: `Path("/content/drive/MyDrive/Cloud Removal/allclear_subset")`

3. Run the first cell to install deps (once):
   ```bash
   !pip install -q rasterio pyyaml wandb torch torchvision
   ```

4. Run all cells in order. They do: config → splits → dataloaders → logging → model → training → validation metrics → evaluation → loss curves and comparison plots.

## Notebook sections (all in one file)

1. **Imports** — From `src`: config, dataset, model, train_utils, metrics, eval_utils.
2. **Paths and config** — Load config, metadata, build train/val/test splits.
3. **Datasets and dataloaders** — Create datasets, detect channels, update config, create loaders.
4. **Logging and output dirs** — Create `output/`, `checkpoints/`, `logs/`, set up file + console logging.
5. **Model, optimizer, W&B** — Build U-Net, criterion, optimizer, scheduler, early stopping, wandb.init.
6. **Training loop** — Train/validate, checkpoint, best model, early stop, save loss_history.json.
7. **Validation metrics** — Load best model, compute val PSNR/SSIM, log to wandb.
8. **Evaluation** — Run on test and val, save evaluation_report.txt, metrics_test.json, metrics_val.json.
9. **Plots** — Training loss curves, comparison_truth_pred_diff.png, comparison_band*.png.

## Config (`config.yaml`)

- **paths**: `data_root`, `output_dir`, `checkpoint_dir`, `best_model_path`, `log_dir`
- **dataset**: `crop_size`, `max_s2_dates`, `max_s1_dates`, splits, `metadata_path_prefix`
- **model**: `features`, `use_attention`, `dropout` (in/out channels set from data in notebook)
- **training**: `batch_size`, `epochs`, `learning_rate`, `early_stopping_patience`, `save_every_n_epochs`, `gradient_clip_norm`
- **wandb**: `project`, `entity`, `log_interval`
- **evaluation**: `num_visualization_samples`, `plot_dpi`

## Output directory layout

All written under **`output/`**:

```
output/
  config_resolved.yaml   (if you save it; notebook keeps cfg in memory)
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
