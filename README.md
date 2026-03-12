# U-Net Cloud Removal (AllClear)

U-Net–based cloud removal for the [AllClear](https://allclear.cs.cornell.edu/) benchmark: input = Sentinel-2 TOA (cloudy) + Sentinel-1 SAR; output = cloud-free optical image.

## Repo contents (code only)

- **`run_all.ipynb`** — **Single Colab notebook**: config → data → train → evaluate in one runtime. All logic is in `src/` (imported by the notebook).
- **`config.yaml`** — Paths, dataset, model, training, wandb, evaluation.
- **`src/`** — Helper code (no separate Colab files):
  - `config.py` — Load YAML config.
  - `dataset.py` — AllClear dataset and train/val/test splits.
  - `model.py` — U-Net with optional attention.
  - `train_utils.py` — Training loop, validation, checkpoints, early stopping.
  - `metrics.py` — PSNR, SSIM, MAE, RMSE.
  - `eval_utils.py` — Evaluation, reports, loss curves, comparison plots.
- **`requirements.txt`** — Python dependencies.
- **`README_NOTEBOOKS.md`** — Colab setup and config details.
- **`CLOUD_REMOVAL_OVERVIEW.md`** — Problem, dataset, and model overview.

## Data (not in repo)

Download separately:

1. **Metadata** — [AllClear](https://allclear.cs.cornell.edu/): `allclear_test_metadata.json`. Place in project root.
2. **Imagery** — AllClear test set or subset (e.g. `allclear_subset/`) with `roi<ID>/2022_<M>/s2_toa/*.tif` and `s1/*.tif`.

Set **`DATA_ROOT`** in the first cells of `run_all.ipynb` to your data directory (e.g. Colab: `Path("/content/drive/MyDrive/.../allclear_subset")`).

## Setup

```bash
pip install -r requirements.txt
```

Open **`run_all.ipynb`** in Colab (or locally), set `DATA_ROOT`, and run all cells. One notebook, one runtime; everything else is imported from `src/`. See **README_NOTEBOOKS.md** for config and output layout.

## License

See AllClear dataset license for data; code in this repo is provided as-is.
