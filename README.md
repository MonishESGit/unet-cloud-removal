# U-Net Cloud Removal (AllClear)

U-Net–based cloud removal for the [AllClear](https://allclear.cs.cornell.edu/) benchmark: input = Sentinel-2 TOA (cloudy) + Sentinel-1 SAR; output = cloud-free optical image.

## Repo contents (code only)

- **`config.yaml`** — Paths, dataset, model, training, wandb, evaluation
- **`src/`** — Config loader, AllClear dataset, U-Net model, training/eval utilities, metrics
- **`01_config_and_dataloader.ipynb`** — Build splits and dataloaders
- **`02_training.ipynb`** — Train with checkpoints, early stopping, W&B
- **`03_evaluation.ipynb`** — Evaluate and save reports/plots
- **`requirements.txt`** — Python dependencies
- **`README_NOTEBOOKS.md`** — Detailed notebook and Colab instructions
- **`CLOUD_REMOVAL_OVERVIEW.md`** — Problem, dataset, and model overview

## Data (not in repo)

Download separately:

1. **Metadata** — [AllClear](https://allclear.cs.cornell.edu/): `allclear_test_metadata.json`. Place in project root.
2. **Imagery** — AllClear test set or subset (e.g. `allclear_subset/` or `allclear_dataset/`) with structure:
   - `roi<ID>/2022_<M>/s2_toa/*.tif`
   - `roi<ID>/2022_<M>/s1/*.tif`

Set `paths.data_root` in `config.yaml` (or `DATA_ROOT` in the notebooks) to your data directory.

## Setup

```bash
pip install -r requirements.txt
```

Then run the notebooks in order: **01** → **02** → **03**. See **README_NOTEBOOKS.md** for Colab and config details.

## License

See AllClear dataset license for data; code in this repo is provided as-is.
