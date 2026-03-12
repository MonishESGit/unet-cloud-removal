"""AllClear dataset: load S2 TOA + S1 SAR as input, target = cloud-free S2."""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    rasterio = None
    Window = None


def _replace_prefix(path: str, old_prefix: str, new_prefix: str) -> str:
    if not path.startswith(old_prefix):
        return path
    return str(Path(new_prefix) / path[len(old_prefix) :].lstrip("/"))


def _read_tif(path: str) -> np.ndarray:
    """Read full TIF as (C, H, W)."""
    if rasterio is None:
        raise ImportError("rasterio is required. pip install rasterio")
    with rasterio.open(path) as src:
        data = src.read()  # (C, H, W)
    return data.astype(np.float32)


def _center_crop(arr: np.ndarray, size: int) -> np.ndarray:
    """Center crop to (size, size). If smaller, pad; if larger, crop."""
    c, h, w = arr.shape
    if h >= size and w >= size:
        y0 = (h - size) // 2
        x0 = (w - size) // 2
        return arr[:, y0 : y0 + size, x0 : x0 + size].copy()
    # Pad to at least (size, size)
    pad_h = max(0, size - h)
    pad_w = max(0, size - w)
    arr = np.pad(arr, ((0, 0), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)), mode="reflect")
    return arr[:, :size, :size].copy()


def _normalize(x: np.ndarray, percentile: bool = True) -> np.ndarray:
    """Normalize to roughly [0,1] per channel (clip by percentile or min/max)."""
    out = np.zeros_like(x, dtype=np.float32)
    for i in range(x.shape[0]):
        ch = x[i]
        if percentile:
            low, high = np.nanpercentile(ch, [2, 98])
            if high <= low:
                high = low + 1e-6
            out[i] = np.clip((ch - low) / (high - low), 0, 1)
        else:
            mn, mx = np.nanmin(ch), np.nanmax(ch)
            if mx <= mn:
                mx = mn + 1e-6
            out[i] = np.clip((ch - mn) / (mx - mn), 0, 1)
    return out


class AllClearDataset(Dataset):
    """
    AllClear: input = S2 TOA (cloudy) + S1 SAR; target = cloud-free S2.
    Paths in metadata are rewritten: metadata_path_prefix -> data_root.
    """

    def __init__(
        self,
        metadata: dict[str, Any],
        sample_keys: list[str],
        data_root: str,
        metadata_path_prefix: str,
        crop_size: int = 256,
        max_s2_dates: int = 5,
        max_s1_dates: int = 2,
        s2_bands: Optional[int] = None,
        s1_bands: Optional[int] = None,
        normalize: bool = True,
    ):
        self.metadata = metadata
        self.sample_keys = sample_keys
        self.data_root = Path(data_root)
        self.prefix = metadata_path_prefix
        self.crop_size = crop_size
        self.max_s2_dates = max_s2_dates
        self.max_s1_dates = max_s1_dates
        self.normalize = normalize
        self.s2_bands = s2_bands
        self.s1_bands = s1_bands
        self._s2_b = None
        self._s1_b = None

    def _local_path(self, raw_path: str) -> Path:
        return Path(_replace_prefix(raw_path, self.prefix, str(self.data_root)))

    def _read_stack(self, entries: list[list], max_dates: int, band_count: int, name: str) -> np.ndarray:
        """entries = [[ts, path], ...]. Returns (max_dates * band_count, H, W)."""
        list_arrs = []
        for (_, path) in entries[:max_dates]:
            lp = self._local_path(path)
            if not lp.exists():
                raise FileNotFoundError(f"Missing {name} file: {lp}")
            arr = _read_tif(str(lp))
            if band_count is not None and arr.shape[0] != band_count:
                arr = arr[:band_count]
            list_arrs.append(arr)
        if not list_arrs:
            raise ValueError(f"No {name} images for sample")
        # Stack: (n_dates, C, H, W) -> (n_dates*C, H, W)
        h, w = list_arrs[0].shape[1], list_arrs[0].shape[2]
        for a in list_arrs:
            if a.shape[1] != h or a.shape[2] != w:
                raise ValueError(f"Inconsistent spatial size in {name}")
        n = len(list_arrs)
        c = list_arrs[0].shape[0]
        out = np.zeros((max_dates * c, h, w), dtype=np.float32)
        out[: n * c] = np.concatenate(list_arrs, axis=0)
        # Pad remaining dates with zeros if n < max_dates
        return out

    def __len__(self) -> int:
        return len(self.sample_keys)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        key = self.sample_keys[idx]
        rec = self.metadata[key]
        target_entry = rec["target"][0]
        target_path = self._local_path(target_entry[1])
        if not target_path.exists():
            raise FileNotFoundError(f"Missing target: {target_path}")

        s2_arr = self._read_stack(rec["s2_toa"], self.max_s2_dates, self.s2_bands, "s2_toa")
        s1_arr = self._read_stack(rec["s1"], self.max_s1_dates, self.s1_bands, "s1")
        target_arr = _read_tif(str(target_path))
        if self.s2_bands is not None and target_arr.shape[0] != self.s2_bands:
            target_arr = target_arr[: self.s2_bands]

        # Align spatial size (assume same grid; take min size and center crop if needed)
        min_h = min(s2_arr.shape[1], s1_arr.shape[1], target_arr.shape[1])
        min_w = min(s2_arr.shape[2], s1_arr.shape[2], target_arr.shape[2])
        s2_arr = s2_arr[:, :min_h, :min_w]
        s1_arr = s1_arr[:, :min_h, :min_w]
        target_arr = target_arr[:, :min_h, :min_w]

        if self.normalize:
            s2_arr = _normalize(s2_arr)
            s1_arr = _normalize(s1_arr)
            target_arr = _normalize(target_arr)

        s2_arr = _center_crop(s2_arr, self.crop_size)
        s1_arr = _center_crop(s1_arr, self.crop_size)
        target_arr = _center_crop(target_arr, self.crop_size)

        input_arr = np.concatenate([s2_arr, s1_arr], axis=0)
        return (
            torch.from_numpy(input_arr),
            torch.from_numpy(target_arr),
            key,
        )

    def get_channel_counts(self) -> tuple[int, int]:
        """Return (in_channels, out_channels) from first sample. Use for model config."""
        inp, tgt, _ = self[0]
        return int(inp.shape[0]), int(tgt.shape[0])


def build_splits(
    metadata: dict[str, Any],
    data_root: str,
    metadata_path_prefix: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Split sample keys into train/val/test. Only include keys whose files exist under data_root."""
    data_root = Path(data_root)
    valid_keys = []
    for key in metadata.keys():
        rec = metadata[key]
        try:
            tpath = Path(_replace_prefix(rec["target"][0][1], metadata_path_prefix, str(data_root)))
            if not tpath.exists():
                continue
            if not rec["s2_toa"] or not rec["s1"]:
                continue
            s2_ok = Path(_replace_prefix(rec["s2_toa"][0][1], metadata_path_prefix, str(data_root))).exists()
            s1_ok = Path(_replace_prefix(rec["s1"][0][1], metadata_path_prefix, str(data_root))).exists()
            if s2_ok and s1_ok:
                valid_keys.append(key)
        except Exception:
            continue
    n = len(valid_keys)
    rng = np.random.default_rng(seed)
    rng.shuffle(valid_keys)
    a = int(n * train_ratio)
    b = int(n * (train_ratio + val_ratio))
    train_k = valid_keys[:a]
    val_k = valid_keys[a:b]
    test_k = valid_keys[b:]
    return train_k, val_k, test_k
