"""Load and validate configuration from YAML."""
from pathlib import Path
from typing import Any, Optional

import yaml


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """Load config from YAML file. Returns nested dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg if cfg is not None else {}


def get_path(cfg: dict, key: str, base: Optional[Path] = None) -> Path:
    """Get a path from config paths section, optionally resolve relative to base."""
    paths = cfg.get("paths", {})
    p = paths.get(key, key)
    path = Path(p)
    if base is not None and not path.is_absolute():
        path = base / path
    return path


def resolve_paths(cfg: dict, base_dir: Optional[Path] = None) -> dict:
    """Resolve all paths in config relative to base_dir (e.g. project root)."""
    base = base_dir or Path.cwd()
    out = dict(cfg)
    if "paths" not in out:
        return out
    for k, v in out["paths"].items():
        if isinstance(v, str) and not v.endswith(".json") and not v.endswith(".yaml"):
            out["paths"][k] = str(base / v) if not Path(v).is_absolute() else v
    return out
