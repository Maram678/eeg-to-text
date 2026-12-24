"""Configuration, seeding and small file helpers."""

import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def _merge(base, override):
    """Return `base` updated with `override`, merging nested dictionaries key by key."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path):
    """Read a YAML configuration file.

    A file may name another file in the same folder under the key `base`; its values are loaded
    first and then overridden, so the BART configurations only list what differs from the default.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    base_name = config.pop("base", None)
    if base_name is not None:
        config = _merge(load_config(path.parent / base_name), config)
    return config


def set_seed(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """Use a GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path, payload):
    """Write a dictionary as indented JSON, creating the parent folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def load_json(path):
    """Read a JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)
