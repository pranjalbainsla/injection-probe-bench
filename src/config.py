"""Load the project's single config file."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path=DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
