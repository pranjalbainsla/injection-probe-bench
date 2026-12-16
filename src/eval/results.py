"""Write config, git commit and metrics for a run into one JSON file."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.config import REPO_ROOT


def git_state() -> dict:
    def git(*args):
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
        )
        return out.stdout.strip() if out.returncode == 0 else None

    status = git("status", "--porcelain")
    return {
        # None if the repo has no commits yet.
        "commit": git("rev-parse", "--verify", "HEAD"),
        # True means the code that ran may differ from that commit.
        "dirty": bool(status) if status is not None else None,
    }


def write_results(name: str, config: dict, metrics: dict, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    stem = f"{name}_{now.strftime('%Y%m%d-%H%M%S')}"
    path, i = out_dir / f"{stem}.json", 2
    while path.exists():  # two runs in the same second: don't overwrite
        path, i = out_dir / f"{stem}_{i}.json", i + 1
    record = {
        "name": name,
        "time": now.isoformat(),
        "git": git_state(),
        "config": config,
        "metrics": metrics,
    }
    path.write_text(json.dumps(record, indent=2, allow_nan=False))
    return path
