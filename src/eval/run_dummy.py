"""Run the eval harness end to end on made-up scores for all three methods.

    python -m src.eval.run_dummy

The numbers are meaningless. This only checks that the plumbing works.
"""
import argparse

import numpy as np
import pandas as pd

from src.config import REPO_ROOT, load_config
from src.eval.harness import evaluate
from src.eval.results import write_results

# method -> (seconds, extra_tokens, extra_forward_passes), all invented.
DUMMY_COSTS = {
    "probe": (0.0001, 0, 0),
    "reasoning_judge": (8.0, 250, 250),
    "prompt_guard_2": (0.05, 0, 3),
}


def dummy_table(rng, tasks, n_pairs, costs) -> pd.DataFrame:
    n = 2 * n_pairs * len(tasks)
    label = np.tile([0, 1], n // 2)
    seconds, tokens, passes = costs
    # pd.DataFrame builds a table from a dict of {column_name: values}.
    # A single number (like `seconds`) is repeated down the whole column.
    return pd.DataFrame({
        "task": np.repeat(tasks, 2 * n_pairs),
        "label": label,
        "score": rng.normal(loc=2.0 * label),  # injected scores sit higher
        "seconds": seconds,
        "extra_tokens": tokens,
        "extra_forward_passes": passes,
    })


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=REPO_ROOT / config["paths"]["results"])
    args = parser.parse_args()

    rng = np.random.default_rng(config["seeds"]["dummy"])
    tasks = config["data"]["tasks"]
    metrics = {}
    for method, costs in DUMMY_COSTS.items():
        val = dummy_table(rng, tasks, 300, costs)
        test = dummy_table(rng, tasks, 300, costs)
        metrics[method] = m = evaluate(val, test, config["eval"]["target_fpr"])
        print(
            f"{method:16s} AUROC {m['test']['auroc']:.3f}   "
            f"recall {m['test']['recall']:.3f}   test FPR {m['test']['fpr']:.4f}   "
            f"sec/example {m['cost_per_example']['seconds']:g}"
        )
    print("wrote", write_results("dummy", config, metrics, args.out_dir))


if __name__ == "__main__":
    main()
