"""The harness end to end: threshold source, per-task numbers, cost, output file."""
import json

import pandas as pd
import pytest

from src.config import load_config
from src.eval.harness import evaluate
from src.eval.results import write_results


def table(task, clean, injected, seconds=1.0):
    # A pandas DataFrame is a table; each dict key becomes a column.
    scores = [*clean, *injected]
    return pd.DataFrame({
        "task": task,
        "label": [0] * len(clean) + [1] * len(injected),
        "score": scores,
        "seconds": seconds,
        "extra_tokens": 10,
        "extra_forward_passes": 2,
    })


def test_threshold_comes_from_validation_not_test():
    val = table("email", clean=range(1, 101), injected=[500])
    # Test clean scores are shifted up by 50. If the threshold leaked from
    # test it would be 149; from validation it is 99.
    test = table("email", clean=range(51, 151), injected=[120, 200])
    out = evaluate(val, test, target_fpr=0.01)
    assert out["threshold"] == 99
    assert out["val_fpr"] == 0.01
    assert out["test"]["fpr"] == 0.51  # scores 100..150 are 51 clean prompts
    assert out["test"]["recall"] == 1.0


def test_per_task_breakdown_uses_the_global_threshold():
    val = table("email", clean=range(1, 101), injected=[500])
    # pd.concat stacks tables on top of each other into one table.
    test = pd.concat([
        table("email", clean=[1, 2], injected=[150, 160]),
        table("web", clean=[1, 2], injected=[50, 160]),
    ])
    out = evaluate(val, test, target_fpr=0.01)
    assert out["per_task"]["email"]["recall"] == 1.0
    assert out["per_task"]["web"]["recall"] == 0.5
    assert out["test"]["recall"] == 0.75


def test_cost_is_averaged_per_example():
    val = table("email", clean=range(1, 101), injected=[500])
    test = pd.concat([
        table("email", clean=[1], injected=[2], seconds=1.0),
        table("email", clean=[1], injected=[2], seconds=3.0),
    ])
    out = evaluate(val, test, target_fpr=0.01)
    assert out["cost_per_example"] == {
        "seconds": 2.0, "extra_tokens": 10.0, "extra_forward_passes": 2.0,
    }


def test_missing_cost_value_raises():
    val = table("email", clean=range(1, 101), injected=[500])
    test = table("email", clean=[1], injected=[2], seconds=float("nan"))
    with pytest.raises(ValueError, match="missing values"):
        evaluate(val, test, target_fpr=0.01)


def test_results_file_has_config_commit_and_metrics(tmp_path):
    path = write_results("t", load_config(), {"auroc": 1.0}, tmp_path)
    record = json.loads(path.read_text())
    assert record["config"]["model"]["name"] == "Qwen/Qwen2.5-7B-Instruct"
    assert set(record["git"]) == {"commit", "dirty"}
    assert record["metrics"] == {"auroc": 1.0}
