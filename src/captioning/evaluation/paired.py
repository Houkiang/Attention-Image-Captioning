"""四组 Val 预测的对齐和逐图配对比较。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


VARIANTS = (
    ("baseline_greedy", "baseline_val.jsonl"),
    ("attention_greedy", "attention_val.jsonl"),
    ("baseline_nr3", "baseline_val_nr3.jsonl"),
    ("attention_nr3", "attention_val_nr3.jsonl"),
)

COMPARISONS = (
    ("attention_vs_baseline_greedy", "baseline_greedy", "attention_greedy"),
    ("attention_vs_baseline_nr3", "baseline_nr3", "attention_nr3"),
    ("baseline_nr3_vs_greedy", "baseline_greedy", "baseline_nr3"),
    ("attention_nr3_vs_greedy", "attention_greedy", "attention_nr3"),
)


def load_groups(prediction_dir: Path, expected_count: int) -> tuple[list[str], dict[str, list[dict]]]:
    groups = {}
    paths = None
    references = None
    for name, filename in VARIANTS:
        source = prediction_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f"缺少预测文件：{source}")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != expected_count:
            raise ValueError(f"{source} 有 {len(rows)} 条，预期 {expected_count} 条")
        indexed = {row["path"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{source} 存在重复图片路径")
        if any(not row["prediction"].strip() or not row["reference"].strip() for row in rows):
            raise ValueError(f"{source} 存在空预测或空参考")
        if paths is None:
            paths = list(indexed)
            references = {path: indexed[path]["reference"] for path in paths}
        elif set(indexed) != set(paths):
            raise ValueError(f"{source} 与其他预测文件的图片集合不一致")
        elif any(indexed[path]["reference"] != references[path] for path in paths):
            raise ValueError(f"{source} 与其他预测文件的参考描述不一致")
        groups[name] = [indexed[path] for path in paths]
    assert paths is not None
    return paths, groups


def paired_comparison(first: np.ndarray, second: np.ndarray, seed: int,
                      bootstrap_samples: int, score_name: str = "f1") -> dict[str, float | int | list[float]]:
    """返回 second - first 的逐图配对均值差与百分位置信区间。"""
    difference = second - first
    rng = np.random.default_rng(seed)
    sampled_indices = rng.integers(0, len(difference), size=(bootstrap_samples, len(difference)))
    sampled_means = difference[sampled_indices].mean(axis=1)
    return {
        f"mean_{score_name}_difference": round(float(difference.mean()), 6),
        "bootstrap_95_ci": [round(float(value), 6) for value in np.quantile(sampled_means, [0.025, 0.975])],
        "second_higher_images": int(np.count_nonzero(difference > 0)),
        "first_higher_images": int(np.count_nonzero(difference < 0)),
        "tied_images": int(np.count_nonzero(difference == 0)),
    }
