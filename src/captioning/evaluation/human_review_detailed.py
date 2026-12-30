"""汇总四组预测的独立人工评分，并与逐图自动指标对齐。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.evaluation.paired import COMPARISONS, VARIANTS, load_groups, paired_comparison


DIMENSIONS = ("fact", "coverage", "language")
METRICS = (("bertscore_f1", "bertscore_val_per_image.jsonl", "f1"),
           ("chinese_clip_cosine", "chinese_clip_val_per_image.jsonl", "cosine"))


def metric_rows(path: Path, field: str) -> dict[tuple[str, str], float]:
    return {(row["path"], row["variant"]): float(row[field])
            for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def correlation(human: list[int], metric: list[float]) -> float | None:
    if len(human) < 3 or len(set(human)) < 2 or len(set(metric)) < 2:
        return None
    return round(float(np.corrcoef(human, metric)[0, 1]), 6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="分析四组输出分别评分的 CSV")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-only", action="store_true", help="仅分析固定随机 Val 样本")
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    source = args.input.resolve()
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        rows = list(reader)
    names = [name for name, _ in VARIANTS]
    required = {"path", "reference", *[f"{name}_{dim}" for name in names for dim in DIMENSIONS],
                *names}
    if not required.issubset(columns):
        parser.error(f"缺少新版评分字段：{sorted(required - columns)}")
    if args.sample_only and "review_sample" not in columns:
        parser.error("--sample-only 需要 review_sample 列")
    paths, groups = load_groups(root / "outputs" / "predictions", config["dataset"]["expected_val_count"])
    predictions = {name: {row["path"]: row for row in group} for name, group in groups.items()}
    indexed = {}
    for row in rows:
        path = row["path"]
        if path in indexed:
            parser.error(f"CSV 图片路径重复：{path}")
        indexed[path] = row
        values = [row[f"{name}_{dim}"] for name in names for dim in DIMENSIONS]
        if any(value not in ("", "0", "1", "2") for value in values):
            parser.error(f"存在非法评分：{path}")
        if not any(values):
            continue
        if path not in predictions[names[0]]:
            parser.error(f"已评分图片不属于 Val：{path}")
        if row["reference"] != predictions[names[0]][path]["reference"]:
            parser.error(f"参考描述不一致：{path}")
        for name in names:
            if row[name] != predictions[name][path]["prediction"]:
                parser.error(f"{name} 预测不一致：{path}")
    scored = {path: indexed[path] for path in paths if path in indexed and any(
        indexed[path][f"{name}_{dim}"] for name in names for dim in DIMENSIONS)}
    random_scored = sum(row.get("review_sample") == "1" for row in scored.values())
    if args.sample_only:
        scored = {path: row for path, row in scored.items() if row["review_sample"] == "1"}
    metrics_dir = root / "outputs" / "metrics"
    metrics = {name: metric_rows(metrics_dir / filename, field) for name, filename, field in METRICS}
    result = {
        "source": str(source.relative_to(root)) if source.is_relative_to(root) else str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "exported_rows": len(rows),
        "scored_val_images": len(scored),
        "random_sample_scored_images": random_scored,
        "sample_only": args.sample_only,
        "scope": "four variants rated separately; legacy combined ratings excluded",
        "scale": {"0": "差", "1": "部分", "2": "好"},
        "dimensions": {},
    }
    same_text_mismatches = []
    for path, row in scored.items():
        for model in ("baseline", "attention"):
            greedy, nr3 = f"{model}_greedy", f"{model}_nr3"
            if row[greedy] != row[nr3]:
                continue
            for dim in DIMENSIONS:
                first, second = row[f"{greedy}_{dim}"], row[f"{nr3}_{dim}"]
                if first != "" and second != "" and first != second:
                    same_text_mismatches.append({"path": path, "model": model,
                                                 "dimension": dim, "greedy": first, "nr3": second})
    result["same_text_rating_mismatches"] = same_text_mismatches
    for dim in DIMENSIONS:
        section = {"variants": {}, "paired": {}}
        for name in names:
            subset = [(path, int(row[f"{name}_{dim}"])) for path, row in scored.items()
                      if row[f"{name}_{dim}"] != ""]
            values = [value for _, value in subset]
            associations = {}
            for metric_name, lookup in metrics.items():
                metric_values = [lookup[(path, name)] for path, _ in subset]
                associations[metric_name] = {"pearson_descriptive": correlation(values, metric_values),
                                             "n": len(values)}
            section["variants"][name] = {
                "n": len(values), "counts": {str(i): Counter(values)[i] for i in range(3)},
                "mean_ordinal": round(float(np.mean(values)), 6) if values else None,
                "metric_association": associations,
            }
        for comparison, first, second in COMPARISONS:
            common = [(path, int(row[f"{first}_{dim}"]), int(row[f"{second}_{dim}"]))
                      for path, row in scored.items()
                      if row[f"{first}_{dim}"] != "" and row[f"{second}_{dim}"] != ""]
            if not common:
                section["paired"][comparison] = {"n": 0}
                continue
            left = np.array([entry[1] for entry in common])
            right = np.array([entry[2] for entry in common])
            pair = {"n": len(common),
                    **paired_comparison(left, right, config["project"]["seed"], 5000, "ordinal")}
            preference = right - left
            for metric_name, lookup in metrics.items():
                metric_difference = np.array([lookup[(path, second)] - lookup[(path, first)]
                                              for path, _, _ in common])
                pair[f"{metric_name}_preference_agreement"] = {
                    "matched": int(np.count_nonzero((preference * metric_difference) > 0)),
                    "human_non_tied": int(np.count_nonzero(preference)),
                }
            section["paired"][comparison] = pair
        result["dimensions"][dim] = section
    output = (args.output or metrics_dir / "human_review_detailed_val_summary.json").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已评分 Val 图片：{len(scored)}；汇总：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
