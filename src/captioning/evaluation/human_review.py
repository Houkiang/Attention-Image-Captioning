"""汇总比较器导出的 Val 人工评分，并与重复约束预测对齐。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.evaluation.paired import load_groups, paired_comparison


RATINGS = {"有误": 0, "部分正确": 1, "正确": 2}


def read_scores(path: Path, field: str) -> dict[tuple[str, str], float]:
    return {(row["path"], row["variant"]): float(row[field])
            for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="汇总比较器中的 Val 人工评分")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    source = args.input.resolve()
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"path", "reference", "baseline_nr3", "attention_nr3", "baseline_rating", "attention_rating", "notes"}
    if not rows or not required.issubset(rows[0]):
        parser.error(f"CSV 缺少字段：{sorted(required - set(rows[0] if rows else {}))}")
    rated = [row for row in rows if row["baseline_rating"] or row["attention_rating"]]
    if not rated:
        parser.error("没有已评分图片")
    if any(row["baseline_rating"] not in RATINGS or row["attention_rating"] not in RATINGS for row in rated):
        parser.error("存在未完成的模型评分或未知等级")
    if len({row["path"] for row in rated}) != len(rated):
        parser.error("已评分图片存在重复路径")
    _, groups = load_groups(root / "outputs" / "predictions", config["dataset"]["expected_val_count"])
    predictions = {name: {row["path"]: row for row in group} for name, group in groups.items()}
    for row in rated:
        path = row["path"]
        if path not in predictions["baseline_nr3"]:
            parser.error(f"已评分图片不属于 Val：{path}")
        if (row["reference"] != predictions["baseline_nr3"][path]["reference"]
                or row["baseline_nr3"] != predictions["baseline_nr3"][path]["prediction"]
                or row["attention_nr3"] != predictions["attention_nr3"][path]["prediction"]):
            parser.error(f"CSV 内容与当前预测文件不一致：{path}")

    baseline = np.array([RATINGS[row["baseline_rating"]] for row in rated])
    attention = np.array([RATINGS[row["attention_rating"]] for row in rated])
    difference = attention - baseline
    summary = {
        "source": str(source.relative_to(root)) if source.is_relative_to(root) else str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "exported_rows": len(rows),
        "reviewed_val_images": len(rated),
        "rating_target": "mainly_no_repeat_trigram; user_assessed_both_decodings_together",
        "rating_scale": {"有误": 0, "部分正确": 1, "基本正确（CSV 值：正确）": 2},
        "notes_filled": sum(bool(row["notes"].strip()) for row in rated),
        "ratings": {
            model: {level: counts[level] for level in RATINGS}
            for model, counts in (("baseline", Counter(row["baseline_rating"] for row in rated)),
                                  ("attention", Counter(row["attention_rating"] for row in rated)))
        },
        "paired": {
            "attention_higher": int(np.count_nonzero(difference > 0)),
            "same_grade": int(np.count_nonzero(difference == 0)),
            "baseline_higher": int(np.count_nonzero(difference < 0)),
            "mean_ordinal_baseline": round(float(baseline.mean()), 6),
            "mean_ordinal_attention": round(float(attention.mean()), 6),
            **paired_comparison(baseline, attention, config["project"]["seed"], 5000, "ordinal"),
        },
        "reviewed_paths": [row["path"] for row in rated],
        "metric_association_nr3": {},
    }
    metrics_dir = root / "outputs" / "metrics"
    for name, filename, field in (("bertscore_f1", "bertscore_val_per_image.jsonl", "f1"),
                                  ("chinese_clip_cosine", "chinese_clip_val_per_image.jsonl", "cosine")):
        scores = read_scores(metrics_dir / filename, field)
        humans = []
        automatic = []
        preference_matches = 0
        for row in rated:
            values = []
            for model in ("baseline", "attention"):
                humans.append(RATINGS[row[f"{model}_rating"]])
                value = scores[(row["path"], f"{model}_nr3")]
                automatic.append(value)
                values.append(value)
            human_difference = RATINGS[row["attention_rating"]] - RATINGS[row["baseline_rating"]]
            if human_difference:
                preference_matches += int((values[1] - values[0]) * human_difference > 0)
        summary["metric_association_nr3"][name] = {
            "pearson_with_ordinal_ratings": round(float(np.corrcoef(humans, automatic)[0, 1]), 6),
            "preference_matches": preference_matches,
            "non_tied_human_preferences": int(np.count_nonzero(difference)),
            "mean_baseline": round(float(np.mean(automatic[::2])), 6),
            "mean_attention": round(float(np.mean(automatic[1::2])), 6),
        }
    output = (args.output or metrics_dir / "human_review_val_summary.json").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("reviewed_val_images", "ratings", "paired", "metric_association_nr3")},
                     ensure_ascii=False, indent=2))
    print(f"汇总：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
