"""校验并汇总油画与胸片跨域测试的人工评分。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.evaluation.paired import COMPARISONS
from captioning.evaluation.viewer import build_domain_entries


VARIANTS = ("baseline_greedy", "attention_greedy", "baseline_nr3", "attention_nr3")
DIMENSIONS = ("fact", "coverage", "language")
DOMAINS = ("oil_painting", "chest_xray")


def summarize(rows: list[dict]) -> dict:
    ratings = {}
    comparisons = {}
    for variant in VARIANTS:
        ratings[variant] = {}
        for dimension in DIMENSIONS:
            values = [int(row[f"{variant}_{dimension}"]) for row in rows]
            counts = Counter(values)
            ratings[variant][dimension] = {
                "mean_ordinal": round(sum(values) / len(values), 6),
                "counts": {str(score): counts[score] for score in range(3)},
            }
    for name, first, second in COMPARISONS:
        comparisons[name] = {}
        for dimension in DIMENSIONS:
            differences = [int(row[f"{second}_{dimension}"]) - int(row[f"{first}_{dimension}"])
                           for row in rows]
            comparisons[name][dimension] = {
                "mean_ordinal_difference": round(sum(differences) / len(differences), 6),
                "second_higher": sum(value > 0 for value in differences),
                "same": sum(value == 0 for value in differences),
                "first_higher": sum(value < 0 for value in differences),
            }
    return {"n_images": len(rows), "ratings": ratings, "paired": comparisons,
            "notes_filled": sum(bool(row["notes"].strip()) for row in rows)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="汇总跨域测试人工评分")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=Path("outputs/viewer/domain_shift_review.csv"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    _, root = load_config(args.config)
    source = args.input.resolve()
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        rows = list(reader)
    required = {"path", "reference", "notes", "baseline_nr3", "attention_nr3",
                "baseline_greedy", "attention_greedy",
                *[f"{variant}_{dimension}" for variant in VARIANTS for dimension in DIMENSIONS]}
    if not required.issubset(columns):
        parser.error(f"CSV 缺少字段：{sorted(required - columns)}")
    expected = {entry["path"]: entry for entry in build_domain_entries(root, root / "outputs/viewer/domain_shift.html")}
    indexed = {row["path"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        parser.error("CSV 图片路径与跨域清单不一致或存在重复")
    for path, row in indexed.items():
        entry = expected[path]
        if row["reference"]:
            parser.error(f"跨域图片不应有伪参考：{path}")
        for variant in VARIANTS:
            if row[variant] != entry[variant if variant.endswith("nr3") else variant.removesuffix("_greedy")]:
                parser.error(f"预测文字与当前模型输出不一致：{path} / {variant}")
            for dimension in DIMENSIONS:
                if row[f"{variant}_{dimension}"] not in ("0", "1", "2"):
                    parser.error(f"评分缺失或超出 0/1/2：{path} / {variant} / {dimension}")
    same_text_mismatches = []
    for path, row in indexed.items():
        for model in ("baseline", "attention"):
            if row[f"{model}_greedy"] != row[f"{model}_nr3"]:
                continue
            for dimension in DIMENSIONS:
                first = row[f"{model}_greedy_{dimension}"]
                second = row[f"{model}_nr3_{dimension}"]
                if first != second:
                    same_text_mismatches.append({"path": path, "model": model,
                                                 "dimension": dimension, "greedy": first, "nr3": second})
    summary = {
        "source": str(source.relative_to(root)) if source.is_relative_to(root) else str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "scale": {"0": "差", "1": "部分", "2": "好"},
        "total_images": len(rows),
        "total_scores": len(rows) * len(VARIANTS) * len(DIMENSIONS),
        "domains": {domain: summarize([indexed[path] for path, entry in expected.items()
                                       if entry["split"] == domain]) for domain in DOMAINS},
        "same_text_rating_mismatches": same_text_mismatches,
    }
    output = (args.output or root / "outputs/metrics/domain_shift_review_summary.json").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已校验 {summary['total_images']} 张、{summary['total_scores']} 个评分；"
          f"相同文字评分冲突 {len(same_text_mismatches)} 处；汇总：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
