"""从全量标注中抽取固定图片，导出可人工核查的 CSV。"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from captioning.annotation.batch import read_jsonl
from captioning.config import DEFAULT_CONFIG, load_config, project_path


FIELDS = ("split", "image_id", "image_path", "prompt_id", "prompt_sha256", "model",
          "caption_zh", "objects", "actions", "attributes", "relations", "scene",
          "visible_text", "uncertain_details", "accuracy_1to5", "coverage_1to5",
          "relations_1to5", "fluency_1to5", "hallucination_count", "notes")
SCORES = ("accuracy_1to5", "coverage_1to5", "relations_1to5", "fluency_1to5",
          "hallucination_count", "notes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出全量标注质量抽查表")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-count", type=int, default=40)
    parser.add_argument("--val-count", type=int, default=10)
    args = parser.parse_args(argv)
    if args.train_count < 0 or args.val_count < 0:
        parser.error("抽样数量不能为负")
    config, root = load_config(args.config)
    output = root / "outputs" / "metrics" / "annotation_quality_review.csv"
    existing = {}
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                identity = (row["image_path"], row["prompt_sha256"], row["model"])
                existing[identity] = {field: row.get(field, "") for field in SCORES}
    rng = random.Random(config["project"]["seed"])
    selected = []
    for split, count in (("train", args.train_count), ("val", args.val_count)):
        records = read_jsonl(project_path(root, config["annotation"][f"{split}_path"]))
        by_hash = {}
        for record in records:
            if record.get("status") == "ok":
                by_hash.setdefault(record["sha256"], record)
        candidates = list(by_hash.values())
        if len(candidates) < count:
            parser.error(f"{split} 仅有 {len(candidates)} 张有效独立图片，无法抽取 {count} 张")
        manual = [record for record in candidates if record.get("annotation_source") == "manual_visual_review"]
        if len(manual) > count:
            parser.error(f"{split} 人工补录 {len(manual)} 张，超过抽样名额 {count}")
        remaining = [record for record in candidates if record.get("annotation_source") != "manual_visual_review"]
        rng.shuffle(remaining)
        selected.extend(manual + remaining[:count - len(manual)])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for record in selected:
            annotation = record["annotation"]
            row = {"split": record["split"], "image_id": record["image_id"],
                   "image_path": record["path"], "prompt_id": record["prompt_id"],
                   "prompt_sha256": record["prompt_sha256"], "model": record["model_requested"],
                   "caption_zh": annotation["caption_zh"], "scene": annotation["scene"]}
            row.update({field: "；".join(annotation[field]) for field in
                        ("objects", "actions", "attributes", "relations", "visible_text", "uncertain_details")})
            identity = (row["image_path"], row["prompt_sha256"], row["model"])
            row.update(existing.get(identity, {}))
            writer.writerow(row)
    print(f"已抽取 {args.train_count} 张 Train、{args.val_count} 张 Val：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
