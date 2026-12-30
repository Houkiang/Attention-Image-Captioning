"""把提示词试验记录整理成可人工评分的 CSV 和运行摘要。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

from captioning.config import DEFAULT_CONFIG, load_config, project_path


REVIEW_FIELDS = (
    "image_id", "image_path", "prompt_id", "prompt_sha256", "model", "caption_zh", "objects",
    "actions", "attributes", "relations", "scene", "visible_text",
    "uncertain_details", "accuracy_1to5", "coverage_1to5",
    "relations_1to5", "fluency_1to5", "hallucination_count", "notes",
)
SCORE_FIELDS = ("accuracy_1to5", "coverage_1to5", "relations_1to5",
                "fluency_1to5", "hallucination_count", "notes")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出中文标注提示词人工评审表")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    source = args.input or project_path(root, config["annotation"]["pilot_path"])
    output = args.output or root / "outputs" / "metrics" / "prompt_review.csv"
    records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    successful = [record for record in records if record.get("status") == "ok"]
    output.parent.mkdir(parents=True, exist_ok=True)
    previous_scores = {}
    if output.exists():
        with output.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                identity = (row["image_id"], row["prompt_id"], row.get("prompt_sha256", ""), row["model"])
                previous_scores[identity] = {field: row.get(field, "") for field in SCORE_FIELDS}
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for record in sorted(successful, key=lambda row: (row["image_id"], row["prompt_id"])):
            annotation = record["annotation"]
            row = {
                "image_id": record["image_id"], "image_path": record["path"],
                "prompt_id": record["prompt_id"], "prompt_sha256": record["prompt_sha256"],
                "model": record["model_requested"],
                "caption_zh": annotation["caption_zh"], "scene": annotation["scene"],
            }
            row.update({field: "；".join(annotation[field]) for field in
                        ("objects", "actions", "attributes", "relations", "visible_text", "uncertain_details")})
            identity = (str(row["image_id"]), row["prompt_id"], row["prompt_sha256"], row["model"])
            row.update(previous_scores.get(identity, {}))
            writer.writerow(row)

    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["prompt_id"]].append(record)
    summary = {
        "source": str(source),
        "review_csv": str(output),
        "unique_images": len({record["sha256"] for record in successful}),
        "total_attempts": len(records),
        "total_successes": len(successful),
        "estimated_cost_cny": round(sum(record.get("estimated_cost_cny", 0) for record in records), 6),
        "by_prompt": {},
        "by_prompt_model": {},
    }
    for prompt_id, items in sorted(groups.items()):
        ok = [record for record in items if record.get("status") == "ok"]
        summary["by_prompt"][prompt_id] = {
            "attempts": len(items), "successes": len(ok),
            "estimated_cost_cny": round(sum(record.get("estimated_cost_cny", 0) for record in items), 6),
            "mean_caption_chars": round(sum(len(record["annotation"]["caption_zh"]) for record in ok) / len(ok), 1) if ok else 0,
        }
    model_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        model_groups[(record["prompt_id"], record["model_requested"])].append(record)
    for (prompt_id, model), items in sorted(model_groups.items()):
        ok = [record for record in items if record.get("status") == "ok"]
        summary["by_prompt_model"][f"{prompt_id} | {model}"] = {
            "attempts": len(items), "successes": len(ok),
            "estimated_cost_cny": round(sum(record.get("estimated_cost_cny", 0) for record in items), 6),
            "mean_caption_chars": round(sum(len(record["annotation"]["caption_zh"]) for record in ok) / len(ok), 1) if ok else 0,
        }
    summary_path = output.with_name("prompt_review_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已导出 {len(successful)} 条成功结果：{output}")
    print(f"摘要：{summary_path}；累计估算费用 ¥{summary['estimated_cost_cny']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
