"""核对批量标注的覆盖率、版本一致性和估算费用。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from captioning.annotation.batch import read_jsonl
from captioning.config import DEFAULT_CONFIG, load_config, project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="核对 Train/Val 标注完整性")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--strict", action="store_true", help="标注缺失或异常时返回非零状态码")
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    manifest = read_jsonl(project_path(root, config["dataset"]["manifest_path"]))
    result = {"splits": {}, "estimated_cost_cny": 0.0}
    problems = False
    for split in ("train", "val"):
        expected = {row["path"]: row for row in manifest if row["split"] == split and row["status"] == "ok"}
        records = read_jsonl(project_path(root, config["annotation"][f"{split}_path"]))
        successes = {}
        for row in records:
            if row.get("status") == "ok":
                successes[row["path"]] = row
        missing = sorted(set(expected) - set(successes))
        extra = sorted(set(successes) - set(expected))
        hash_mismatch = sorted(path for path in set(expected) & set(successes)
                               if expected[path]["sha256"] != successes[path]["sha256"])
        manual_rows = [row for row in successes.values() if row.get("annotation_source") == "manual_visual_review"]
        version_pairs = Counter((row["prompt_sha256"], row["model_requested"]) for row in successes.values()
                                if row.get("annotation_source") != "manual_visual_review")
        duplicate_captions = Counter(row["annotation"]["caption_zh"] for row in successes.values())
        repeated_captions = [caption for caption, count in duplicate_captions.items() if count > 1]
        costs = sum(row.get("estimated_cost_cny", 0) for row in records)
        info = {
            "expected_images": len(expected), "successful_images": len(successes),
            "missing_count": len(missing), "missing_examples": missing[:20],
            "extra_count": len(extra), "extra_examples": extra[:20],
            "hash_mismatch_count": len(hash_mismatch), "hash_mismatch_examples": hash_mismatch[:20],
            "error_attempts": sum(row.get("status") == "error" for row in records),
            "reused_images": sum("reused_from" in row for row in successes.values()),
            "manual_fallback_images": len(manual_rows),
            "manual_fallback_paths": sorted(row["path"] for row in manual_rows),
            "prompt_model_versions": [{"prompt_sha256": prompt_hash, "model": model, "count": count}
                                      for (prompt_hash, model), count in version_pairs.items()],
            "repeated_caption_count": len(repeated_captions),
            "repeated_caption_examples": repeated_captions[:10],
            "estimated_cost_cny": round(costs, 6),
        }
        result["splits"][split] = info
        result["estimated_cost_cny"] += costs
        if missing or extra or hash_mismatch or len(version_pairs) > 1:
            problems = True
        print(f"{split}: {len(successes)}/{len(expected)} 张成功，失败尝试 {info['error_attempts']} 次，"
              f"复用 {info['reused_images']} 张，估算费用 ¥{costs:.4f}")
    result["estimated_cost_cny"] = round(result["estimated_cost_cny"], 6)
    output = root / "outputs" / "metrics" / "annotation_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"详情：{output}")
    return 1 if args.strict and problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
