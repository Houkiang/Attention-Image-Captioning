"""把经过原图核查的 API 拒绝图片补录进统一标注文件。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from captioning.annotation.batch import read_jsonl
from captioning.annotation.pilot import validate_annotation
from captioning.config import DEFAULT_CONFIG, load_config, project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="补录 API 持续拒绝的图片描述")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    source = args.input or root / "data" / "annotations" / "manual_fallback.jsonl"
    candidates = read_jsonl(source)
    manifest = {row["path"]: row for row in read_jsonl(project_path(root, config["dataset"]["manifest_path"]))}
    outputs = {split: project_path(root, config["annotation"][f"{split}_path"]) for split in ("train", "val")}
    existing = {split: read_jsonl(path) for split, path in outputs.items()}
    prompt_hash = hashlib.sha256(b"manual_fallback_v1").hexdigest()
    added = 0
    for candidate in candidates:
        path = candidate["path"]
        image = manifest.get(path)
        if image is None or image["status"] != "ok":
            parser.error(f"图片不在有效清单中：{path}")
        split = image["split"]
        rows = existing[split]
        if any(row.get("status") == "ok" and row["path"] == path for row in rows):
            print(f"已有有效描述，跳过：{path}")
            continue
        failures = [row for row in rows if row["path"] == path and row.get("status") == "error"]
        if not failures or not all("data_inspection_failed" in row.get("error", "") for row in failures):
            parser.error(f"缺少平台持续拒绝的记录，拒绝人工补录：{path}")
        annotation = validate_annotation(json.dumps(candidate["annotation"], ensure_ascii=False))
        record = {
            "status": "ok", "split": split, "image_id": image["image_id"],
            "path": path, "sha256": image["sha256"],
            "prompt_id": "manual_fallback", "prompt_sha256": prompt_hash,
            "model_requested": "manual", "annotation_source": "manual_visual_review",
            "fallback_reason": candidate["reason"], "annotation": annotation,
            "timestamp_unix": time.time(), "input_tokens": 0, "output_tokens": 0,
            "estimated_cost_cny": 0.0,
        }
        output = outputs[split]
        with output.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        rows.append(record)
        added += 1
        print(f"人工补录：{path}")
    print(f"新增人工补录 {added} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
