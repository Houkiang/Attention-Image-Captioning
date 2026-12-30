"""扫描图片、建立清单并检查损坏文件与跨划分重复。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from captioning.config import DEFAULT_CONFIG, load_config, project_path


EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in EXTENSIONS),
        key=lambda path: path.relative_to(directory).as_posix().lower(),
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path, split: str, root: Path) -> dict:
    record = {
        "split": split,
        "image_id": path.stem,
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
    }
    try:
        with Image.open(path) as image:
            record.update(width=image.width, height=image.height, format=image.format, mode=image.mode)
            image.verify()
        # verify() 检查文件结构；重新打开并解码像素才能发现部分截断文件。
        with Image.open(path) as image:
            image.load()
        record["sha256"] = sha256_file(path)
        record["status"] = "ok"
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def audit(config: dict, root: Path) -> tuple[list[dict], dict]:
    dataset = config["dataset"]
    records: list[dict] = []
    counts: dict[str, int] = {}
    missing: list[str] = []
    for split, key in (("train", "train_dir"), ("val", "val_dir")):
        directory = project_path(root, dataset[key])
        if not directory.is_dir():
            missing.append(directory.as_posix())
            counts[split] = 0
            continue
        files = image_files(directory)
        counts[split] = len(files)
        records.extend(inspect_image(path, split, root) for path in files)

    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["status"] == "ok":
            groups[record["sha256"]].append(record)

    duplicates = [
        {"sha256": digest, "paths": [entry["path"] for entry in entries],
         "splits": sorted({entry["split"] for entry in entries})}
        for digest, entries in groups.items() if len(entries) > 1
    ]
    cross_split = [group for group in duplicates if len(group["splits"]) > 1]
    expected = {split: dataset.get(f"expected_{split}_count") for split in ("train", "val")}
    mismatches = {split: {"expected": target, "actual": counts[split]}
                  for split, target in expected.items() if target is not None and target != counts[split]}
    invalid = [{"path": record["path"], "error": record["error"]}
               for record in records if record["status"] == "error"]
    summary = {
        "counts": counts,
        "total": len(records),
        "expected_count_mismatches": mismatches,
        "missing_directories": missing,
        "invalid_images": invalid,
        "duplicate_groups": duplicates,
        "cross_split_duplicate_groups": cross_split,
    }
    return records, summary


def write_results(records: list[dict], summary: dict, manifest: Path, summary_path: Path) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="扫描 Train/Val 图片并生成数据清单")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--strict", action="store_true", help="发现缺失、数量不符、损坏或跨划分重复时返回错误码")
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    records, summary = audit(config, root)
    dataset = config["dataset"]
    manifest = project_path(root, dataset["manifest_path"])
    summary_path = project_path(root, dataset["summary_path"])
    write_results(records, summary, manifest, summary_path)
    brief = {
        "manifest": str(manifest),
        "summary": str(summary_path),
        "counts": summary["counts"],
        "total": summary["total"],
        "invalid_count": len(summary["invalid_images"]),
        "duplicate_group_count": len(summary["duplicate_groups"]),
        "cross_split_duplicate_group_count": len(summary["cross_split_duplicate_groups"]),
        "expected_count_mismatches": summary["expected_count_mismatches"],
        "missing_directories": summary["missing_directories"],
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    errors = (summary["missing_directories"] or summary["expected_count_mismatches"]
              or summary["invalid_images"] or summary["cross_split_duplicate_groups"])
    return 1 if args.strict and errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
