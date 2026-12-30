"""生成离线可打开的原图、参考标注和模型预测比较器。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import webbrowser

from captioning.config import DEFAULT_CONFIG, load_config


VARIANTS = (
    ("baseline", "baseline", ""),
    ("attention", "attention", ""),
    ("baseline_nr3", "baseline", "_nr3"),
    ("attention_nr3", "attention", "_nr3"),
)

DOMAIN_FILES = {
    "baseline": "baseline_domain_shift_greedy.jsonl",
    "attention": "attention_domain_shift_greedy.jsonl",
    "baseline_nr3": "baseline_domain_shift_nr3.jsonl",
    "attention_nr3": "attention_domain_shift_nr3.jsonl",
}


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"缺少预测文件：{path}；请先运行 captioning.training.predict")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def relative_image_url(image: Path, page_dir: Path) -> str:
    try:
        return Path(os.path.relpath(image, page_dir)).as_posix()
    except ValueError:
        return image.as_uri()


def build_entries(root: Path, output: Path, splits: tuple[str, ...], config: dict) -> list[dict]:
    entries = []
    prediction_dir = root / "outputs" / "predictions"
    for split in splits:
        sources = {}
        for key, model, suffix in VARIANTS:
            path = prediction_dir / f"{model}_{split}{suffix}.jsonl"
            rows = load_rows(path)
            sources[key] = {row["path"]: row for row in rows}
            if len(rows) != len(sources[key]):
                raise ValueError(f"预测文件存在重复图片路径：{path}")
        canonical = sources["baseline"]
        expected = config["dataset"][f"expected_{split}_count"]
        if len(canonical) != expected:
            raise ValueError(f"{split} 基线预测仅有 {len(canonical)} 条，预期 {expected} 条")
        for key, rows in sources.items():
            if set(rows) != set(canonical):
                raise ValueError(f"{split} 的 {key} 预测图片集合与基线不一致")
        for image_path, row in canonical.items():
            image = root / image_path
            if not image.is_file():
                raise FileNotFoundError(image)
            for key, rows in sources.items():
                if rows[image_path]["reference"] != row["reference"]:
                    raise ValueError(f"参考描述不一致：{image_path} / {key}")
            entries.append({
                "split": split,
                "image_id": row["image_id"],
                "path": image_path,
                "image_url": relative_image_url(image, output.parent),
                "reference": row["reference"],
                "baseline": sources["baseline"][image_path]["prediction"],
                "attention": sources["attention"][image_path]["prediction"],
                "baseline_nr3": sources["baseline_nr3"][image_path]["prediction"],
                "attention_nr3": sources["attention_nr3"][image_path]["prediction"],
            })
    entries.sort(key=lambda item: (item["split"] != "val",
                                   (0, int(item["image_id"])) if str(item["image_id"]).isdigit()
                                   else (1, str(item["image_id"]))))
    val_paths = [item["path"] for item in entries if item["split"] == "val"]
    sample_paths = set(random.Random(config["project"]["seed"]).sample(val_paths, min(60, len(val_paths))))
    for item in entries:
        item["review_sample"] = item["path"] in sample_paths
    return entries


def build_domain_entries(root: Path, output: Path) -> list[dict]:
    manifest_path = root / "data" / "domain_shift" / "manifest.jsonl"
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(manifest) != 20 or len({row["path"] for row in manifest}) != 20:
        raise ValueError("跨域样本清单应包含 20 张不同图片")
    predictions = {}
    for key, filename in DOMAIN_FILES.items():
        source = root / "outputs" / "predictions" / filename
        rows = load_rows(source)
        indexed = {Path(row["path"]).resolve().relative_to(root).as_posix(): row for row in rows}
        if len(rows) != len(indexed) or set(indexed) != {row["path"] for row in manifest}:
            raise ValueError(f"跨域预测与样本清单不一致：{source}")
        predictions[key] = indexed
    entries = []
    for row in manifest:
        path = row["path"]
        image = root / path
        if not image.is_file():
            raise FileNotFoundError(image)
        label = "油画" if row["domain"] == "oil_painting" else "胸片"
        entries.append({
            "split": row["domain"],
            "image_id": image.name,
            "display_name": f"{label} / {image.name}",
            "path": path,
            "image_url": relative_image_url(image, output.parent),
            "reference": "",
            "baseline": predictions["baseline"][path]["caption_zh"],
            "attention": predictions["attention"][path]["caption_zh"],
            "baseline_nr3": predictions["baseline_nr3"][path]["caption_zh"],
            "attention_nr3": predictions["attention_nr3"][path]["caption_zh"],
            "review_sample": False,
        })
    entries.sort(key=lambda item: (item["split"] != "oil_painting", item["image_id"]))
    return entries


def load_legacy_reviews(path: Path, entries: list[dict]) -> dict[str, dict[str, str]]:
    indexed = {entry["path"]: entry for entry in entries}
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"path", "reference", "baseline_nr3", "attention_nr3", "baseline_rating", "attention_rating", "notes"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"旧版评分 CSV 缺少字段：{sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            if not any(row[key] for key in ("baseline_rating", "attention_rating", "notes")):
                continue
            entry = indexed.get(row["path"])
            if entry is None:
                continue
            if (row["reference"] != entry["reference"] or row["baseline_nr3"] != entry["baseline_nr3"]
                    or row["attention_nr3"] != entry["attention_nr3"]):
                raise ValueError(f"旧版评分与预测不一致：{row['path']}")
            if row["path"] in result:
                raise ValueError(f"旧版评分存在重复路径：{row['path']}")
            result[row["path"]] = {"baseline": row["baseline_rating"],
                                   "attention": row["attention_rating"], "notes": row["notes"]}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成离线图片描述比较器")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("train", "val", "all", "domain"), default="all")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-review-csv", type=Path, help="把旧版综合评分作为只读历史记录嵌入页面")
    parser.add_argument("--open", action="store_true", help="生成后用默认浏览器打开")
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    default_name = "domain_shift.html" if args.split == "domain" else "compare.html"
    output = (args.output or root / "outputs" / "viewer" / default_name).resolve()
    entries = (build_domain_entries(root, output) if args.split == "domain"
               else build_entries(root, output, ("train", "val") if args.split == "all" else (args.split,), config))
    template = (Path(__file__).parent / "viewer_template.html").read_text(encoding="utf-8")
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    legacy = load_legacy_reviews(args.legacy_review_csv.resolve(), entries) if args.legacy_review_csv else {}
    legacy_payload = json.dumps(legacy, ensure_ascii=False, separators=(",", ":"))
    legacy_payload = legacy_payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = template.replace("__VIEWER_DATA__", payload).replace("__LEGACY_REVIEWS__", legacy_payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"已生成 {len(entries)} 张图片的离线比较器：{output}")
    if args.open:
        webbrowser.open(output.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
