"""从训练集清单中生成固定的提示词实验样本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from captioning.config import DEFAULT_CONFIG, load_config, project_path


def select_sample(manifest: Path, count: int, seed: int) -> list[dict]:
    candidates: list[dict] = []
    seen_hashes: set[str] = set()
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] != "train" or record["status"] != "ok":
                continue
            if record["sha256"] in seen_hashes:
                continue
            seen_hashes.add(record["sha256"])
            candidates.append({key: record[key] for key in ("image_id", "path", "sha256", "width", "height")})
    if len(candidates) < count:
        raise ValueError(f"可用的独立训练图片仅 {len(candidates)} 张，少于请求的 {count} 张")
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:count]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成可复现的 Train 提示词实验样本")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--count", type=int)
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    size = args.count or config["annotation"]["sample_size"]
    selected = select_sample(project_path(root, config["dataset"]["manifest_path"]), size, config["project"]["seed"])
    output = project_path(root, config["annotation"]["sample_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"已选 {len(selected)} 张 Train 图片：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
