"""从 Chinese-CLIP 作者提供的 ModelScope 镜像下载 Hugging Face 格式权重。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from captioning.config import DEFAULT_CONFIG, load_config


MODEL_ID = "AI-ModelScope/chinese-clip-vit-base-patch16"
FILES = ("config.json", "preprocessor_config.json", "vocab.txt", "pytorch_model.bin")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 Chinese-CLIP ViT-B/16 ModelScope 镜像")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    _, root = load_config(args.config)
    output = (args.output or root / "outputs" / "pretrained" / "chinese_clip_modelscope").resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.file_download import model_file_download
    except ImportError as exc:
        raise SystemExit('缺少 ModelScope：运行 .\\.venv\\Scripts\\python.exe -m pip install "modelscope>=1.20,<2"') from exc

    listing = {item["Path"]: item["Size"] for item in HubApi().get_model_files(MODEL_ID)}
    missing = set(FILES) - set(listing)
    if missing:
        raise FileNotFoundError(f"ModelScope 镜像缺少文件：{sorted(missing)}")
    file_info = {}
    for filename in FILES:
        print(f"下载 {filename}（{listing[filename] / 1024**2:.1f} MiB）…", flush=True)
        path = Path(model_file_download(MODEL_ID, filename, local_dir=str(output)))
        if path.stat().st_size != listing[filename]:
            raise ValueError(f"{filename} 大小不符：本地 {path.stat().st_size}，仓库 {listing[filename]}")
        file_info[filename] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {"model_id": MODEL_ID, "format": "Hugging Face Transformers", "files": file_info}
    (output / "source.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"下载并校验完成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
