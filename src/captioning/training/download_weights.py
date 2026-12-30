"""下载并校验官方 ResNet18 ImageNet 预训练权重。"""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.hub import download_url_to_file
from torchvision.models import ResNet18_Weights

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.training.features import file_sha256


HASH_PREFIX = "f37072fd"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="准备 ResNet18 官方预训练权重")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    output = project_path(root, config["training"]["pretrained_path"])
    if output.exists():
        digest = file_sha256(output)
        if not digest.startswith(HASH_PREFIX):
            parser.error(f"权重文件哈希异常：{output}")
        print(f"已有经过校验的权重：{output}（SHA-256 {digest}）")
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    download_url_to_file(ResNet18_Weights.IMAGENET1K_V1.url, str(output), hash_prefix=HASH_PREFIX)
    print(f"下载并校验完成：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
