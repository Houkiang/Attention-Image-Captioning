"""使用冻结的预训练 ResNet18 为 Train/Val 生成同一套空间视觉特征。"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.data.captions import load_split_records


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ImageDataset(Dataset):
    def __init__(self, records: list[dict], root: Path):
        self.records = records
        self.root = root
        self.transform = ResNet18_Weights.IMAGENET1K_V1.transforms()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = project_path(self.root, self.records[index]["path"])
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self.transform(image)


def build_encoder(weights_path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    network = resnet18(weights=None)
    network.load_state_dict(state, strict=True)
    encoder = torch.nn.Sequential(*list(network.children())[:-2])
    encoder.eval().to(device)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def extract_split(config: dict, root: Path, split: str, encoder: torch.nn.Module,
                  weight_hash: str, batch_size: int, device: torch.device) -> Path:
    records = load_split_records(config, root, split)
    cache_dir = project_path(root, config["training"]["feature_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    output = cache_dir / f"resnet18_{split}.pt"
    paths = [row["path"] for row in records]
    hashes = [row["sha256"] for row in records]
    if output.exists():
        old = torch.load(output, map_location="cpu", weights_only=True)
        if (old["paths"] == paths and old["sha256"] == hashes
                and old["encoder_sha256"] == weight_hash and old["image_size"] == 224):
            print(f"复用特征缓存：{output}")
            return output
        raise ValueError(f"现有特征缓存与图片或编码器版本不一致：{output}")
    loader = DataLoader(ImageDataset(records, root), batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    blocks = []
    with torch.inference_mode():
        for index, images in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                spatial = encoder(images)
            spatial = spatial.permute(0, 2, 3, 1).reshape(len(images), -1, 512)
            blocks.append(spatial.to(device="cpu", dtype=torch.float16))
            if index % 10 == 0 or index == len(loader):
                print(f"{split} 特征提取：{min(index * batch_size, len(records))}/{len(records)}", flush=True)
    features = torch.cat(blocks, dim=0)
    if features.shape != (len(records), 49, 512):
        raise ValueError(f"视觉特征形状异常：{tuple(features.shape)}")
    payload = {"paths": paths, "sha256": hashes, "features": features,
               "encoder_sha256": weight_hash, "image_size": 224}
    temporary = output.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    print(f"已保存：{output}，形状 {tuple(features.shape)}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成冻结 ResNet18 的空间特征缓存")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于零")
    config, root = load_config(args.config)
    if config["training"]["image_size"] != 224 or not config["training"]["encoder_frozen"]:
        parser.error("当前特征缓存要求 image_size=224 且 encoder_frozen=true")
    weights_path = project_path(root, config["training"]["pretrained_path"])
    if not weights_path.exists():
        parser.error(f"缺少 ResNet18 权重：{weights_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_hash = file_sha256(weights_path)
    encoder = build_encoder(weights_path, device)
    splits = ("train", "val") if args.split == "all" else (args.split,)
    for split in splits:
        extract_split(config, root, split, encoder, weight_hash, args.batch_size, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
