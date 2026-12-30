"""从最佳检查点对任意单图或图片目录生成中文描述。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.data.captions import decode_tokens
from captioning.models.cnn_gru import ImageCaptioner
from captioning.training.features import ImageDataset, build_encoder


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的图片格式：{path}")
        return [path]
    if path.is_dir():
        images = sorted(item for item in path.rglob("*")
                        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"目录中没有可用图片：{path}")
        return images
    raise FileNotFoundError(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用训练好的 CNN–GRU 生成中文图片描述")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=("baseline", "attention"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="单张图片或图片目录")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.no_repeat_ngram_size == 1 or args.no_repeat_ngram_size < 0:
        parser.error("批量大小必须大于零；重复 n-gram 限制必须为 0 或至少 2")
    config, root = load_config(args.config)
    images = collect_images(args.input.resolve())
    checkpoint_path = args.checkpoint or root / "outputs" / "checkpoints" / f"{args.model}_best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != args.model:
        parser.error(f"检查点模型类型不符：{checkpoint['model']}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(project_path(root, config["training"]["pretrained_path"]), device)
    model = ImageCaptioner(vocab_size=len(checkpoint["vocab"]["tokens"]),
                           embedding_dim=checkpoint["embedding_dim"],
                           hidden_dim=checkpoint["hidden_dim"],
                           dropout=checkpoint["dropout"],
                           attention=args.model == "attention").to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    records = [{"path": str(path)} for path in images]
    loader = DataLoader(ImageDataset(records, root), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, pin_memory=device.type == "cuda")
    suffix = f"_nr{args.no_repeat_ngram_size}" if args.no_repeat_ngram_size else ""
    output = args.output or root / "outputs" / "predictions" / f"{args.model}_custom{suffix}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    index = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle, torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                spatial = encoder(batch)
            features = spatial.permute(0, 2, 3, 1).reshape(len(batch), 49, 512).float()
            token_ids = model.generate(features, max_tokens=checkpoint["vocab"]["max_caption_chars"] + 1,
                                       no_repeat_ngram_size=args.no_repeat_ngram_size)
            for ids in token_ids.cpu().tolist():
                row = {"path": str(images[index]),
                       "caption_zh": decode_tokens(ids, checkpoint["vocab"]["tokens"]),
                       "model": args.model, "checkpoint_epoch": checkpoint["epoch"],
                       "no_repeat_ngram_size": args.no_repeat_ngram_size}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                index += 1
    print(f"已生成 {index} 条中文描述：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
