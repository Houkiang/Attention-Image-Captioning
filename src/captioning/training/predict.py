"""从训练检查点对缓存图片生成中文 caption。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.data.captions import (FeatureCaptionDataset, collate_captions,
                                      decode_tokens, load_split_records)
from captioning.models.cnn_gru import ImageCaptioner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 CNN–GRU 检查点生成中文描述")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=("baseline", "attention"), required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0,
                        help="0 表示原始贪心；3 表示禁止重复三元组")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.no_repeat_ngram_size == 1 or args.no_repeat_ngram_size < 0:
        parser.error("批量大小必须大于零；重复 n-gram 限制必须为 0 或至少 2")
    config, root = load_config(args.config)
    checkpoint_path = args.checkpoint or root / "outputs" / "checkpoints" / f"{args.model}_best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != args.model:
        parser.error(f"检查点模型类型不符：{checkpoint['model']}")
    vocab = checkpoint["vocab"]
    records = load_split_records(config, root, args.split)
    cache_path = project_path(root, config["training"]["feature_dir"]) / f"resnet18_{args.split}.pt"
    dataset = FeatureCaptionDataset(records, cache_path, vocab)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        collate_fn=collate_captions, num_workers=0)
    model = ImageCaptioner(vocab_size=len(vocab["tokens"]),
                           embedding_dim=checkpoint["embedding_dim"],
                           hidden_dim=checkpoint["hidden_dim"],
                           dropout=checkpoint["dropout"],
                           attention=args.model == "attention").to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    suffix = f"_nr{args.no_repeat_ngram_size}" if args.no_repeat_ngram_size else ""
    output = args.output or root / "outputs" / "predictions" / f"{args.model}_{args.split}{suffix}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    record_by_path = {record["path"]: record for record in records}
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for features, _, paths in loader:
            generated = model.generate(features.to(device=device, dtype=torch.float32),
                                       max_tokens=vocab["max_caption_chars"] + 1,
                                       no_repeat_ngram_size=args.no_repeat_ngram_size).cpu().tolist()
            for path, tokens in zip(paths, generated):
                source = record_by_path[path]
                row = {"path": path, "image_id": source["image_id"],
                       "reference": source["annotation"]["caption_zh"],
                       "prediction": decode_tokens(tokens, vocab["tokens"]),
                       "model": args.model, "checkpoint_epoch": checkpoint["epoch"],
                       "no_repeat_ngram_size": args.no_repeat_ngram_size}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"已生成 {len(records)} 条 {args.split} 预测：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
