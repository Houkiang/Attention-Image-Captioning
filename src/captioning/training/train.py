"""训练全局池化 CNN–GRU 基线或视觉注意力消融模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.data.captions import (PAD, FeatureCaptionDataset, collate_captions,
                                      load_or_create_vocab, load_split_records)
from captioning.models.cnn_gru import ImageCaptioner


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def run_epoch(model: ImageCaptioner, loader: DataLoader, device: torch.device,
              optimizer: torch.optim.Optimizer | None, grad_clip: float,
              limit_batches: int | None = None) -> tuple[float, int]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for index, (features, captions, _) in enumerate(loader):
            if limit_batches is not None and index >= limit_batches:
                break
            features = features.to(device=device, dtype=torch.float32, non_blocking=True)
            captions = captions.to(device=device, non_blocking=True)
            logits = model(features, captions[:, :-1])
            targets = captions[:, 1:]
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                       ignore_index=PAD, reduction="sum")
            count = int(targets.ne(PAD).sum().item())
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss_sum / count).backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += float(loss_sum.item())
            total_tokens += count
    return total_loss / max(total_tokens, 1), total_tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="训练中文 CNN–GRU 图像描述模型")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", choices=("baseline", "attention"), required=True)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit-batches", type=int, help="仅用于端到端冒烟测试")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    config, root = load_config(args.config)
    settings = config["training"]
    epochs = args.max_epochs if args.max_epochs is not None else settings["max_epochs"]
    batch_size = args.batch_size if args.batch_size is not None else settings["batch_size"]
    if epochs < 1 or batch_size < 1 or (args.limit_batches is not None and args.limit_batches < 1):
        parser.error("训练轮数、批量大小和批次数必须大于零")
    set_seed(config["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_records = load_split_records(config, root, "train")
    val_records = load_split_records(config, root, "val")
    vocab = load_or_create_vocab(config, root, train_records)
    feature_dir = project_path(root, settings["feature_dir"])
    train_dataset = FeatureCaptionDataset(train_records, feature_dir / "resnet18_train.pt", vocab)
    val_dataset = FeatureCaptionDataset(val_records, feature_dir / "resnet18_val.pt", vocab)
    generator = torch.Generator().manual_seed(config["project"]["seed"])
    loader_args = {"batch_size": batch_size, "num_workers": 0,
                   "pin_memory": device.type == "cuda", "collate_fn": collate_captions}
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    model = ImageCaptioner(vocab_size=len(vocab["tokens"]),
                           embedding_dim=settings["embedding_dim"], hidden_dim=settings["hidden_dim"],
                           dropout=settings["dropout"], attention=args.model == "attention").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    output_dir = args.output_dir or root / "outputs" / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"{args.model}_best.pt"
    last_path = output_dir / f"{args.model}_last.pt"
    history_path = output_dir / f"{args.model}_history.json"
    best_loss = float("inf")
    stale_epochs = 0
    start_epoch = 1
    history = []
    if args.resume:
        if not last_path.exists():
            parser.error(f"缺少续跑检查点：{last_path}")
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["vocab_sha256"] != vocab["train_caption_sha256"]:
            parser.error("续跑检查点与当前字表不一致")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        best_loss = state["best_val_loss"]
        stale_epochs = state["stale_epochs"]
        start_epoch = state["epoch"] + 1
        history = state["history"]
        if "generator_state" in state:
            generator.set_state(state["generator_state"].cpu())
    elif last_path.exists() or best_path.exists():
        parser.error(f"已有 {args.model} 检查点；使用 --resume 或更换 --output-dir")
    truncated_train = sum(len(row["annotation"]["caption_zh"]) > vocab["max_caption_chars"] for row in train_records)
    print(f"设备 {device}；模型 {args.model}；字表 {len(vocab['tokens'])}；Train {len(train_records)}；"
          f"Val {len(val_records)}；截断训练描述 {truncated_train} 条；可训练参数 "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        train_loss, train_tokens = run_epoch(model, train_loader, device, optimizer,
                                             settings["grad_clip"], args.limit_batches)
        val_loss, val_tokens = run_epoch(model, val_loader, device, None,
                                         settings["grad_clip"], args.limit_batches)
        entry = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                 "train_tokens": train_tokens, "val_tokens": val_tokens}
        history.append(entry)
        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss = val_loss
            stale_epochs = 0
            torch.save({"model_state": model.state_dict(), "vocab": vocab,
                        "model": args.model, "epoch": epoch, "val_loss": val_loss,
                        "embedding_dim": settings["embedding_dim"],
                        "hidden_dim": settings["hidden_dim"], "dropout": settings["dropout"]}, best_path)
        else:
            stale_epochs += 1
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "vocab_sha256": vocab["train_caption_sha256"], "epoch": epoch,
                    "best_val_loss": best_loss, "stale_epochs": stale_epochs,
                    "generator_state": generator.get_state(), "history": history}, last_path)
        history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"epoch {epoch:02d}: train {train_loss:.4f} ({train_tokens} tokens), "
              f"val {val_loss:.4f} ({val_tokens} tokens), best {best_loss:.4f}", flush=True)
        if stale_epochs >= settings["patience"]:
            print(f"验证损失连续 {stale_epochs} 轮未改善，提前停止", flush=True)
            break
    print(f"最佳检查点：{best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
