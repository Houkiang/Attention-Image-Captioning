"""用 Chinese-CLIP 比较 Val 原图与四组中文预测的图文相似度。"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.evaluation.paired import COMPARISONS, VARIANTS, load_groups, paired_comparison


DEFAULT_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"


@torch.inference_mode()
def encode_images(paths: list[str], root: Path, image_processor, model,
                  device: str, batch_size: int) -> torch.Tensor:
    batches = []
    for start in range(0, len(paths), batch_size):
        images = []
        for path in paths[start:start + batch_size]:
            image_path = root / path
            if not image_path.is_file():
                raise FileNotFoundError(f"缺少原图：{image_path}")
            with Image.open(image_path) as source:
                images.append(source.convert("RGB"))
        try:
            pixels = image_processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        finally:
            for image in images:
                image.close()
        features = model.get_image_features(pixel_values=pixels)
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


@torch.inference_mode()
def encode_texts(texts: list[str], tokenizer, model,
                 device: str, batch_size: int) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[start:start + batch_size], padding=True,
                            truncation=False, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        # Transformers 4.57.6 的 get_text_features 会读取未启用的 pooler_output；
        # ChineseCLIPModel.forward 实际使用 [CLS] 隐状态再经 text_projection。
        hidden_states = model.text_model(**encoded).last_hidden_state
        features = model.text_projection(hidden_states[:, 0, :])
        batches.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(batches)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chinese-CLIP：Val 图文余弦相似度及成对比较")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-id", help="模型仓库 ID 或本地目录；默认优先使用已下载的 ModelScope 镜像")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    if min(args.image_batch_size, args.text_batch_size) < 1 or args.bootstrap_samples < 100:
        parser.error("批量大小必须为正数；bootstrap-samples 至少为 100")

    config, root = load_config(args.config)
    os.environ.setdefault("HF_HOME", str(root / "outputs" / "pretrained" / "huggingface"))
    local_model = root / "outputs" / "pretrained" / "chinese_clip_modelscope"
    model_id = args.model_id or (str(local_model) if (local_model / "config.json").is_file() else DEFAULT_MODEL)
    source_manifest_path = Path(model_id) / "source.json"
    source_manifest = (json.loads(source_manifest_path.read_text(encoding="utf-8"))
                       if source_manifest_path.is_file() else {})
    prediction_dir = (args.prediction_dir or root / "outputs" / "predictions").resolve()
    output_dir = (args.output_dir or root / "outputs" / "metrics").resolve()
    paths, groups = load_groups(prediction_dir, config["dataset"]["expected_val_count"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请选择 --device cpu")

    try:
        from transformers import AutoTokenizer, ChineseCLIPImageProcessor, ChineseCLIPModel
    except ImportError as exc:
        raise SystemExit('缺少 Transformers：运行 .\\.venv\\Scripts\\python.exe -m pip install "transformers>=4.44,<5"') from exc

    print(f"加载 {model_id}；{len(paths)} 张 Val 原图，{len(VARIANTS)} 组预测，设备 {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    image_processor = ChineseCLIPImageProcessor.from_pretrained(model_id)
    model = ChineseCLIPModel.from_pretrained(model_id).to(device).eval()

    texts = [row["prediction"] for name, _ in VARIANTS for row in groups[name]]
    token_lengths = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
    maximum_tokens = max(token_lengths)
    maximum_positions = model.config.text_config.max_position_embeddings
    if maximum_tokens > maximum_positions:
        raise ValueError(f"最长预测有 {maximum_tokens} 个 token，超过模型的 {maximum_positions} 个位置")

    print("编码每张原图一次…", flush=True)
    image_vectors = encode_images(paths, root, image_processor, model, device, args.image_batch_size)
    print("编码四组中文预测…", flush=True)
    text_vectors = encode_texts(texts, tokenizer, model, device, args.text_batch_size)
    repeated_images = image_vectors.repeat(len(VARIANTS), 1)
    cosine = (repeated_images * text_vectors).sum(dim=-1).numpy()
    if not np.isfinite(cosine).all():
        raise ValueError("图文相似度中存在非有限数值")

    summary = {
        "images": len(paths),
        "metric": "Chinese-CLIP image-text cosine similarity",
        "formula": "dot(L2_normalize(image_embedding), L2_normalize(text_embedding))",
        "reference_free": True,
        "model_id": model_id,
        "model_source_id": source_manifest.get("model_id", model_id),
        "model_weights_sha256": source_manifest.get("files", {}).get("pytorch_model.bin", {}).get("sha256"),
        "model_revision": getattr(model.config, "_commit_hash", None),
        "transformers_version": version("transformers"),
        "device": device,
        "text_prompt_prefix": "",
        "text_truncation": False,
        "maximum_text_tokens_observed": maximum_tokens,
        "image_batch_size": args.image_batch_size,
        "text_batch_size": args.text_batch_size,
        "bootstrap_samples": args.bootstrap_samples,
        "variants": {},
        "paired_comparisons": {},
    }
    by_variant = {}
    per_image = []
    for variant_index, (name, _) in enumerate(VARIANTS):
        start, stop = variant_index * len(paths), (variant_index + 1) * len(paths)
        values = cosine[start:stop]
        by_variant[name] = values
        summary["variants"][name] = {
            "mean_cosine": round(float(values.mean()), 6),
            "median_cosine": round(float(np.median(values)), 6),
        }
        for row_index, row in enumerate(groups[name]):
            per_image.append({
                "path": row["path"],
                "image_id": row["image_id"],
                "variant": name,
                "cosine": round(float(values[row_index]), 6),
            })
    for name, first, second in COMPARISONS:
        summary["paired_comparisons"][name] = {
            "first": first,
            "second": second,
            **paired_comparison(by_variant[first], by_variant[second],
                                config["project"]["seed"], args.bootstrap_samples, "cosine"),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "chinese_clip_val_summary.json"
    detail_path = output_dir / "chinese_clip_val_per_image.jsonl"
    detail_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in per_image), encoding="utf-8")
    summary["per_image_scores"] = str(detail_path.relative_to(root)) if detail_path.is_relative_to(root) else str(detail_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variants": summary["variants"], "paired_comparisons": summary["paired_comparisons"]},
                     ensure_ascii=False, indent=2))
    print(f"汇总：{summary_path}\n逐图：{detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
