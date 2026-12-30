"""对四组 Val 预测计算中文 BERTScore，并进行成对比较。"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np
import torch

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.evaluation.paired import COMPARISONS, VARIANTS, load_groups, paired_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="中文 BERTScore：四组 Val 预测与成对置信区间")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-type", default="bert-base-chinese")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.bootstrap_samples < 100:
        parser.error("batch-size 必须为正数；bootstrap-samples 至少为 100")

    config, root = load_config(args.config)
    os.environ.setdefault("HF_HOME", str(root / "outputs" / "pretrained" / "huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(root / "outputs" / "pretrained" / "matplotlib"))
    prediction_dir = (args.prediction_dir or root / "outputs" / "predictions").resolve()
    output_dir = (args.output_dir or root / "outputs" / "metrics").resolve()
    paths, groups = load_groups(prediction_dir, config["dataset"]["expected_val_count"])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请选择 --device cpu")

    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise SystemExit('缺少 BERTScore 依赖：运行 .\\.venv\\Scripts\\python.exe -m pip install "bert-score>=0.3.13,<0.4" "transformers>=4.44,<5"') from exc

    candidates = [row["prediction"] for name, _ in VARIANTS for row in groups[name]]
    references = [row["reference"] for name, _ in VARIANTS for row in groups[name]]
    print(f"计算 {len(paths)} 张图片 × {len(VARIANTS)} 组预测的 BERTScore；模型 {args.model_type}，设备 {device}")
    scorer = BERTScorer(model_type=args.model_type, lang="zh", device=device,
                        idf=False, rescale_with_baseline=False)
    precision, recall, f1 = scorer.score(candidates, references, batch_size=args.batch_size, verbose=True)
    scores = {
        "precision": precision.cpu().numpy(),
        "recall": recall.cpu().numpy(),
        "f1": f1.cpu().numpy(),
    }
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("BERTScore 返回了非有限数值")

    summary = {
        "images": len(paths),
        "reference_type": "multimodal_model_pseudo_reference",
        "metric": "BERTScore",
        "model_type": args.model_type,
        "scorer_hash": scorer.hash,
        "bertscore_version": version("bert-score"),
        "transformers_version": version("transformers"),
        "device": device,
        "idf": False,
        "rescale_with_baseline": False,
        "batch_size": args.batch_size,
        "bootstrap_samples": args.bootstrap_samples,
        "variants": {},
        "paired_comparisons": {},
    }
    per_image = []
    f1_by_variant = {}
    for variant_index, (name, _) in enumerate(VARIANTS):
        start, stop = variant_index * len(paths), (variant_index + 1) * len(paths)
        variant_scores = {metric: values[start:stop] for metric, values in scores.items()}
        summary["variants"][name] = {
            f"mean_{metric}": round(float(values.mean()), 6)
            for metric, values in variant_scores.items()
        }
        f1_by_variant[name] = variant_scores["f1"]
        for row_index, row in enumerate(groups[name]):
            per_image.append({
                "path": row["path"],
                "image_id": row["image_id"],
                "variant": name,
                "precision": round(float(variant_scores["precision"][row_index]), 6),
                "recall": round(float(variant_scores["recall"][row_index]), 6),
                "f1": round(float(variant_scores["f1"][row_index]), 6),
            })
    for name, first, second in COMPARISONS:
        summary["paired_comparisons"][name] = {
            "first": first,
            "second": second,
            **paired_comparison(f1_by_variant[first], f1_by_variant[second],
                                config["project"]["seed"], args.bootstrap_samples),
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "bertscore_val_summary.json"
    detail_path = output_dir / "bertscore_val_per_image.jsonl"
    summary["per_image_scores"] = str(detail_path.relative_to(root)) if detail_path.is_relative_to(root) else str(detail_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    detail_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in per_image), encoding="utf-8")
    print(json.dumps({"variants": summary["variants"], "paired_comparisons": summary["paired_comparisons"]},
                     ensure_ascii=False, indent=2))
    print(f"汇总：{summary_path}\n逐图：{detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
