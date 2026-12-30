"""导出注意力模型逐字的 7×7 空间分布，并与历史文本、人工评分对齐。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from captioning.config import DEFAULT_CONFIG, load_config
from captioning.data.captions import EOS, SPECIAL_TOKENS, decode_tokens
from captioning.evaluation.paired import load_groups
from captioning.evaluation.visual_ablation import read_cache, save_csv
from captioning.models.cnn_gru import ImageCaptioner
from captioning.training.features import file_sha256


def describe(weights):
    p = weights.astype(np.float64).reshape(len(weights), 49)
    peaks = p.argmax(1)
    return {
        "entropy": float((-p * np.log(p.clip(min=1e-30))).sum(1).mean() / np.log(49)),
        "max_mass": float(p.max(1).mean()),
        "dominant_share": float(np.bincount(peaks).max() / len(p)),
        "step_tv": float(abs(np.diff(p, axis=0)).sum(1).mean() / 2) if len(p) > 1 else None,
    }


def aggregate(rows):
    result = {"images": len(rows), "characters": sum(len(row["text"]) for row in rows)}
    for key in ("entropy", "max_mass", "dominant_share", "step_tv"):
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = float(np.mean(values)) if values else None
    return result


def extract(config, root, out):
    records, features, encoder_hash = read_cache(config, root, "val")
    paths, prior = load_groups(root / "outputs/predictions", len(records))
    if paths != [r["path"] for r in records]:
        raise ValueError("预测与验证集特征顺序不同")
    reviews = root / "outputs/viewer/caption_review_detailed.csv"
    with reviews.open(encoding="utf-8-sig", newline="") as f:
        sample = [r for r in csv.DictReader(f) if r["review_sample"] == "1"]
    rated = {r["path"]: r for r in sample}
    if len(sample) != len(rated) or not rated.keys() <= set(paths):
        raise ValueError("评分路径重复或不属于验证集")
    checkpoint = root / "outputs/checkpoints/attention_best.pt"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = ckpt["vocab"]
    tokens = vocab["tokens"]
    model = ImageCaptioner(len(tokens), ckpt["embedding_dim"], ckpt["hidden_dim"],
                           ckpt["dropout"], attention=True).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    summary = {"epoch": ckpt["epoch"], "device": device, "checkpoint_sha256": file_sha256(checkpoint),
               "encoder_sha256": encoder_hash, "review_sha256": file_sha256(reviews), "modes": {}}
    rows, maps, offsets = [], [], [0]
    # attn_score 的输出正是模型在预测当前字符之前送入 softmax 的 49 个分数。
    scores = []
    hook = model.attn_score.register_forward_hook(lambda module, args, output: scores.append(output.squeeze(-1)))
    try:
        for mode, order in (("nr3", 3), ("greedy", 0)):
            key = "attention_" + mode
            for start in range(0, len(paths), 64):
                scores.clear()
                batch = features[start:start+64].to(device)
                ids = model.generate(batch, vocab["max_caption_chars"] + 1, order)
                weights = torch.stack(scores, dim=1).softmax(-1).cpu().numpy()
                if weights.shape != (*ids.shape, 49) or not np.isfinite(weights).all():
                    raise ValueError("注意力维度或数值异常")
                if not np.allclose(weights.sum(2), 1, atol=1e-6, rtol=0):
                    raise ValueError("权重未归一化")
                for i, seq in enumerate(ids.tolist()):
                    idx = start + i
                    path = paths[idx]
                    text = decode_tokens(seq, tokens)
                    if text != prior[key][idx]["prediction"]:
                        raise ValueError(f"历史预测不一致 {path} {mode}")
                    stop = seq.index(EOS) if EOS in seq else len(seq)
                    steps = [j for j in range(stop) if seq[j] >= len(SPECIAL_TOKENS)]
                    if not steps or len(steps) != len(text):
                        raise ValueError(f"无法逐字对齐 {path}")
                    w = weights[i, steps].reshape(-1, 7, 7)
                    fact = None
                    if path in rated:
                        if rated[path][key] != text or rated[path][key+"_fact"] not in ("0", "1", "2"):
                            raise ValueError(f"人工评分不匹配 {path} {key}")
                        fact = int(rated[path][key+"_fact"])
                    rows.append({"path": path, "mode": mode, "text": text, "fact": fact,
                                 "steps": steps, "sha256": records[idx]["sha256"], **describe(w)})
                    maps.append(w)
                    offsets.append(offsets[-1] + len(w))
            subset = [r for r in rows if r["mode"] == mode]
            summary["modes"][mode] = {
                "all": aggregate(subset),
                "by_fact": {str(k): aggregate([r for r in subset if r["fact"] == k]) for k in range(3)},
            }
            print(mode, summary["modes"][mode], flush=True)
    finally:
        hook.remove()
    np.savez_compressed(out / "weights.npz", attention=np.concatenate(maps), offsets=offsets)
    save_csv(out / "per_image.csv", [{k: v for k, v in r.items() if k not in ("sha256", "steps")}
                                    for r in rows])
    (out / "captions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows),
                                        encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    config, root = load_config(args.config)
    out = args.output_dir or root / "outputs/attention_maps"
    out.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        extract(config, root, out)
    if not args.extract_only:
        from captioning.evaluation.attention_figures import render
        render(root, out)


if __name__ == "__main__":
    main()
