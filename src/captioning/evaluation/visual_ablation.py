"""对冻结的 CNN–GRU 进行视觉特征干预，保持目标图片和参考描述不变。"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from captioning.config import DEFAULT_CONFIG, load_config, project_path
from captioning.data.captions import caption_fingerprint, decode_tokens, load_split_records
from captioning.evaluation.bleu import corpus_bleu
from captioning.evaluation.chinese_clip import encode_images, encode_texts
from captioning.evaluation.paired import load_groups, paired_comparison
from captioning.models.cnn_gru import ImageCaptioner
from captioning.training.features import file_sha256


def read_cache(config, root, split):
    records = load_split_records(config, root, split)
    folder = project_path(root, config["training"]["feature_dir"])
    cache = torch.load(folder / f"resnet18_{split}.pt", map_location="cpu", weights_only=True)
    n = config["dataset"][f"expected_{split}_count"]
    features = cache["features"].float()
    if (features.shape != (n, 49, 512) or not features.isfinite().all()
            or cache["paths"] != [r["path"] for r in records]
            or cache["sha256"] != [r["sha256"] for r in records]):
        raise ValueError(f"{split} 特征与标注不匹配")
    return records, features, cache["encoder_sha256"]


def derangements(records, seed, repeats):
    hashes = np.array([r["sha256"] for r in records])
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(repeats):
        for _ in range(10000):
            order = rng.permutation(len(hashes))
            if (hashes[order] != hashes).all():
                result.append(order)
                break
        else:
            raise ValueError("无法生成排除相同图片的错配")
    return np.stack(result)


def generate(config, root, device, repeats, meta):
    train, train_x, encoder = read_cache(config, root, "train")
    val, x, val_encoder = read_cache(config, root, "val")
    if encoder != val_encoder:
        raise ValueError("训练和验证缓存的编码器不一致")
    paths, previous = load_groups(root / "outputs/predictions", len(val))
    refs = [r["annotation"]["caption_zh"] for r in val]
    if (paths != [r["path"] for r in val]
            or refs != [r["reference"] for r in previous["baseline_nr3"]]):
        raise ValueError("原始验证预测与特征顺序或参考文字不一致")
    if len({r["sha256"] for r in val}) != len(val):
        raise ValueError("全错配对照要求验证集无重复图像")
    orders = derangements(val, meta["seed"], repeats)
    mean = train_x.mean(dim=0, keepdim=True)
    meta.update(encoder_sha256=encoder, train_images=len(train), val_images=len(val),
                mean_shape=list(mean.shape[1:]), checkpoints={}, normal_matches={})
    predictions = {}
    for name in ("baseline", "attention"):
        path = root / f"outputs/checkpoints/{name}_best.pt"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        vocab = ckpt["vocab"]
        limit = vocab["max_caption_chars"]
        if (ckpt["model"] != name or
                caption_fingerprint(train, limit) != vocab["train_caption_sha256"]):
            raise ValueError(f"{name} 检查点或词表不一致")
        meta["checkpoints"][name] = {"epoch": ckpt["epoch"], "sha256": file_sha256(path)}
        model = ImageCaptioner(len(vocab["tokens"]), ckpt["embedding_dim"], ckpt["hidden_dim"],
                               ckpt["dropout"], attention=name == "attention").to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        for mode, order in (("greedy", 0), ("nr3", 3)):
            variant = f"{name}_{mode}"

            def decode(features):
                texts = []
                for batch in features.split(64):
                    ids = model.generate(batch.to(device), limit + 1, order)
                    texts.extend(decode_tokens(t, vocab["tokens"]) for t in ids.tolist())
                return np.array(texts, dtype=object)

            normal = decode(x)
            matches = int((normal == [r["prediction"] for r in previous[variant]]).sum())
            meta["normal_matches"][variant] = matches
            # eval 模式下各样本独立。第一轮直接置换特征验证等价性，其余轮复用相同特征的解码。
            shuffled = normal[orders]
            if not np.array_equal(decode(x[orders[0]]), shuffled[0]):
                raise ValueError("随机错配推理与重排后的正常预测不同")
            predictions[variant] = {
                "normal": normal[None, :], "shuffle": shuffled,
                "zero": np.full((1, len(val)), decode(torch.zeros_like(mean))[0], dtype=object),
                "train_mean": np.full((1, len(val)), decode(mean)[0], dtype=object),
            }
            print(f"{variant} 正常预测与历史一致 {matches}/{len(val)}，首轮错配等价性通过", flush=True)
    return paths, refs, orders, predictions


def clip_vectors(root, paths, predictions, device):
    from transformers import AutoTokenizer, ChineseCLIPImageProcessor, ChineseCLIPModel
    folder = root / "outputs/pretrained/chinese_clip_modelscope"
    model = ChineseCLIPModel.from_pretrained(folder, local_files_only=True).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    processor = ChineseCLIPImageProcessor.from_pretrained(folder, local_files_only=True)
    texts = list(dict.fromkeys(t for groups in predictions.values()
                              for group in groups.values() for t in group.flat))
    images = encode_images(paths, root, processor, model, device, 16)
    vectors = encode_texts(texts, tokenizer, model, device, 32)
    return (images @ vectors.T).numpy(), {t: i for i, t in enumerate(texts)}


def char_bleu(texts, refs):
    pairs = [(list(t.replace(" ", "")), list(r.replace(" ", ""))) for t, r in zip(texts, refs)]
    return corpus_bleu(pairs, 4)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, meta):
    """按原始量纲显示四种视觉输入的 NR3 结果。"""
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), "sans-serif")
    plt.rcParams.update({"font.family": font,
                         "pdf.fonttype": 42, "font.size": 11, "text.color": "#172F44"})
    scores = {(r["variant"], r["input"]): r for r in meta["results"]}
    conditions = ["normal", "shuffle", "train_mean", "zero"]
    labels = ["正常输入", "随机错配", "训练集均值", "全零特征"]
    colors = ["#21587B", "#D06B34"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1))
    fig.subplots_adjust(left=.1, right=.987, bottom=.21, top=.76, wspace=.13)
    fig.text(.025, .904, "视觉特征干预对中文图像描述的影响", fontsize=18, weight="bold")
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, ["全局池化基线", "视觉注意力"])],
               ncol=2, loc="upper right", bbox_to_anchor=(.99, .97), frameon=False)
    for j, (ax, metric, title, xmax, step) in enumerate(zip(
            axes, ["clip_cosine", "bert_f1", "bleu4"],
            ["Chinese-CLIP 图文余弦", "BERTScore F1", "字级 BLEU-4"],
            [.465, .90, .091], [.10, .20, .02])):
        ax.set_title(title, fontsize=13, pad=13)
        for k, model in enumerate(["baseline_nr3", "attention_nr3"]):
            vals = [scores[model, cond][metric] for cond in conditions]
            y = np.arange(4) + (k - .5)*.34
            bars = ax.barh(y, vals, height=.28, color=colors[k])
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9.5)
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax, step))
        ax.set_ylim(3.47, -.47)
        ax.set_yticks(range(4), labels if not j else [""]*4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EA", linewidth=.75)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=7)
        ax.tick_params(axis="x", labelsize=9, colors="#617382")
    fig.text(.025, .056, f"验证集 {meta['val_images']} 张  ·  两模型均使用 NR3 解码  ·  随机错配取 {meta['repeats']} 轮均值  ·  各指标使用独立横轴",
             fontsize=10, color="#415D70")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"visual_ablation_nr3.{ext}", dpi=200)
    plt.close(fig)


def score(root, out, paths, refs, orders, predictions, device, meta):
    print("编码原始目标图片与候选描述…", flush=True)
    matrix, lookup = clip_vectors(root, paths, predictions, device)
    torch.cuda.empty_cache()
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", device=device,
                        idf=False, rescale_with_baseline=False)
    n = len(paths)
    idx = np.arange(n)
    meta["bert_config"] = scorer.hash
    results, runs, gaps = [], [], {}
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as detail:
        for variant, groups in predictions.items():
            normal = groups["normal"][0]
            # 第 i 行固定目标图片 i，第 j 列为图片 j 的描述。
            full = matrix[:, [lookup[t] for t in normal]].astype(float)
            matched = full.diagonal()
            offdiag = (full.sum(axis=1) - matched) / (n - 1)
            gaps[variant] = matched - offdiag
            info = meta["variants"][variant] = {
                "all_mismatch_cosine": float(offdiag.mean()),
                "correct_minus_all_mismatch": paired_comparison(
                    offdiag, matched, meta["seed"], 5000, "cosine"),
                "constant_captions": {k: groups[k][0, 0] for k in ("zero", "train_mean")},
            }
            for condition, samples in groups.items():
                ids = np.array([lookup[t] for t in samples.flat]).reshape(samples.shape)
                cosines = matrix[idx, ids].astype(float)
                _, _, f1 = scorer.score(samples.ravel().tolist(), refs * len(samples), batch_size=16)
                f1 = f1.numpy().astype(float).reshape(samples.shape)
                if not (np.isfinite(cosines).all() and np.isfinite(f1).all()):
                    raise ValueError("非有限的评价分数")
                values = {"bleu4": np.array([char_bleu(ts, refs) for ts in samples]),
                          "bert_f1": f1.mean(axis=1), "clip_cosine": cosines.mean(axis=1),
                          "exact_match_normal": (samples == normal).mean(axis=1)}
                row = {"variant": variant, "input": condition, "runs": len(samples),
                       "unique_texts": len(set(samples.flat))}
                for metric, arr in values.items():
                    row[metric] = round(float(arr.mean()), 6)
                    if condition == "shuffle":
                        row[metric + "_sd"] = round(float(arr.std(ddof=1)), 6)
                results.append(row)
                if condition == "normal":
                    base_f1, base_cos = f1[0], cosines[0]
                else:
                    info[condition + "_drop"] = {
                        key: paired_comparison(scores.mean(axis=0), base, meta["seed"], 5000, key)
                        for key, scores, base in (("f1", f1, base_f1), ("cosine", cosines, base_cos))}
                for j, texts in enumerate(samples):
                    runs.append({"variant": variant, "input": condition, "run": j + 1,
                                 **{k: float(v[j]) for k, v in values.items()}})
                    for i, t in enumerate(texts):
                        source = paths[orders[j, i]] if condition == "shuffle" else (
                            paths[i] if condition == "normal" else None)
                        record = {"variant": variant, "input": condition, "run": j+1,
                                  "target": paths[i], "feature_source": source, "reference": refs[i],
                                  "prediction": t, "bert_f1": f1[j, i], "clip_cosine": cosines[j, i]}
                        detail.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(variant, condition, row["bleu4"], row["bert_f1"], row["clip_cosine"], flush=True)
    meta["attention_minus_baseline_gap"] = {
        mode: paired_comparison(gaps["baseline_"+mode], gaps["attention_"+mode], meta["seed"], 5000, "gap")
        for mode in ("greedy", "nr3")}
    meta["results"] = results
    save_csv(out / "summary.csv", results)
    save_csv(out / "runs.csv", runs)
    (out / "summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("错配轮数至少为 2")
    config, root = load_config(args.config)
    out = args.output_dir or root / "outputs/visual_ablation"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(root / "outputs/pretrained/huggingface"))
    os.environ.setdefault("MPLCONFIGDIR", str(root / "outputs/pretrained/matplotlib"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {"seed": config["project"]["seed"], "repeats": args.repeats, "device": device,
            "torch": str(torch.__version__), "variants": {}, "bootstrap_samples": 5000}
    print(f"设备 {device}，共享 {args.repeats} 轮错配", flush=True)
    paths, refs, orders, predictions = generate(config, root, device, args.repeats, meta)
    score(root, out, paths, refs, orders, predictions, device, meta)
    plot_results(out, meta)
    print(out)


if __name__ == "__main__":
    main()
