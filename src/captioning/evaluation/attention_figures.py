"""从逐字注意力记录生成论文插图与离线浏览器。"""
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from captioning.training.features import ImageDataset, file_sha256


CASES = {
    "2073": ("花朵", "树枝", "天空"),
    "2046": ("猫", "站在", "黑板"),
    "2359": ("女子", "坐在", "桌上"),
}


def paper_figure(root, out, cases):
    os.environ.setdefault("MPLCONFIGDIR", str(root / "outputs/pretrained/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import PercentFormatter

    names = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in names), "sans-serif")
    plt.rcParams.update({"font.family": font, "pdf.fonttype": 42, "text.color": "#18344A"})
    fig, axes = plt.subplots(3, 4, figsize=(10, 8.7))
    fig.subplots_adjust(left=.032, right=.968, bottom=.106, top=.896, wspace=.08, hspace=.31)
    fig.text(.048, .956, "逐字生成时的空间注意力", fontsize=18, weight="bold")
    fig.text(.95, .956, "视觉注意力模型   /   NR3 解码", fontsize=11, ha="right")
    norm = Normalize(0, .20, clip=True)
    cmap = plt.get_cmap("inferno")
    stats = []
    for i, (image_id, phrases) in enumerate(CASES.items()):
        image, row, attn = cases[image_id]
        for j, ax in enumerate(axes[i]):
            ax.set_axis_off()
            ax.imshow(image, extent=(0, 7, 7, 0))
            if j == 0:
                ax.set_title(f"Val {image_id}   ·   事实 {row['fact']} 分", fontsize=11)
                continue
            phrase = phrases[j-1]
            start = row["text"].index(phrase)
            weights = attn[start:start+len(phrase)].mean(0)
            y, x = np.unravel_index(weights.argmax(), weights.shape)
            peak = float(weights.max())
            stats.append({"path": row["path"], "phrase": phrase, "start_zero_based": int(start),
                          "peak_row": int(y+1), "peak_column": int(x+1), "peak": peak})
            ax.imshow(weights, cmap=cmap, norm=norm, alpha=.62, extent=(0, 7, 7, 0),
                      interpolation="bilinear", interpolation_stage="data")
            for color, width in (("#172134", 2.4), ("white", 1.3)):
                ax.add_patch(Rectangle((x+.025, y+.025), .95, .95, fill=False,
                                       edgecolor=color, linewidth=width))
            ax.set_title(f"“{phrase}”   {peak:.1%}", fontsize=11)
    cax = fig.add_axes([.05, .055, .34, .014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=np.linspace(0,.2,5), format=PercentFormatter(1, 0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9, length=0)
    fig.text(.44, .057, "左列为模型输入。白框标出词内各字平均权重最高的网格。", fontsize=10)
    fig.text(.44, .031, "百分比为该格权重。所有叠图共用同一色标。", fontsize=10)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"attention_cases.{ext}", dpi=210)
    plt.close(fig)
    (out / "phrases.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return cmap(np.linspace(0, 1, 256), bytes=True)[:, :3].tolist()


def render(root, out):
    rows = [json.loads(s) for s in (out / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    with np.load(out / "weights.npz") as data:
        weights, offsets = data["attention"], data["offsets"]
    if not np.array_equal(np.diff(offsets), [len(r["text"]) for r in rows]):
        raise ValueError("字符数量与权重数量不匹配")
    inputs = ImageDataset(rows, root)
    mean, std = np.array(inputs.transform.mean), np.array(inputs.transform.std)
    items, cases, case_images = {}, {}, {}
    for i, row in enumerate(rows):
        key = Path(row["path"]).stem
        attn = weights[offsets[i]:offsets[i+1]]
        if key not in items:
            if file_sha256(root / row["path"]) != row["sha256"]:
                raise ValueError(f"原图与特征缓存不同 {row['path']}")
            # 对训练管线的实际输入做反归一化，EXIF、缩放和中心裁剪与特征提取一致。
            tensor = inputs[i].permute(1, 2, 0).numpy()
            image = np.rint((tensor * std + mean).clip(0, 1)*255).astype("uint8")
            if key in CASES:
                case_images[key] = image
            buf = io.BytesIO()
            Image.fromarray(image).save(buf, format="PNG", compress_level=2)
            items[key] = {"id": key, "image": base64.b64encode(buf.getvalue()).decode()}
        if key in CASES and row["mode"] == "nr3":
            cases[key] = case_images[key], row, attn
        items[key][row["mode"]] = {
            "text": row["text"], "fact": row["fact"], "steps": row["steps"],
            "weights": base64.b64encode(attn.astype("<f4").tobytes()).decode(),
        }
    palette = paper_figure(root, out, cases)
    template = Path(__file__).with_name("attention_template.html").read_text(encoding="utf-8")
    payload = json.dumps(list(items.values()), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    html = template.replace("__PALETTE__", json.dumps(palette)).replace("__DATA__", payload)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"图表与离线页已生成，共 {len(items)} 张图片，保存至 {out}")
