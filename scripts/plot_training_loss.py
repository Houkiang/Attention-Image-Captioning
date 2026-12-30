"""从正式训练日志与最佳检查点绘制中文论文损失曲线。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import torch


ROOT = Path(__file__).resolve().parents[1]
MODELS = (("baseline", "全局池化", "#246699"), ("attention", "空间注意力", "#AE4B20"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "outputs/checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/figures")
    args = parser.parse_args()

    available = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"):
        if family in available:
            plt.rcParams["font.family"] = family
            break
    else:
        raise RuntimeError("绘制中文图表需要中文字体，例如 Noto Sans CJK SC。")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(9.2, 3.75), width_ratios=(1.25, 1))
    fig.subplots_adjust(left=.083, right=.982, top=.86, bottom=.29, wspace=.31)
    runs = []
    for name, label, color in MODELS:
        history = json.loads((args.checkpoint_dir / f"{name}_history.json").read_text("utf-8"))
        state = torch.load(args.checkpoint_dir / f"{name}_best.pt", weights_only=True, map_location="cpu")
        epoch = state["epoch"]
        if ([row["epoch"] for row in history] != list(range(1, len(history) + 1))
                or state["model"] != name or not 1 <= epoch <= len(history)
                or history[epoch - 1]["val_loss"] != state["val_loss"]):
            raise ValueError(f"{name} 的轮次或最佳检查点与日志不一致")
        runs.append((history, epoch, label, color))

    start = min(30, *(epoch for _, epoch, _, _ in runs))
    for history, best, label, color in runs:
        epochs = [row["epoch"] for row in history]
        train = [row["train_loss"] for row in history]
        val = [row["val_loss"] for row in history]
        full.plot(epochs, train, color=color, linestyle="--")
        full.plot(epochs, val, color=color)
        zoom.plot(epochs[start - 1:], val[start - 1:], color=color)
        for axis in (full, zoom):
            axis.plot(best, val[best - 1], marker="o", color=color, markeredgecolor="white", ms=7)
        zoom.annotate(f"第 {best} 轮  {val[best - 1]:.4f}", (best, val[best - 1]),
                      xytext=(0, -9 if label == "全局池化" else 26), textcoords="offset points",
                      va="top" if label == "全局池化" else "bottom", ha="center", color=color)

    full.set_title("（a）训练与验证损失", loc="left")
    zoom.set_title(f"（b）第 {start} 轮起的验证损失", loc="left")
    zoom.margins(y=.31)
    full.set_ylabel("每个有效 token 的平均交叉熵")
    for axis in (full, zoom):
        axis.grid(axis="y", color="#DFE4E7", linewidth=.7)
        axis.set_xlabel("训练轮次")
    legend = [Line2D([], [], color=color, label=label) for _, label, color in MODELS]
    legend.extend([Line2D([], [], color=".25", ls="--", label="训练集"),
                   Line2D([], [], color=".25", label="验证集"),
                   Line2D([], [], color=".25", ls="none", marker="o", label="最佳检查点")])
    fig.legend(handles=legend, loc="lower center", frameon=False, ncols=5)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.output_dir / f"training_loss.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
