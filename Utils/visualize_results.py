"""
单实验可视化工具：绘制训练过程曲线和最终测试指标图。

使用方法：
  from Utils.visualize_results import plot_test_metrics_bar, plot_rl_returns, plot_encoder_losses

  # 测试完成后
  plot_test_metrics_bar(f1=0.48, nmi=0.24, jac=0.35, save_path="runs/xxx/figures/test_metrics.png")

  # 或从 metrics.jsonl 自动绘图
  plot_rl_returns("runs/xxx/metrics.jsonl", save_dir="runs/xxx/figures/")
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无头环境，不需要 DISPLAY
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# 设置中文字体（如果可用）
try:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 11


# =============================================================================
# 配色方案
# =============================================================================
COLOR_APPEND = "#4C78A8"   # 蓝色
COLOR_REMOVE = "#F58518"   # 橙色
COLOR_F1     = "#54A24B"   # 绿色
COLOR_NMI    = "#E45756"   # 红色
COLOR_JAC    = "#72B7BA"   # 青色
COLOR_LOSS   = "#9D7660"   # 棕色


# =============================================================================
# 1. 测试指标柱状图
# =============================================================================
def plot_test_metrics_bar(f1, nmi, jac, save_path=None,
                          title=None):
    """
    绘制 F1 / NMI / Jaccard 三个指标的柱状图。

    Args:
        f1, nmi, jac: float，指标值（0~1）
        save_path: 保存路径，如 "runs/xxx/figures/test_metrics.png"
        title: 图表标题
    """
    fig, ax = plt.subplots(figsize=(6, 4.5))

    metrics = {"F1-score": f1, "NMI": nmi, "Jaccard": jac}
    colors = [COLOR_F1, COLOR_NMI, COLOR_JAC]
    bars = ax.bar(list(metrics.keys()), list(metrics.values()),
                  color=colors, width=0.5, edgecolor="white", linewidth=0.8)

    # 在柱顶标注数值
    for bar, val in zip(bars, metrics.values()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=12, fontweight="bold",
        )

    ax.set_ylim(0, max(1.0, max(metrics.values()) * 1.15))
    ax.set_ylabel("Score")
    ax.set_title(title or "Test Set Evaluation Metrics", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[visualize] Saved: {save_path}")
    plt.close()


# =============================================================================
# 2. RL Return 收敛曲线
# =============================================================================
def plot_rl_returns(metrics_jsonl_path, save_path=None,
                    window=10):
    """
    从 metrics.jsonl 读取 RL return 数据，绘制 append/remove 收敛曲线。

    Args:
        metrics_jsonl_path: metrics.jsonl 文件路径
        save_path: 保存路径
        window: 滑动平均窗口大小
    """
    if not os.path.exists(metrics_jsonl_path):
        print(f"[visualize] metrics.jsonl not found: {metrics_jsonl_path}")
        return

    append_returns, remove_returns = [], []
    steps_append, steps_remove = [], []

    with open(metrics_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            step = record.get("step", 0)
            mtype = record.get("type", "")
            value = record.get("value", 0)

            if "append_return" in mtype:
                steps_append.append(step)
                append_returns.append(value)
            elif "remove_return" in mtype:
                steps_remove.append(step)
                remove_returns.append(value)

    if not append_returns and not remove_returns:
        print(f"[visualize] No return data found in {metrics_jsonl_path}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    def _smooth(values, w):
        if len(values) < w:
            return values
        arr = np.array(values, dtype=float)
        return np.convolve(arr, np.ones(w) / w, mode="valid").tolist()

    def _plot_single(ax, steps, values, color, label):
        if not values:
            return
        ax.plot(steps, values, alpha=0.25, color=color, linewidth=0.8)
        smoothed = _smooth(values, window)
        offset = len(values) - len(smoothed)
        ax.plot(steps[offset:], smoothed, color=color, linewidth=1.8,
                label=f"{label} (smoothed, window={window})")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.set_title(label)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    _plot_single(axes[0], steps_append, append_returns, COLOR_APPEND, "APPEND Agent")
    _plot_single(axes[1], steps_remove, remove_returns, COLOR_REMOVE, "REMOVE Agent")

    fig.suptitle("RL Training: Episode Returns", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[visualize] Saved: {save_path}")
    plt.close()


# =============================================================================
# 3. Encoder Loss 曲线
# =============================================================================
def plot_encoder_losses(console_log_path, save_path=None):
    """
    从 console.log 中提取 encoder training loss，绘制收敛曲线。

    Args:
        console_log_path: console.log 文件路径
        save_path: 保存路径
    """
    if not os.path.exists(console_log_path):
        print(f"[visualize] console.log not found: {console_log_path}")
        return

    losses, epochs = [], []
    with open(console_log_path, "r", encoding="utf-8") as f:
        for line in f:
            # 匹配 "Epoch X/100: ... loss=Y.YYY"
            if "Epoch " in line and "loss=" in line:
                try:
                    # 提取 loss
                    loss_part = line.split("loss=")[-1].strip()
                    loss_val = float(loss_part.split()[0].rstrip("]"))
                    # 提取 epoch
                    epoch_part = line.split("Epoch ")[-1].split("/")[0].strip()
                    epoch_val = int(epoch_part)
                    epochs.append(epoch_val)
                    losses.append(loss_val)
                except (ValueError, IndexError):
                    continue

    if not losses:
        print(f"[visualize] No encoder loss data found in {console_log_path}")
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, losses, color=COLOR_LOSS, linewidth=1.5, marker="o", markersize=3)
    ax.set_xlabel("Encoder Epoch")
    ax.set_ylabel("Triplet Loss")
    ax.set_title("Encoder Training: Triplet Loss Curve", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 标注最小 loss
    min_idx = int(np.argmin(losses))
    ax.annotate(
        f"min={losses[min_idx]:.4f}",
        xy=(epochs[min_idx], losses[min_idx]),
        xytext=(10, 10), textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=9, color="gray",
    )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[visualize] Saved: {save_path}")
    plt.close()


# =============================================================================
# 4. 训练过程综合图（encoder loss + RL returns）
# =============================================================================
def plot_training_summary(run_dir, save_path=None):
    """
    为一个实验目录自动生成综合训练图。

    Args:
        run_dir: 实验目录，如 "runs/20260427_143052_cora_seed42_ts7_vs0/"
        save_path: 保存路径，默认 run_dir/figures/training_summary.png
    """
    if save_path is None:
        save_path = os.path.join(run_dir, "figures", "training_summary.png")

    console_log = os.path.join(run_dir, "console.log")
    metrics_jsonl = os.path.join(run_dir, "metrics.jsonl")
    fig_dir = os.path.join(run_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    fig = plt.figure(figsize=(14, 4))

    # 子图 1: Encoder loss
    ax1 = fig.add_subplot(1, 3, 1)
    _plot_encoder_loss_sub(ax1, console_log, metrics_jsonl)

    # 子图 2: APPEND return
    ax2 = fig.add_subplot(1, 3, 2)
    _plot_return_sub(ax2, metrics_jsonl, "append_return", "APPEND Agent", COLOR_APPEND)

    # 子图 3: REMOVE return
    ax3 = fig.add_subplot(1, 3, 3)
    _plot_return_sub(ax3, metrics_jsonl, "remove_return", "REMOVE Agent", COLOR_REMOVE)

    # 从 config 读取实验名
    config_path = os.path.join(run_dir, "config.json")
    title = run_dir
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        title = (f"{cfg.get('dataset', '')} | "
                 f"seed={cfg.get('seed', '')} | "
                 f"ts={cfg.get('train_size', '')}")

    fig.suptitle(f"Training Summary: {title}", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[visualize] Saved: {save_path}")
    plt.close()


def _plot_encoder_loss_sub(ax, console_log_path, metrics_jsonl_path=None):
    losses, epochs = [], []
    if metrics_jsonl_path and os.path.exists(metrics_jsonl_path):
        with open(metrics_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("type") != "encoder_loss":
                    continue
                value = float(record.get("value", 0))
                if not np.isfinite(value):
                    continue
                epochs.append(record.get("step", len(epochs) + 1))
                losses.append(value)

    if os.path.exists(console_log_path):
        with open(console_log_path, "r", encoding="utf-8") as f:
            for line in f:
                if losses:
                    break
                if "Epoch " in line and "loss=" in line:
                    try:
                        loss_val = float(line.split("loss=")[-1].strip().split()[0].rstrip("]"))
                        if not np.isfinite(loss_val):
                            continue
                        epoch_val = int(line.split("Epoch ")[-1].split("/")[0].strip())
                        epochs.append(epoch_val)
                        losses.append(loss_val)
                    except (ValueError, IndexError):
                        continue
    if losses:
        ax.plot(epochs, losses, color=COLOR_LOSS, linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Encoder Loss")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Encoder Loss")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_return_sub(ax, metrics_jsonl_path, metric_type, label, color):
    steps, values = [], []
    if os.path.exists(metrics_jsonl_path):
        with open(metrics_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if metric_type in r.get("type", ""):
                        value = float(r.get("value", 0))
                        if not np.isfinite(value):
                            continue
                        steps.append(r.get("step", 0))
                        values.append(value)
                except json.JSONDecodeError:
                    continue
    if values:
        # 滑动平均
        window = min(20, max(1, len(values) // 10))
        smoothed = np.convolve(values, np.ones(window)/window, mode="valid").tolist()
        offset = len(values) - len(smoothed)
        ax.plot(steps, values, alpha=0.2, color=color, linewidth=0.5)
        ax.plot(steps[offset:], smoothed, color=color, linewidth=1.5,
                label=f"{label} (w={window})")
        ax.legend(fontsize=8)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.set_title(label)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =============================================================================
# 5. 社区规模分布（可选）
# =============================================================================
def plot_community_size_distribution(communities, save_path=None):
    """
    绘制真实社区的规模分布直方图。

    Args:
        communities: list[list[int]]，社区列表
        save_path: 保存路径
    """
    sizes = [len(c) for c in communities]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax1 = axes[0]
    ax1.hist(sizes, bins=30, color=COLOR_APPEND, edgecolor="white", alpha=0.85)
    ax1.set_xlabel("Community Size (#nodes)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Community Size Distribution")
    ax1.axvline(np.mean(sizes), color=COLOR_REMOVE, linestyle="--",
                linewidth=1.5, label=f"mean={np.mean(sizes):.1f}")
    ax1.legend()
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = axes[1]
    ax2.boxplot(sizes, vert=True, patch_artist=True,
                boxprops=dict(facecolor=COLOR_APPEND, alpha=0.6))
    ax2.set_ylabel("Community Size")
    ax2.set_title("Community Size Box Plot")
    ax2.set_xticklabels(["Communities"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[visualize] Saved: {save_path}")
    plt.close()
