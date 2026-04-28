"""
多实验对比工具：从 runs/ 目录加载所有实验结果，进行横向对比并生成可视化图表。

使用方法：
  from Utils.compare_experiments import load_all_results, plot_dataset_comparison
  results = load_all_results("runs")
  plot_dataset_comparison(results, metric="f1_score")

  # 对比不同 seed 的稳定性
  plot_seed_variance(results)

  # 对比不同划分策略
  plot_split_strategy(results)
"""

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# =============================================================================
# 配色与样式
# =============================================================================
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 11

PALETTE = [
    "#4C78A8", "#F58518", "#54A24B", "#E45756",
    "#72B7BA", "#9D7660", "#B279A2", "#FAB428",
    "#636363", "#58D9F9",
]
METRIC_COLORS = {"f1_score": "#54A24B", "nmi": "#E45756", "jaccard": "#72B7BA"}


# =============================================================================
# 1. 加载所有实验结果
# =============================================================================
def load_all_results(runs_dir="runs", require_final_metrics=True):
    """
    递归扫描 runs_dir，加载所有包含 final_metrics.json 的实验目录。

    Returns:
        list[dict]: 每个元素是一个实验的配置+指标 dict，
                    额外包含 "run_dir" 和 "run_name" 字段。
    """
    results = []
    pattern = os.path.join(runs_dir, "*/final_metrics.json")
    for fp in glob.glob(pattern):
        run_dir = os.path.dirname(fp)

        try:
            with open(fp, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        config = {}
        config_path = os.path.join(run_dir, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                try:
                    config = json.load(f)
                except json.JSONDecodeError:
                    pass

        split_info = {}
        split_path = os.path.join(run_dir, "split_info.json")
        if os.path.exists(split_path):
            with open(split_path, "r", encoding="utf-8") as f:
                try:
                    split_info = json.load(f)
                except json.JSONDecodeError:
                    pass

        entry = {
            **config,
            **metrics,
            **split_info,
            "run_dir": run_dir,
            "run_name": os.path.basename(run_dir),
        }
        results.append(entry)

    results.sort(key=lambda x: x.get("run_name", ""))
    return results


def load_metrics_series(run_dir):
    """
    加载单个实验的 metrics.jsonl，返回结构化数据。

    Returns:
        dict: {"append_return": [(step, value), ...], "remove_return": [...], ...}
    """
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    series = defaultdict(list)
    if not os.path.exists(metrics_path):
        return series

    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                step = r.get("step", 0)
                mtype = r.get("type", "unknown")
                value = r.get("value", 0)
                series[mtype].append((step, value))
            except json.JSONDecodeError:
                continue
    return series


# =============================================================================
# 2. 基础统计
# =============================================================================
def summary_table(results, metrics=None):
    """
    打印实验结果汇总表。

    Args:
        results: load_all_results() 返回的列表
        metrics: 要展示的指标，默认 ["f1_score", "nmi", "jaccard"]
    """
    if not results:
        print("No results found.")
        return

    if metrics is None:
        metrics = ["f1_score", "nmi", "jaccard"]

    print(f"{'Dataset':<12} {'Seed':<6} {'TS':<4} {'VS':<4} {'F1':>8} {'NMI':>8} {'JAC':>8}  Run Name")
    print("-" * 100)
    for r in results:
        ds = r.get("dataset", "?")
        seed = r.get("seed", "?")
        ts = r.get("train_size", "?")
        vs = r.get("valid_size", "?")
        vals = {m: r.get(m, float("nan")) for m in metrics}
        row = (f"{ds:<12} {str(seed):<6} {str(ts):<4} {str(vs):<4} "
               + " ".join(f"{vals[m]:>8.4f}" for m in metrics)
               + f"  {r.get('run_name', '')}")
        print(row)

    # 汇总统计
    for m in metrics:
        vals = [r.get(m, float("nan")) for r in results]
        vals = [v for v in vals if not np.isnan(v)]
        if vals:
            print(f"\n  {m}: mean={np.mean(vals):.4f}  std={np.std(vals):.4f}  "
                  f"min={np.min(vals):.4f}  max={np.max(vals):.4f}")


# =============================================================================
# 3. 各数据集指标对比（分组柱状图）
# =============================================================================
def plot_dataset_comparison(results, metric="f1_score", save_path=None,
                            figsize=None):
    """
    按数据集分组的指标柱状图。

    每个数据集一个组，组内不同 bar 对应不同 seed。

    Args:
        results: 实验结果列表
        metric: "f1_score" | "nmi" | "jaccard"
        save_path: 保存路径
    """
    if not results:
        print("[compare] No results to plot.")
        return

    # 按 dataset 分组
    by_dataset = defaultdict(list)
    for r in results:
        by_dataset[r.get("dataset", "unknown")].append(r)

    datasets = sorted(by_dataset.keys())
    n_datasets = len(datasets)
    if n_datasets == 0:
        return

    # 每个 dataset 内按 seed 排序
    for ds in datasets:
        by_dataset[ds].sort(key=lambda x: x.get("seed", 0))

    max_seeds = max(len(v) for v in by_dataset.values())
    if figsize is None:
        figsize = (max(8, n_datasets * 2.5), 5)

    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(n_datasets)
    width = 0.65 / max(1, max_seeds)

    for i, seed in enumerate(sorted(set(r.get("seed") for r in results))):
        vals = []
        for ds in datasets:
            match = [r[metric] for r in by_dataset[ds] if r.get("seed") == seed]
            vals.append(match[0] if match else 0)
        offset = (i - max_seeds / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=f"seed={seed}",
                      color=PALETTE[i % len(PALETTE)], alpha=0.85,
                      edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xlabel("Dataset")
    ax.set_title(f"{metric.replace('_', ' ').title()} across Datasets", fontsize=13, fontweight="bold")
    if max_seeds > 1:
        ax.legend(fontsize=9, loc="upper right", ncol=min(2, max_seeds))
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[compare] Saved: {save_path}")
    plt.close()


# =============================================================================
# 4. Seed 方差对比（误差棒图）
# =============================================================================
def plot_seed_variance(results, metrics=None, save_path=None, figsize=None):
    """
    对比不同 (dataset, train_size) 组合下，不同 seed 的结果方差。

    每个组显示 mean ± std 误差棒。

    Args:
        results: 实验结果列表
        metrics: 指标列表，默认 ["f1_score", "nmi", "jaccard"]
        save_path: 保存路径
    """
    if metrics is None:
        metrics = ["f1_score", "nmi", "jaccard"]

    if not results:
        print("[compare] No results to plot.")
        return

    # 按 (dataset, train_size) 分组
    grouped = defaultdict(list)
    for r in results:
        key = (r.get("dataset", "?"), r.get("train_size", "?"))
        grouped[key].append(r)

    n_groups = len(grouped)
    if n_groups == 0:
        return

    labels = [f"{ds}\n(ts={ts})" for (ds, ts) in sorted(grouped.keys())]
    n_metrics = len(metrics)

    if figsize is None:
        figsize = (max(8, n_groups * 2.2), 3.5 * n_metrics)

    fig, axes = plt.subplots(
        n_metrics, 1, figsize=figsize,
        sharex=True,
    )
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        group_keys = sorted(grouped.keys())
        means, stds = [], []
        valid_labels = []

        for key in group_keys:
            vals = [r.get(metric, float("nan")) for r in grouped[key]]
            vals = [v for v in vals if not np.isnan(v)]
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals) if len(vals) > 1 else 0)
                valid_labels.append(f"{key[0]}\n(ts={key[1]})")
            else:
                means.append(0)
                stds.append(0)
                valid_labels.append(f"{key[0]}\n(ts={key[1]})")

        x = np.arange(len(means))
        color = METRIC_COLORS.get(metric, "#4C78A8")
        bars = ax.bar(x, means, color=color, alpha=0.75, width=0.55,
                      edgecolor="white", linewidth=0.5, label=metric)
        if any(s > 0 for s in stds):
            ax.errorbar(x, means, yerr=stds, fmt="none",
                       color="#333333", capsize=4, linewidth=1.5, zorder=5)

        for bar, val in zip(bars, means):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(stds) * 0.05 + 0.02,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
        ax.yaxis.grid(True, linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9, loc="upper right")

    ax.set_xticks(x)
    ax.set_xticklabels(valid_labels, fontsize=9)
    fig.suptitle("Metric Comparison with Seed Variance (mean ± std)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[compare] Saved: {save_path}")
    plt.close()


# =============================================================================
# 5. 训练超参敏感性分析
# =============================================================================
def plot_hyperparam_sensitivity(results, param_name, metric="f1_score",
                                 save_path=None):
    """
    绘制某个超参数对指标的影响曲线。

    Args:
        results: 实验结果列表
        param_name: 超参数名，如 "alpha", "train_size", "k"
        metric: 要观察的指标
        save_path: 保存路径
    """
    if not results:
        print("[compare] No results to plot.")
        return

    by_param = defaultdict(list)
    for r in results:
        key = r.get(param_name)
        if key is not None:
            by_param[key].append(r.get(metric, float("nan")))

    if len(by_param) <= 1:
        print(f"[compare] Not enough variation in {param_name}.")
        return

    sorted_keys = sorted(by_param.keys(), key=lambda x: float(x) if x is not None else 0)
    means = [np.mean([v for v in by_param[k] if not np.isnan(v)]) for k in sorted_keys]
    stds = [np.std([v for v in by_param[k] if not np.isnan(v)]) if len([v for v in by_param[k] if not np.isnan(v)]) > 1 else 0
            for k in sorted_keys]
    counts = [len([v for v in by_param[k] if not np.isnan(v)]) for k in sorted_keys]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x_vals = [float(k) for k in sorted_keys]
    color = METRIC_COLORS.get(metric, "#4C78A8")
    ax.plot(x_vals, means, color=color, linewidth=2, marker="o", markersize=6)
    if any(s > 0 for s in stds):
        ax.fill_between(x_vals,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.15, color=color)

    for i, (x, y, c) in enumerate(zip(x_vals, means, counts)):
        ax.annotate(f"n={c}", (x, y),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color="gray")

    ax.set_xlabel(param_name, fontsize=12)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(f"Sensitivity: {param_name} vs {metric}", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[compare] Saved: {save_path}")
    plt.close()


# =============================================================================
# 6. 三指标综合雷达图
# =============================================================================
def plot_metrics_radar(results, save_path=None):
    """
    为每个实验绘制 F1/NMI/Jaccard 雷达图。

    Args:
        results: 实验结果列表（最多 6 个实验）
        save_path: 保存路径
    """
    if not results:
        return

    results = results[:6]  # 最多 6 个

    categories = ["F1-score", "NMI", "Jaccard"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    figsize = (4 * len(results), 4)
    fig, axes = plt.subplots(1, len(results), figsize=figsize,
                             subplot_kw=dict(polar=True))
    if len(results) == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        values = [
            r.get("f1_score", 0),
            r.get("nmi", 0),
            r.get("jaccard", 0),
        ]
        values += values[:1]
        color = PALETTE[0]
        ax.plot(angles, values, color=color, linewidth=2)
        ax.fill(angles, values, color=color, alpha=0.15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=9)
        ax.set_ylim(0, 1)
        run_name = r.get("run_name", "?")
        ax.set_title(run_name[:30], fontsize=9, pad=10)

    fig.suptitle("Metrics Radar", fontsize=13, fontweight="bold", y=1.05)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"[compare] Saved: {save_path}")
    plt.close()


# =============================================================================
# 7. 生成对比报告
# =============================================================================
def generate_comparison_report(runs_dir="runs", output_dir=None):
    """
    为 runs_dir 下的所有实验生成完整的对比报告。

    Args:
        runs_dir: 实验根目录
        output_dir: 报告输出目录，默认 runs_dir/comparison/
    """
    if output_dir is None:
        output_dir = os.path.join(runs_dir, "comparison")
    os.makedirs(output_dir, exist_ok=True)

    results = load_all_results(runs_dir)
    if not results:
        print(f"[compare] No results found in {runs_dir}")
        return

    # 1. 打印汇总表
    print("\n" + "=" * 100)
    print("EXPERIMENT COMPARISON SUMMARY")
    print("=" * 100)
    summary_table(results)

    # 2. 按数据集的 F1 柱状图
    plot_dataset_comparison(
        results, metric="f1_score",
        save_path=os.path.join(output_dir, "dataset_f1_comparison.png"),
    )
    plot_dataset_comparison(
        results, metric="nmi",
        save_path=os.path.join(output_dir, "dataset_nmi_comparison.png"),
    )
    plot_dataset_comparison(
        results, metric="jaccard",
        save_path=os.path.join(output_dir, "dataset_jac_comparison.png"),
    )

    # 3. Seed 方差图
    plot_seed_variance(
        results,
        save_path=os.path.join(output_dir, "seed_variance.png"),
    )

    # 4. 雷达图
    plot_metrics_radar(
        results,
        save_path=os.path.join(output_dir, "metrics_radar.png"),
    )

    # 5. 保存汇总 JSON
    summary_path = os.path.join(output_dir, "all_results.json")
    # 移除不可序列化的字段
    clean_results = []
    for r in results:
        clean = {k: v for k, v in r.items()
                 if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
        clean_results.append(clean)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(clean_results, f, indent=2, ensure_ascii=False)
    print(f"\n[compare] Saved summary: {summary_path}")
    print(f"[compare] All charts saved to: {output_dir}/")
