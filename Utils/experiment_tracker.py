"""
Experiment Tracker - 统一管理每次实验的输出、配置与结果。

每个实验自动创建独立目录 runs/YYYYMMDD_HHMMSS_dataset_seed_tsX_vsY/，包含：
  - config.json      : 本次实验的所有超参
  - split_info.json  : train/valid/test 社区索引
  - final_metrics.json: 最终 F1/NMI/Jaccard
  - metrics.jsonl    : 每轮 iteration 的 RL return 等训练过程指标
  - console.log      : 终端输出的完整副本
  - git_diff.patch    : 本次运行的代码 diff（如有 git）
  - ckpt/            : 本次实验的模型权重
  - figures/         : 可视化图表

用法：
  from Utils.experiment_tracker import ExperimentTracker
  tracker = ExperimentTracker(args)
  tracker.save_split_info(train_idx, valid_idx, test_idx)

  # 训练中记录每轮 return
  tracker.log_metric(episode, "append_return", value)
  tracker.log_metric(episode, "remove_return", value)

  # 测试后保存最终指标
  tracker.save_final_metrics(f1, nmi, jac)

  # 获取实验目录（用于 CKPT 路径拼接）
  ckpt_dir = tracker.get_ckpt_dir()
"""

import datetime
import json
import os
import subprocess
import sys
import shutil
from pathlib import Path
from contextlib import contextmanager


class ExperimentTracker:
    """实验追踪器：为每次实验创建独立目录，自动保存配置、指标和日志。"""

    def __init__(self, args, run_base_dir=None):
        """
        Args:
            args: argparse.Namespace，包含所有实验参数
            run_base_dir: 实验根目录，默认 "runs/"
        """
        self.args = args
        self.base_dir = getattr(args, "runs_dir", None) or run_base_dir or "runs"

        custom_run_name = (getattr(args, "run_name", "") or "").strip()
        if custom_run_name:
            self.run_name = custom_run_name.replace(os.sep, "_")
            if os.altsep:
                self.run_name = self.run_name.replace(os.altsep, "_")
        else:
            # 生成时间戳目录名
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            split_str = f"ts{args.train_size}_vs{args.valid_size}"
            self.run_name = (
                f"{timestamp}_"
                f"{args.dataset}_"
                f"seed{args.seed}_"
                f"{split_str}"
            )
        self.run_dir = os.path.join(self.base_dir, self.run_name)

        # 创建目录结构
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.get_ckpt_dir(), exist_ok=True)
        os.makedirs(self.get_figures_dir(), exist_ok=True)

        # 保存配置
        self._save_config()

        # 尝试保存 git diff
        self._save_git_diff()

        # 日志重定向
        self._old_stdout = None
        self._log_file = None
        self._start_log_redirect()

        print(f"[ExperimentTracker] Run directory: {self.run_dir}")
        print(f"[ExperimentTracker] Run name: {self.run_name}")

    # ------------------------------------------------------------------ 配置保存
    def _save_config(self):
        """将 argparse.Namespace 转为 dict 并保存为 JSON。"""
        config = {}
        for k, v in vars(self.args).items():
            if k.startswith("_"):
                continue
            # argparse 有些参数是 "store_true" 的 action，转为 bool
            if isinstance(v, bool) or v is None:
                config[k] = v
            elif isinstance(v, (int, float, str, list, dict)):
                config[k] = v
            else:
                config[k] = str(v)

        path = os.path.join(self.run_dir, "config.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"[ExperimentTracker] Saved config.json")

    # ------------------------------------------------------------------ git diff
    def _save_git_diff(self):
        """尝试保存当前代码的 git diffpatch。"""
        try:
            # 检查是否是 git 仓库
            git_dir = self._find_git_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            if git_dir is None:
                return

            diff = subprocess.run(
                ["git", "diff", "HEAD"],
                capture_output=True,
                text=True,
                cwd=git_dir,
            )
            if diff.stdout and diff.stdout.strip():
                path = os.path.join(self.run_dir, "git_diff.patch")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(f"Git diff vs HEAD\n")
                    f.write(f"Repository: {git_dir}\n")
                    f.write(f"Saved at: {datetime.datetime.now().isoformat()}\n")
                    f.write("-" * 60 + "\n")
                    f.write(diff.stdout)
                print(f"[ExperimentTracker] Saved git_diff.patch")
            else:
                # 可能有 staged changes
                diff_staged = subprocess.run(
                    ["git", "diff", "--cached"],
                    capture_output=True, text=True, cwd=git_dir,
                )
                if diff_staged.stdout and diff_staged.stdout.strip():
                    path = os.path.join(self.run_dir, "git_diff.patch")
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(f"Git diff (staged) vs HEAD\n")
                        f.write(diff_staged.stdout)
                    print(f"[ExperimentTracker] Saved git_diff.patch (staged)")
        except FileNotFoundError:
            # git 命令不存在
            pass
        except Exception:
            # 其他错误静默跳过
            pass

    @staticmethod
    def _find_git_root(start):
        """从 start 向上找 .git 目录。"""
        current = os.path.abspath(start)
        for _ in range(20):  # 最多向上 20 层
            if os.path.isdir(os.path.join(current, ".git")):
                return current
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        return None

    # ------------------------------------------------------------------ 日志重定向
    def _start_log_redirect(self):
        """开始将 stdout 重定向到 console.log 文件。"""
        self._old_stdout = sys.stdout
        self._log_file = open(
            os.path.join(self.run_dir, "console.log"),
            "w",
            encoding="utf-8",
            buffering=1,
        )
        sys.stdout = TeeWriter(self._old_stdout, self._log_file)
        print(f"[ExperimentTracker] stdout -> console.log")

    def flush_logs(self):
        """手动刷新日志缓冲区（在关键节点调用）。"""
        if self._log_file:
            self._log_file.flush()
        if self._old_stdout:
            self._old_stdout.flush()

    def stop_log_redirect(self):
        """停止日志重定向，恢复原始 stdout。"""
        if self._old_stdout is not None:
            sys.stdout = self._old_stdout
            self._old_stdout = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        print(f"[ExperimentTracker] stdout restored")

    # ------------------------------------------------------------------ 划分信息
    def save_split_info(self, train_idx, valid_idx, test_idx):
        """
        保存 train/valid/test 社区索引。

        Args:
            train_idx, valid_idx, test_idx: list[int]，社区索引
        """
        path = os.path.join(self.run_dir, "split_info.json")
        info = {
            "train_idx": train_idx,
            "valid_idx": valid_idx,
            "test_idx": test_idx,
            "train_size": len(train_idx),
            "valid_size": len(valid_idx),
            "test_size": len(test_idx),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        print(f"[ExperimentTracker] Saved split_info.json")

    # ------------------------------------------------------------------ 训练过程指标
    def log_metric(self, step, metric_type, value):
        """
        追加一行指标到 metrics.jsonl。

        metrics.jsonl 每行是一个 JSON 对象：
        {"step": int, "type": str, "value": float, "timestamp": str}

        Args:
            step: 训练 step / episode / epoch 编号
            metric_type: 指标类型名，如 "append_return", "encoder_loss", "valid_f1"
            value: 指标数值
        """
        path = os.path.join(self.run_dir, "metrics.jsonl")
        record = {
            "step": step,
            "type": metric_type,
            "value": float(value),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_metrics(self, step, metrics_dict):
        """
        批量追加多条指标。

        Args:
            step: 训练 step 编号
            metrics_dict: dict，如 {"f1": 0.5, "nmi": 0.3, "return": 2.1}
        """
        for k, v in metrics_dict.items():
            self.log_metric(step, k, v)

    # ------------------------------------------------------------------ 最终指标
    def save_final_metrics(self, f1, nmi, jac):
        """
        保存最终测试/评估指标。

        Args:
            f1, nmi, jac: float，最终的 F1-score, NMI, Jaccard
        """
        path = os.path.join(self.run_dir, "final_metrics.json")
        metrics = {
            "f1_score": float(f1),
            "nmi": float(nmi),
            "jaccard": float(jac),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"[ExperimentTracker] Saved final_metrics.json")

    # ------------------------------------------------------------------ 路径访问器
    def get_run_dir(self):
        """返回实验根目录路径。"""
        return self.run_dir

    def get_run_name(self):
        """返回实验名称（目录名）。"""
        return self.run_name

    def get_ckpt_dir(self):
        """返回 checkpoint 子目录路径。"""
        return os.path.join(self.run_dir, "ckpt")

    def get_figures_dir(self):
        """返回 figures 子目录路径。"""
        return os.path.join(self.run_dir, "figures")

    def resolve_ckpt_path(self, base_model_dir, dataset, filename):
        """
        将旧的 CKPT 路径映射到新实验的 CKPT 目录。

        例如：
          resolve_ckpt_path("ckpts", "cora", "com_append.pt")
          -> "runs/.../ckpt/com_append.pt"

        Args:
            base_model_dir: 原始 model_dir（如 "ckpts"）
            dataset: 数据集名
            filename: ckpt 文件名（如 "com_append.pt"）

        Returns:
            新路径字符串
        """
        new_path = os.path.join(self.get_ckpt_dir(), filename)
        return new_path

    # ------------------------------------------------------------------ 上下文管理器（可选）
    @contextmanager
    def log_section(self, title):
        """
        在日志中插入一个分隔标题块。

        用法：
            with tracker.log_section("Encoder Training"):
                encoder.train()

        输出：
            ==================== Encoder Training ====================
            ... encoder output ...
            ==================== Encoder Training (done) ====================
        """
        line = f" ==================== {title} ===================="
        print(line)
        try:
            yield
        finally:
            print(f" ==================== {title} (done) ====================")
            self.flush_logs()

    # ------------------------------------------------------------------ 资源清理
    def __del__(self):
        """析构时确保日志重定向被停止。"""
        try:
            self.stop_log_redirect()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_log_redirect()
        return False


class TeeWriter:
    """同时向 stdout 和文件写入的 Writer。"""

    def __init__(self, file1, file2):
        self.file1 = file1
        self.file2 = file2

    def write(self, text):
        try:
            self.file1.write(text)
        except Exception:
            pass
        try:
            self.file2.write(text)
        except Exception:
            pass

    def flush(self):
        try:
            self.file1.flush()
        except Exception:
            pass
        try:
            self.file2.flush()
        except Exception:
            pass

    def fileno(self):
        return self.file1.fileno()
