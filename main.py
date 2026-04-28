import argparse
import os
import random

import numpy as np
import torch
import time

from Extraction.extraction import Extraction
from Refinement.Encoder.encoder import Encoder
from Refinement.Refiner.refiner import Refiner
from Utils.helps import split_communities
from Utils.load_dataset import prepare_data
from Utils.metrics import matrics


def seed_all(seed):
    """固定所有随机种子，确保结果可复现。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def str2bool(v):
    """将字符串转换为布尔值。"""
    if isinstance(v, bool):
        return v
    value = str(v).strip().lower()
    if value in {"true", "1", "yes", "y", "t"}:
        return True
    if value in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot parse boolean value from '{v}'.")


def main(args):
    seed_all(args.seed)

    # ======================== 实验追踪器 ========================
    #自动保存 config.json、split_info.json、console.log、final_metrics.json、图表和 ckpt
    from Utils.experiment_tracker import ExperimentTracker
    tracker = ExperimentTracker(args)
    tracker.flush_logs()

    # ======================== 数据加载 ========================
    num_node, num_edge, num_community, nx_graph, nodefeats, graph_data, communities = \
        prepare_data(args.dataset)

    train_idx, valid_idx, test_idx = split_communities(
        num_community,
        args.train_size,
        args.valid_size,
        legacy_bug=args.legacy_split_bug,
    )

    # 保存划分信息
    tracker.save_split_info(train_idx, valid_idx, test_idx)

    if args.print_split:
        print(f"train_idx={train_idx}")
        print(f"valid_idx={valid_idx}")
        print(f"test_idx={test_idx}")
        print("")

    train_comms = [communities[i] for i in train_idx]
    valid_comms = [communities[i] for i in valid_idx]
    test_comms = [communities[i] for i in test_idx]

    # ======================== 候选社区提取 ========================
    extraction = Extraction(args, nx_graph, nodefeats, communities)
    pre_coms = extraction.extract()
    tracker.flush_logs()

    train_pre_coms = [pre_coms[i] for i in train_idx]
    valid_pre_coms = [pre_coms[i] for i in valid_idx]
    test_pre_coms = [pre_coms[i] for i in test_idx]

    # ======================== 编码器训练 ========================
    with tracker.log_section("Encoder Training"):
        encoder = Encoder(args, nx_graph, graph_data, train_comms, tracker=tracker)
        encoder.train()
        embedding = encoder.get_embedding()
    tracker.flush_logs()

    # ======================== 社区精炼 ========================
    refiner = Refiner(args, nx_graph, train_comms, valid_comms, embedding,
                      train_pre_coms, valid_pre_coms, tracker=tracker)

    if not args.test:
        # -------------------- 训练模式 --------------------
        refiner.train()
        tracker.flush_logs()
        from Utils.visualize_results import plot_training_summary
        plot_training_summary(tracker.get_run_dir())
        print(f"[ExperimentTracker] Training complete. Results saved to {tracker.get_run_dir()}")
    else:
        # -------------------- 测试模式 --------------------
        pred_coms = refiner.refine(test_pre_coms, test_comms)
        f1, nmi, jac = matrics(pred_coms, test_comms, num_node)
        print(f"f1-score:{f1}, nmi:{nmi}, jac:{jac}")

        # 保存最终指标
        tracker.save_final_metrics(f1, nmi, jac)

        # 生成可视化图表
        from Utils.visualize_results import (
            plot_test_metrics_bar,
        )
        fig_dir = tracker.get_figures_dir()

        plot_test_metrics_bar(
            f1, nmi, jac,
            save_path=os.path.join(fig_dir, "test_metrics.png"),
        )

        tracker.flush_logs()
        tracker.stop_log_redirect()
        print(f"\n[ExperimentTracker] Experiment complete.")
        print(f"[ExperimentTracker] Run directory: {tracker.get_run_dir()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # ----- 基本参数 -----
    parser.add_argument('--dataset', type=str, default='cora',
                        help='Dataset name')
    parser.add_argument('--model_dir', type=str, default='ckpts',
                        help='Base model directory (for loading pre-trained ckpts in test mode)')
    parser.add_argument('--runs_dir', type=str, default='runs',
                        help='Base directory for experiment output (runs/)')
    parser.add_argument('--run_name', type=str, default='',
                        help='Optional simple run directory name under runs_dir')
    parser.add_argument('--train_size', type=int, default=7,
                        help='Number of training communities (test_size = num_communities - train_size - valid_size)')
    parser.add_argument('--valid_size', type=int, default=0,
                        help='Number of validation communities')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--with_feature', default=True,
                        help='With feature or without feature')
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Training device")
    parser.add_argument("--refiner_device", type=str, default="cpu",
                        help="Device for Refiner policy/value networks")

    # ----- 候选提取参数 -----
    parser.add_argument('--alpha', type=float, default=0.2,
                        help='Attribute-augmented conductance weight')
    parser.add_argument('--k', type=int, default=3,
                        help='K-hop subgraph expansion depth')

    # ----- 编码器参数 -----
    parser.add_argument('--encoder_lr', type=float, default=0.001,
                        help='Encoder learning rate')
    parser.add_argument('--encoder_epochs', type=int, default=100,
                        help='Number of encoder training epochs')
    parser.add_argument('--triplet_samples', type=int, default=1000,
                        help='Number of triplet samples per epoch')
    parser.add_argument('--encoder_batch_size', type=int, default=64,
                        help='Encoder batch size')

    # ----- 精炼器参数 -----
    parser.add_argument('--refiner_epochs', type=int, default=10,
                        help='Number of PPO epochs per update')
    parser.add_argument('--refiner_episode', type=int, default=2000,
                        help='Number of RL episodes')
    parser.add_argument("--gamma", type=float, default=0.99,
                        help='RL discount factor')
    parser.add_argument("--lmbda", type=float, default=0.95,
                        help='GAE lambda (currently unused)')
    parser.add_argument("--eps", type=float, default=0.2,
                        help='PPO clip range')
    parser.add_argument("--policy_lr", type=float, default=0.0001,
                        help='Policy network learning rate')
    parser.add_argument("--value_lr", type=float, default=0.001,
                        help='Value network learning rate (currently unused)')
    parser.add_argument("--max_step", type=int, default=15,
                        help='Max append+remove steps during training')
    parser.add_argument("--max_append_step", type=int, default=10,
                        help='Max append steps during validation/test')
    parser.add_argument("--max_remove_step", type=int, default=0,
                        help='Max remove steps during validation/test')

    # ----- 模式与调试参数 -----
    parser.add_argument("--test", type=str2bool, default=True,
                        help='Test mode (True) or train mode (False)')
    parser.add_argument("--legacy_split_bug", type=str2bool, default=False,
                        help='Use the old buggy train/valid/test split for comparison')
    parser.add_argument("--append_ckpt", type=str, default="com_append.pt",
                        help='Append agent checkpoint filename (test mode)')
    parser.add_argument("--remove_ckpt", type=str, default="com_remove.pt",
                        help='Remove agent checkpoint filename (test mode)')
    parser.add_argument("--use_state_gnn", type=str2bool, default=False,
                        help='Apply extra GNN state update during refinement')
    parser.add_argument("--print_split", type=str2bool, default=False,
                        help='Print train/valid/test community indices')

    args = parser.parse_args()

    main(args)
