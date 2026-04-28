import copy
import builtins
import os
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from Refinement.Refiner.refiner_model import Agent, GNN
from Utils.helps import generate_outer_boundary, generate_inner_boundary
from Utils.metrics import matrics


class Refiner:
    def __init__(self, args, nx_graph, train_comms, valid_comms, embedding,
                 train_pre_coms, valid_pre_coms, tracker=None):
        self.args = args
        self.nx_graph = nx_graph
        self.train_comms = train_comms
        self.valid_comms = valid_comms
        refiner_device = getattr(args, "refiner_device", None)
        if refiner_device is None:
            refiner_device = getattr(args, "device", "cpu")
        self.refiner_device = torch.device(refiner_device)
        self.embedding = embedding.detach().to(self.refiner_device)
        self.train_pre_coms = train_pre_coms
        self.valid_pre_coms = valid_pre_coms
        self.has_valid = len(self.valid_comms) > 0 and len(self.valid_pre_coms) > 0
        self.tracker = tracker

        self.append_agent = Agent(args, nx_graph, embedding, type="APPEND")
        self.remove_agent = Agent(args, nx_graph, embedding, type="REMOVE")

        self.use_state_gnn = getattr(args, "use_state_gnn", False)
        self.gnn = None
        if self.use_state_gnn:
            self.gnn = GNN(64, 32, 64)
            self.gnn.to(self.refiner_device)

    # def load_net(self, file_name, type):
    #     print(f"Load net from {file_name}")
    #     data = torch.load(file_name)
    #     if type == "APPEND":
    #         self.append_agent.policyNet.load_state_dict(data)
    #     else:
    #         self.remove_agent.policyNet.load_state_dict(data)

    #修改代码-k:torch.load 增加 weights_only=True（兼容 fallback），减少安全告警
    def _episode_checkpoint(self, path, prefix):
        filename = os.path.basename(path)
        marker = f"{prefix}_episode"
        if not filename.startswith(marker) or not filename.endswith(".pt"):
            return None

        episode_text = filename[len(marker):-3]
        try:
            return int(episode_text)
        except ValueError:
            return None

    def _select_best_validation_ckpt(self, basename, candidates, type):
        expected_final = "com_append.pt" if type == "APPEND" else "com_remove.pt"
        if basename != expected_final:
            return None

        prefix = "com_append" if type == "APPEND" else "com_remove"
        best_path, best_episode = None, None
        checked_dirs = []

        for candidate in candidates:
            ckpt_dir = os.path.dirname(candidate) or "."
            if ckpt_dir in checked_dirs or not os.path.isdir(ckpt_dir):
                continue
            checked_dirs.append(ckpt_dir)

            for filename in os.listdir(ckpt_dir):
                path = os.path.join(ckpt_dir, filename)
                episode = self._episode_checkpoint(path, prefix)
                if episode is None:
                    continue
                if best_episode is None or episode > best_episode:
                    best_path, best_episode = path, episode

        return best_path

    def load_net(self, file_name, type):
        """加载模型权重，支持完整 ckpt 路径、run 目录和旧 model_dir/dataset 目录。"""
        basename = os.path.basename(file_name)
        candidates = []

        # 当前实验目录：训练模式下可直接加载同一个 run 内的 ckpt。
        if self.tracker is not None:
            candidates.append(os.path.join(self.tracker.get_ckpt_dir(), basename))

        # 用户显式传入的路径，可以是完整路径或相对路径。
        candidates.append(file_name)

        # 兼容三种常见写法：
        #   --model_dir ckpts_compare/fixed_action       -> model_dir/dataset/file.pt
        #   --model_dir runs/cora_test                   -> model_dir/ckpt/file.pt
        #   --model_dir runs/cora_test/ckpt              -> model_dir/file.pt
        candidates.extend([
            os.path.join(self.args.model_dir, self.args.dataset, basename),
            os.path.join(self.args.model_dir, "ckpt", basename),
            os.path.join(self.args.model_dir, basename),
        ])

        best_validation_ckpt = self._select_best_validation_ckpt(basename, candidates, type)
        if best_validation_ckpt is not None:
            file_name = best_validation_ckpt
        else:
            file_name = None

        checked = []
        if file_name is None:
            for candidate in candidates:
                if candidate in checked:
                    continue
                checked.append(candidate)
                if os.path.exists(candidate):
                    file_name = candidate
                    break

        if file_name is None:
            tried = "\n".join(f"  - {path}" for path in checked)
            raise FileNotFoundError(
                f"Checkpoint not found: {basename}\n"
                f"Tried:\n{tried}\n"
                f"Tip: train first with --test False, or pass --model_dir to the run directory."
            )

        try:
            map_location = self.append_agent.device if type == "APPEND" else self.remove_agent.device
            data = torch.load(file_name, map_location=map_location, weights_only=True)
        except TypeError:
            map_location = self.append_agent.device if type == "APPEND" else self.remove_agent.device
            data = torch.load(file_name, map_location=map_location)
        if type == "APPEND":
            self.append_agent.policyNet.load_state_dict(data)
        else:
            self.remove_agent.policyNet.load_state_dict(data)
        print(f"Load net from {file_name}")


    def save_net(self, file_name, type, episode=None):
        """保存模型权重到 tracker 的 ckpt 目录（优先），否则回退到原始路径。"""
        if self.tracker is not None:
            # 使用 tracker 目录
            ckpt_dir = self.tracker.get_ckpt_dir()
            os.makedirs(ckpt_dir, exist_ok=True)
            new_path = os.path.join(ckpt_dir, os.path.basename(file_name))
            os.makedirs(os.path.dirname(new_path), exist_ok=True)
            if type == "APPEND":
                data = self.append_agent.policyNet.state_dict()
            else:
                data = self.remove_agent.policyNet.state_dict()
            torch.save(data, new_path)
            print(f"Save net in {new_path}")
            print("")
        else:
            print(f"Save net in {file_name}")
            if type == "APPEND":
                data = self.append_agent.policyNet.state_dict()
            else:
                data = self.remove_agent.policyNet.state_dict()
            os.makedirs(os.path.dirname(file_name), exist_ok=True)
            torch.save(data, file_name)
            print("")

    def generate_position_flag(self, embedding, mapping, state):
        result = torch.zeros((embedding.shape[0], 1), device=embedding.device)
        for idx, node in mapping.items():
            if node in state:
                result[idx, 0] = 1
        return result

    def update(self, state, mapping, embedding):
        if not self.use_state_gnn or self.gnn is None:
            return embedding.detach()

        # Normalize state to a plain python int list; this avoids NetworkX view edge cases.
        # 确保state是一个整数或整数列表
        try:
            state_nodes = [builtins.int(state)]
        except (TypeError, ValueError):
            state_nodes = [builtins.int(node) for node in state]
        state_nodes = list(dict.fromkeys(state_nodes))

        state_set = set(state_nodes)
        edges = []
        for u in state_nodes:
            if u not in self.nx_graph:
                continue
            for v in self.nx_graph.adj[u]:
                if v in state_set and u <= v:
                    edges.append((u, v))

        if not edges:
            return embedding.detach()

        e_tensor = torch.zeros((2, len(edges)), dtype=torch.long).to(embedding.device)
        revert_mapping = {node: idx for idx, node in mapping.items()}

        for i in range(len(edges)):
            u, v = edges[i]
            e_tensor[0][i], e_tensor[1][i] = revert_mapping[u], revert_mapping[v]

        new_e = self.gnn(embedding, e_tensor).detach()

        # position_flag = self.generate_position_flag(new_e, mapping, state).to(self.args.device)
        # new_e = torch.cat((position_flag, new_e.detach()), dim=1)

        return new_e

    def train(self):
        append_returns, remove_returns = [], []
        best_f = 0

        print("Start training appendNet...")
        if not self.has_valid:
            print("No validation communities detected. Skip validation-based checkpoint selection.")

        # 计算全局 episode 编号（用于 tracker）
        global_ep = 0

        for i in range(20):
            with tqdm(total=int(self.args.refiner_episode / 20),
                      desc="Iteration %d" % (i + 1)) as pbar:
                for episode in range(int(self.args.refiner_episode / 20)):
                    random_index = random.randint(0, len(self.train_comms) - 1)
                    train_com = self.train_comms[random_index]
                    train_pre_com = self.train_pre_coms[random_index]

                    boundary = generate_outer_boundary(self.nx_graph, train_pre_com, train_com)
                    boundary.append(self.nx_graph.number_of_nodes())
                    self.append_agent.set_action(boundary)
                    action_len = len(self.append_agent.action_space)
                    done = (action_len <= 1)
                    self.append_agent.set_mask(action_len)

                    all_nodes = sorted(train_pre_com + boundary + [self.nx_graph.number_of_nodes() + 1])
                    embedding = self.embedding[all_nodes, :]
                    mapping = {idx: node for idx, node in enumerate(all_nodes)}

                    state = copy.deepcopy(train_pre_com)
                    episode_return = 0

                    transition_dict = {
                        "states": [], "actions": [], "next_states": [],
                        "rewards": [], "dones": [],
                    }

                    step = 0
                    while not done:
                        transition_dict["states"].append(embedding)
                        action = self.append_agent.take_action(state, embedding, mapping)
                        reward, next_state = self.append_agent.step(state, action, train_com)
                        step += 1
                        transition_dict["actions"].append(action)
                        transition_dict["rewards"].append(reward)
                        if step == action_len or step >= self.args.max_step:
                            done = True
                        transition_dict["dones"].append(done)
                        state = next_state
                        embedding = self.update(state, mapping, embedding)
                        transition_dict["next_states"].append(embedding)
                        episode_return += reward

                    append_returns.append(episode_return)
                    global_ep += 1

                    # 记录到 tracker（每 5 个 episode 记录一次，避免文件过大）
                    if self.tracker is not None and episode % 5 == 0:
                        self.tracker.log_metric(global_ep, "append_return", episode_return)

                    self.append_agent.learn(transition_dict, mapping, train_pre_com, train_com)

                    if (episode + 1) % 5 == 0:
                        pbar.set_postfix({
                            "episode": "%d" % (self.args.refiner_episode / 20 * i + episode + 1),
                            "return": "%.3f" % np.mean(append_returns[-5:]),
                        })
                    pbar.update(1)

            # 每个 iteration 结束后验证一次
            if self.has_valid:
                f_pre, _, _ = matrics(self.valid_pre_coms, self.valid_comms,
                                       self.nx_graph.number_of_nodes())
                valid_preds = self.refine(self.valid_pre_coms, self.valid_comms,
                                          r=False, test=False)
                new_f, new_n, new_j = matrics(valid_preds, self.valid_comms,
                                              self.nx_graph.number_of_nodes())
                if self.tracker is not None:
                    self.tracker.log_metric(global_ep, "valid_append_f1", new_f)
                if new_f - f_pre > best_f:
                    best_f = new_f - f_pre
                    ep_num = int(self.args.refiner_episode / 20 * i + episode + 1)
                    self.save_net(f"com_append_episode{ep_num}.pt", type="APPEND")
        self.save_net("com_append.pt", type="APPEND")

        print("")
        print("Start training removeNet...")

        best_f = 0

        for i in range(20):
            with tqdm(total=int(self.args.refiner_episode / 20),
                      desc="Iteration %d" % (i + 1)) as pbar:
                for episode in range(int(self.args.refiner_episode / 20)):
                    random_index = random.randint(0, len(self.train_comms) - 1)
                    train_com = self.train_comms[random_index]
                    train_pre_com = self.train_pre_coms[random_index]

                    boundary = generate_outer_boundary(self.nx_graph, train_pre_com, train_com)
                    com = generate_inner_boundary(self.nx_graph, train_pre_com, train_com)
                    com.append(self.nx_graph.number_of_nodes() + 1)
                    self.remove_agent.set_action(com)
                    action_len = len(self.remove_agent.action_space)
                    self.remove_agent.set_mask(action_len)

                    all_nodes = sorted(
                        train_pre_com + boundary +
                        [self.nx_graph.number_of_nodes(),
                         self.nx_graph.number_of_nodes() + 1]
                    )
                    embedding = self.embedding[all_nodes, :]
                    mapping = {idx: node for idx, node in enumerate(all_nodes)}

                    state = copy.deepcopy(train_pre_com)
                    done = False
                    episode_return = 0

                    transition_dict = {
                        "states": [], "actions": [], "next_states": [],
                        "rewards": [], "dones": [],
                    }

                    step = 0
                    while not done:
                        transition_dict["states"].append(embedding)
                        action = self.remove_agent.take_action(state, embedding, mapping)
                        reward, next_state = self.remove_agent.step(state, action, train_com)
                        step += 1
                        transition_dict["actions"].append(action)
                        transition_dict["rewards"].append(reward)
                        if step == action_len - 1 or step >= self.args.max_step:
                            done = True
                        transition_dict["dones"].append(done)
                        state = next_state
                        embedding = self.update(state, mapping, embedding)
                        transition_dict["next_states"].append(embedding)
                        episode_return += reward

                    remove_returns.append(episode_return)
                    global_ep += 1

                    if self.tracker is not None and episode % 5 == 0:
                        self.tracker.log_metric(global_ep, "remove_return", episode_return)

                    self.remove_agent.learn(transition_dict, mapping, train_pre_com, train_com)

                    if (episode + 1) % 5 == 0:
                        pbar.set_postfix({
                            "episode": "%d" % (self.args.refiner_episode / 20 * i + episode + 1),
                            "return": "%.3f" % np.mean(remove_returns[-5:]),
                        })
                    pbar.update(1)

            if self.has_valid:
                f_pre, _, _ = matrics(self.valid_pre_coms, self.valid_comms,
                                       self.nx_graph.number_of_nodes())
                valid_preds = self.refine(self.valid_pre_coms, self.valid_comms,
                                          a=False, test=False)
                new_f, new_n, new_j = matrics(valid_preds, self.valid_comms,
                                              self.nx_graph.number_of_nodes())
                if self.tracker is not None:
                    self.tracker.log_metric(global_ep, "valid_remove_f1", new_f)
                if new_f - f_pre > best_f:
                    best_f = new_f - f_pre
                    ep_num = int(self.args.refiner_episode / 20 * i + episode + 1)
                    self.save_net(f"com_remove_episode{ep_num}.pt", type="REMOVE")
        self.save_net("com_remove.pt", type="REMOVE")
        print("")

    def refine(self, pre_comms, comms, a=True, r=True, test=True):
        if test:
            # 优先从 tracker ckpt 目录加载，回退到 model_dir
            append_path = self.args.append_ckpt
            remove_path = self.args.remove_ckpt
            self.load_net(append_path, "APPEND")
            self.load_net(remove_path, "REMOVE")

        pred_com = []

        start_time = time.time()
        for i in range(len(comms)):
            append, remove = a, r

            state = copy.deepcopy(pre_comms[i])
            append_step, remove_step = 0, 0

            boundary = generate_outer_boundary(self.nx_graph, pre_comms[i], comms[i])
            boundary.append(self.nx_graph.number_of_nodes())

            self.append_agent.set_action(boundary)
            self.append_agent.set_mask(len(self.append_agent.action_space))

            r_com = generate_inner_boundary(self.nx_graph, pre_comms[i], comms[i])
            r_com.append(self.nx_graph.number_of_nodes() + 1)
            self.remove_agent.set_action(r_com)
            self.remove_agent.set_mask(len(self.remove_agent.action_space))

            all_nodes = sorted(pre_comms[i] + boundary + [self.nx_graph.number_of_nodes() + 1])
            embedding = self.embedding[all_nodes, :]
            mapping = {idx: node for idx, node in enumerate(all_nodes)}
            # position_flag = self.generate_position_flag(embedding, mapping, com).to(self.args.device)
            # embedding = torch.cat((position_flag, embedding), dim=1)

            while append or remove:
                if append:
                    append_action = self.append_agent.take_action_greedy(state, embedding, mapping)
                    # print(append_action)
                    if append_action == self.nx_graph.number_of_nodes() or append_step >= self.args.max_append_step:
                        append = False
                    else:
                        action_idx = self.append_agent.action_space.index(append_action)
                        self.append_agent.mask[action_idx] = 0
                        state.append(append_action)
                        append_step += 1

                if remove:
                    remove_action = self.remove_agent.take_action_greedy(state, embedding, mapping)
                    # print(remove_action)
                    if remove_action == self.nx_graph.number_of_nodes() + 1 or remove_step >= self.args.max_remove_step or remove_step == len(self.remove_agent.action_space) - 1:
                        remove = False
                    else:
                        action_idx = self.remove_agent.action_space.index(remove_action)
                        self.remove_agent.mask[action_idx] = 0
                        state.remove(remove_action)
                        remove_step += 1

                embedding = self.update(state, mapping, embedding)

            pred_com.append(state)
        end_time = time.time()
        # print("time=", end_time - start_time)

        return pred_com
