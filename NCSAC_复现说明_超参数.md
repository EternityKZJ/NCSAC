# NCSAC（论文复现）超参数设置与项目说明

> 代码仓库：<https://github.com/longlonglin/ncsac>  
> 说明基于你提供的论文 PDF（NCSAC-2025）+ 仓库当前实现整理而来。

---

## 1. 论文中明确给出的关键默认参数

论文在实验部分给出：NCSAC 的三个主要参数为：

- **β**：式(6) 中“拓扑 conductance vs 属性 conductance”的权衡参数  
  - **默认：β = 0.2**
- **α**：式(11) 中两种损失（Triplet / Contrastive）的权衡参数  
  - **默认：α = 0.5**
- **τ**：离线训练（Section V-B）episode 数  
  - **默认：τ = 2000**

论文对 RL 训练还描述了：

- 采用 **PPO**（带 clip 的策略更新）
- 使用 **ϵ-greedy** 探索，**ϵ 从 1.0 线性退火到 0.05**
- 实验机器：Linux + Intel Xeon Silver 4210 CPU + 1TB RAM

> 注意：上面的 **ϵ-greedy 退火** 与 “Triplet+Contrastive” 的组合损失，在仓库实现中并非完全一一对应（见下文“与论文对齐注意事项”）。

---

## 2. 仓库实现的“可直接跑通”的默认超参数（建议作为复现起点）

这些来自 `main.py` 的 argparse 默认值 + 关键模块内写死的设置。

### 2.1 粗社区提取（Adaptive Community Extraction）

对应目录：`Extraction/`

| 含义 | 论文符号/位置 | 代码参数 | 默认值 |
|---|---|---:|---:|
| k-hop 扩展步数 | k-hop 子图 / 近邻扩展 | `--k` | 3 |
| 拓扑/属性 conductance 权衡 | β（式6） | `--alpha`（注意：代码里叫 alpha） | 0.2 |

实现要点（`Extraction/extraction.py`）：
- 每个 ground-truth community 先随机/规则选一个 seed（`choose_seed`），再进行 k 次扩展；
- 每一步计算 `conductance = alpha * top_con + (1 - alpha) * att_con`，取 conductance 最小对应的候选集合做粗社区。

### 2.2 状态编码器（Community-aware State Encoder / GCN）

对应目录：`Refinement/Encoder/`

**网络结构（写死在 `encoder.py`）：**
- 2-layer GNN（GCN）
- hidden dim = **128**
- output/embedding dim = **64**
- dropout = **0.5**

**训练超参（来自 `main.py` 默认值）：**

| 含义 | 代码参数 | 默认值 |
|---|---:|---:|
| 优化器 | Adam | - |
| 学习率 | `--encoder_lr` | 1e-3 |
| 训练轮数 | `--encoder_epochs` | 100 |
| 每轮 triplet 采样数 | `--triplet_samples` | 1000 |
| batch size | `--encoder_batch_size` | 64 |
| triplet margin | 写死 | 1.0 |

### 2.3 社区精炼（Community Refiner / PPO）

对应目录：`Refinement/Refiner/`

**Policy / Value 网络（`refiner_model.py`）：**
- policy：MLP(128 → 64 → 1)
- value：MLP(64 → 32 → 1)（当前实现里 value 部分基本没用到/被注释掉）

**PPO 相关超参（来自 `main.py` 默认值）：**

| 含义 | 代码参数 | 默认值 |
|---|---:|---:|
| PPO clip ϵ | `--eps` | 0.2 |
| 折扣因子 γ | `--gamma` | 0.99 |
| GAE λ | `--lmbda` | 0.95（当前 advantage 用的是标准化 reward，GAE 代码被注释） |
| policy 学习率 | `--policy_lr` | 1e-4 |
| value 学习率 | `--value_lr` | 1e-3 |
| 每次 PPO 更新轮数 | `--refiner_epochs` | 10 |
| 总 episode 数 | `--refiner_episode` | 2000 |
| 每个 episode 最大 step | `--max_step` | 15 |

验证/测试阶段的步数控制：
- `--max_append_step` 默认 10
- `--max_remove_step` 默认 0（README 示例里给的是 10，建议你也显式设 10）

---

## 3. 项目复现说明（从 0 跑通）

### 3.1 环境依赖

README 给出的关键版本：
- Python ≥ 3.7
- PyTorch ≥ 1.13.0
- torch-geometric ≥ 2.2.0

代码还用到（建议一起装）：
- numpy / scipy / pandas / networkx / tqdm

### 3.2 数据准备与格式

默认数据在 `Datasets/<dataset_name>/`，文件约定：
- `<dataset>.ungraph.txt`：无向边列表（每行两个节点 id）
- `<dataset>.cmty.txt`：ground-truth communities（每行一个 community，空格分隔节点）
- `<dataset>.nodefeat.txt`（可选）：节点属性（若缺失会自动生成）

如果缺失 `nodefeat` 文件，`Utils/load_dataset.py` 会自动生成特征：
- attribute 数 = `0.01 * num_node`
- 每个 community 给部分节点分配 3 个属性（默认 p=0.8），并加少量噪声属性

### 3.3 训练命令（建议）

先建目录保存模型：
```bash
mkdir -p ckpts
```

训练（以 cora 为例，建议显式关闭 test）：
```bash
python main.py \
  --dataset cora \
  --model_dir ckpts \
  --seed 42 \
  --k 3 \
  --alpha 0.2 \
  --encoder_lr 0.001 \
  --encoder_epochs 100 \
  --triplet_samples 1000 \
  --encoder_batch_size 64 \
  --refiner_epochs 10 \
  --refiner_episode 2000 \
  --gamma 0.99 \
  --lmbda 0.95 \
  --eps 0.2 \
  --policy_lr 0.0001 \
  --value_lr 0.001 \
  --max_step 15 \
  --max_append_step 10 \
  --max_remove_step 10 \
  --test False
```

### 3.4 测试命令

`main.py` 里 `--test` 默认是 True，会尝试直接加载：
- `ckpts/<dataset>/com_append_episode800.pt`
- `ckpts/<dataset>/com_remove.pt`

如果你训练出来的 checkpoint 命名不同，需要：
1) 改 `Refinement/Refiner/refiner.py` 里的 `refine()` 加载逻辑，或  
2) 把你的 ckpt 重命名成上述名字。

---

## 4. 与论文严格对齐时的注意事项（很重要）

仓库代码能跑通并复现一个“两阶段：提取 + RL 精炼”的框架，但与论文文字描述存在几处不完全一致：

1) **论文式(11) 的 Contrastive+Triplet 权衡参数 α=0.5**  
   - 代码里 encoder 只实现了 **Triplet loss**（`encoder.py`），没有实现 Contrastive loss；因此论文中的 α 在当前仓库里没有直接落点。

2) **论文的 reward** 主要是 `Obj(C_{t+1}) - Obj(C_t)`（以及有标签时的 r_label）  
   - 代码 `refiner_model.py` 的 reward 逻辑有一段 `ARI_score`，但随后被一行“按 action index 归一化”的 reward 覆盖了（见 `step()` 函数里 `reward = (action - min) / (max - min) +/- r_l`）。  
   - 如果你要严格对齐论文，请优先把 reward 改回“目标函数增益”（以及论文的属性增强 conductance/label reward）。

3) **论文的 ϵ-greedy 线性退火（1.0→0.05）**  
   - 当前仓库实现里没有对应的 ϵ-greedy 采样与退火逻辑，更多是基于 policy 分布采样 + mask。

我建议你的复现路线：
- **第一阶段**：先用仓库默认参数把训练/测试全流程跑通，确认指标趋势一致；  
- **第二阶段**：逐项把 loss / reward / exploration 策略替换成论文描述，以达成“严格复现”。

