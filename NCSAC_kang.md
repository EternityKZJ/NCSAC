# NCSAC 项目说明与二次开发指南（面向复现/学习）

> 代码仓库：<https://github.com/longlonglin/ncsac>  
> 论文：**NCSAC: Effective Neural Community Search via Attribute-augmented Conductance**（你上传的 PDF 为该论文版本之一）

---

## 1. 项目做什么？（一句话 + 方法概览）

**社区搜索（Community Search, CS）**：给定一个带属性的图 \(G=(V,E,F)\) 以及查询节点/种子节点（query/seed），在图中找出“内部紧密、外部稀疏”，且与 query 强相关的目标社区。

NCSAC 的核心思路是“两阶段”：

1. **Adaptive Community Extraction（自适应候选社区提取）**  
   用论文提出的 **attribute-augmented conductance（属性增强割导）** 从 query/seed 出发，在局部范围内快速抽取一个**质量尚可的粗候选社区**（coarse community / preliminary community）。
2. **Flexible Community Refinement（强化学习社区精修）**  
   把社区搜索改写为 **graph optimization**：对候选社区做“加点 / 删点”序列决策，通过强化学习学到策略，输出最终社区。

---

## 2. 代码结构速览（从入口到各模块）

仓库目录（核心文件）：

```
.
├── main.py                      # 主入口：load data → extraction → encoder → refiner(train/test)
├── Datasets/                    # 6 个基准数据集（论文 Table III）
├── Extraction/
│   └── extraction.py            # 候选社区提取（基于 conductance 的局部扩展）
├── Refinement/
│   ├── Encoder/
│   │   ├── encoder.py           # GNN 编码器训练（triplet loss）
│   │   └── gnn.py               # 两层 GCN
│   └── Refiner/
│       ├── refiner.py           # 精修训练/推理流程（APPEND/REMOVE 两个 agent）
│       └── refiner_model.py     # policy/value 网络、PPO/近似 PPO 更新逻辑、reward 计算
└── Utils/
    ├── load_dataset.py          # 数据读取、特征生成、转 PyG Data
    ├── helps.py                 # 划分社区、边界生成、seed 选择等
    └── metrics.py               # F1/NMI/Jaccard/ARI 等指标
```

你在二次开发时，最常改的通常是：

- **新增数据集**：`Datasets/` + `Utils/load_dataset.py`
- **改候选抽取策略**：`Extraction/extraction.py`
- **改编码器**：`Refinement/Encoder/*`
- **改强化学习精修（动作空间、reward、终止条件、网络结构）**：`Refinement/Refiner/*` + `Utils/helps.py`

---

## 3. 环境与依赖（Linux + NVIDIA GPU 推荐）

### 3.1 Python/Conda

建议用 Conda：

```bash
conda create -n ncsac python=3.9 -y
conda activate ncsac
```

### 3.2 PyTorch + PyG（torch-geometric）

仓库 README 提到：

- PyTorch >= 1.13.0
- torch-geometric == 2.2.0（或兼容版本）

建议做法是：**先装与你 CUDA 匹配的 PyTorch**，再按 PyG 官方方式安装依赖（`torch-scatter/torch-sparse/...` 会随平台不同）。

### 3.3 其他 Python 依赖（按代码 import 汇总）

最少需要：

```bash
pip install numpy pandas scipy networkx tqdm scikit-learn --break-system-packages
```

> 注：这里的 `--break-system-packages` 是为了适配某些受限环境；在你自己的机器上可按需省略。

---

## 4. 数据集与数据格式（非常重要：决定你能否“无痛加新数据”）

### 4.1 仓库内置数据集

`Datasets/` 下已有 6 个数据集：`cora/facebook/cocs/twitter/amazon/youtube`，与论文 Table III 对应。

### 4.2 文件格式（每个数据集一个文件夹）

以 `cora` 为例：

```
Datasets/cora/
├── cora.cmty.txt        # 社区列表：每行一个社区，空格分隔节点 id
├── cora.ungraph.txt     # 边列表：每行一条无向边 "u v"
└── cora.nodefeat.txt    # (可选) 节点属性：每行 "node_id feat1 feat2 ..."
```

代码读取逻辑在 `Utils/load_dataset.py::load_data()`：

- 会把边的端点节点做 **重映射（mapping）** 到 `[0, n-1]`，并对 `cmty` 中节点同步重映射。  
  这意味着：**你的原始节点 id 不需要从 0 连续编号**，但必须在 `ungraph.txt` 中出现过（否则会被当作孤立点处理）。
- 如果没有 `*.nodefeat.txt`，代码会自动 `feature_generation()` 生成一个简化的 one-hot/noise 特征并标准化。

### 4.3 新增你自己的数据集（推荐最小改动流程）

1. 新建：`Datasets/mydata/`
2. 放入：
   - `mydata.ungraph.txt`
   - `mydata.cmty.txt`
   - （可选）`mydata.nodefeat.txt`
3. 运行时指定：
   ```bash
   python main.py --dataset mydata ...
   ```

如果你想支持更复杂的数据格式（如 edge list + feature matrix 的 npy/pt），建议在 `load_dataset.py` 里新增一个分支，把数据最终转成：

- `nx_graph`：NetworkX Graph
- `graph_data`：PyG `Data(x, edge_index)`
- `communities`：list[list[int]]

---

## 5. 复现跑通：从“能跑”到“能复现指标”

### 5.1 第一次跑：建议先用 Cora + 少量 episode

在仓库根目录创建保存模型的目录（README 也强调了）：

```bash
mkdir -p ckpts
```

训练（注意：需要 `--test False` 才会进入训练分支）：

```bash
python main.py \
  --dataset cora \
  --model_dir ckpts \
  --device cuda:0 \
  --test False \
  --encoder_epochs 20 \
  --refiner_episode 200
```

> 解释：第一次跑通主要验证依赖与流程，建议先把 epoch/episode 减小，等全流程稳定后再拉满。

### 5.2 推理/测试（用已训练好的 ckpt）

运行测试时会走：

```python
pred_coms = refiner.refine(test_pre_coms, test_comms)
```

注意：`Refinement/Refiner/refiner.py::refine()` 在 `test=True` 时会**硬编码加载**：

```python
com_append_episode800.pt
com_remove.pt
```

所以你要么：

1) 把训练的 episode 跑到相应保存点，并保证 ckpt 路径存在；  
或  
2) 直接修改 `refiner.py` 里 `load_net()` 的文件名为你实际保存的 ckpt。

### 5.3 关键超参都在哪里改？

所有参数都在 `main.py` 的 argparse 里，README 也给了完整命令示例。常用的：

- 候选抽取：
  - `--alpha`：结构/属性 conductance 的权重（Extraction 用）
  - `--k`：k-hop 扩展深度（Extraction 用）
- 编码器：
  - `--encoder_lr --encoder_epochs --triplet_samples --encoder_batch_size`
- 精修（RL）：
  - `--refiner_episode --refiner_epochs`
  - `--policy_lr --value_lr --gamma --lmbda --eps`
  - `--max_step --max_append_step --max_remove_step`

---

## 6. 代码层面的“坑点/注意事项”（建议你先读一遍）

### 6.1 `split_communities()` 当前实现疑似有 bug

`Utils/helps.py::split_communities()` 末尾返回的是：

```python
return train_idx, train_idx, train_idx
```

也就是说 **valid/test 实际上没有生效**。如果你希望按论文的 train/valid/test 划分进行复现与调参，建议修成：

```python
return train_idx, valid_idx, test_idx
```

并在 `main.py` 中按需要设置 `train_size/valid_size`（或重写为比例划分 5:1:4）。

### 6.2 `--test` 默认值是 True

`main.py` 里 `--test` 默认 `True`，这意味着你直接 `python main.py` 会默认走测试分支，而不是训练。复现训练一定要显式：

```bash
python main.py --test False ...
```

### 6.3 NaN/梯度爆炸

仓库 README 已提示：某些社区动作空间很小，可能导致探索“走完所有动作”，从而出现梯度爆炸/NaN。常见缓解：

- 降低 `policy_lr / value_lr`
- 降低 `refiner_episode`
- 限制动作空间大小（见 `generate_outer_boundary` / `generate_inner_boundary`）

---

## 7. 二次开发指南（按“改哪里”来讲）

下面按你最可能做的二次开发类型拆解。

### 7.1 新增数据集（最常见）

**目标**：让 `python main.py --dataset mydata` 能直接跑通。

你需要准备：

1) `Datasets/mydata/mydata.ungraph.txt`：每行 `u v`  
2) `Datasets/mydata/mydata.cmty.txt`：每行一个社区，节点 id 空格分隔  
3) （可选）`Datasets/mydata/mydata.nodefeat.txt`：每行 `node_id feat_id ...`

注意事项：

- 节点 id 必须能通过 `ungraph.txt` 推导出节点集合；否则 `load_data()` 的 mapping 会把它丢掉。
- 如果你没有可靠的 node feature，建议先让代码走自动特征生成（不提供 nodefeat 文件），等流程稳定后再接入真实特征。

### 7.2 替换/增强候选社区提取（Extraction）

入口：`Extraction/extraction.py::Extraction.return_pre_community()`

它的本质是：从 seed 出发做 k 次扩展，并在扩展过程中根据“（结构 + 属性）conductance”选择较优的节点集合并返回。

可改方向：

- 改 conductance 的组合方式（权重、归一化、边界定义）
- 改“扩展策略”（从 P 扩展到邻居时的筛选规则，而不是全加）
- 改 seed 选择策略（`Utils/helps.py::choose_seed()` 当前是子图最大度节点）

### 7.3 改编码器（Encoder）

入口：`Refinement/Encoder/encoder.py`

当前做法：

- 用两层 GCN（`Refinement/Encoder/gnn.py`）
- 用 triplet sampling + triplet loss 训练
- 输出 64 维 embedding，并做 L2 normalize

二次开发建议（按性价比排序）：

1) 把 GCN 换成 GraphSAGE / GAT / GIN  
2) 加入 edge dropout / feature dropout / 更合理的采样策略  
3) 把 triplet loss 改成对比学习（InfoNCE）或更强的 metric learning

### 7.4 改强化学习精修（Refiner）

核心文件：

- `Refinement/Refiner/refiner.py`：训练循环、append/remove 两阶段、refine() 推理
- `Refinement/Refiner/refiner_model.py`：policy/value 网络、动作采样、PPO 更新、reward
- `Utils/helps.py`：动作空间构造（outer/inner boundary）与裁剪逻辑

你最可能修改的点：

1) **动作空间**  
   - `generate_outer_boundary()` / `generate_inner_boundary()` 决定每一步“可加/可删”的候选节点集合（并做了 max_size 裁剪）
2) **reward 设计**  
   - `Agent.step()` 中 reward 目前有“先算 ARI 差值、后又被覆盖成归一化编号 + r_l”的现象：  
     ```python
     reward = ARI_score(...) - ARI_score(...) + r_l
     reward = (action - min(...)) / (max(...) - min(...)) + r_l
     ```  
     如果你要做严肃复现实验/发论文，这是一个非常值得首先检查与重构的点（决定训练信号是否合理）。
3) **终止条件**  
   - `refiner.py` 里 `max_step/max_append_step/max_remove_step` 决定每个社区最多精修多少步
4) **网络结构**  
   - `policy/value` 当前是 MLP，可以改成 attention、Graph policy、或者把社区状态编码做得更强

---

## 8. 推荐的工程化改造（让项目更适合长期二开）

如果你计划在此基础上做较大二开，建议按优先级做这些工程化改造：

1. **补齐 `requirements.txt` 或 `environment.yml`**（把 PyTorch/PyG 安装说明写清楚）
2. **修复 `split_communities` 返回值**，并改成“按比例划分 + 固定 seed”
3. **把所有超参收敛到 config（YAML/JSON）**，避免命令过长
4. **统一日志与实验管理**：输出到 `runs/`（可加 TensorBoard/W&B）
5. **把 ckpt 命名/加载从硬编码改成可配置**（避免 `episode800.pt` 这种强绑定）

---

## 9. 快速定位：我想改 X，先看哪里？

| 目标 | 首先看这些文件/函数 |
|---|---|
| 换数据集/加数据集 | `Utils/load_dataset.py::load_data/prepare_data`，`Datasets/<name>/` |
| 调候选社区质量 | `Extraction/extraction.py::return_pre_community`，`--alpha --k` |
| 换 GNN 编码器 | `Refinement/Encoder/gnn.py`，`encoder.py::train/get_embedding` |
| 改 RL 的动作空间 | `Utils/helps.py::generate_outer_boundary/generate_inner_boundary` |
| 改 RL 的 reward/更新 | `Refinement/Refiner/refiner_model.py::step/learn` |
| 改推理加载 ckpt | `Refinement/Refiner/refiner.py::refine/load_net` |

---

## 10. 下一步我可以继续怎么帮你？

如果你愿意，我可以基于你“二次开发：加新模块/新数据集”的目标，继续帮你做更落地的事情，例如：

- 帮你把 `split_communities()` 修好并改成 5:1:4 比例划分（对齐论文）
- 给仓库补一个 `requirements.txt` + PyG 安装说明（按你 CUDA/PyTorch 版本生成）
- 把训练/推理流程封装成更清晰的脚本（`train.py / eval.py`），并把 ckpt 路径改为参数化
- 设计一个“新增数据集模板”（含校验脚本：检查节点映射、社区是否连通、统计信息对齐）

