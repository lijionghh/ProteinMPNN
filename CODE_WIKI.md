# ProteinMPNN - Code Wiki

## 1. 项目概述

**ProteinMPNN** 是一个基于深度学习的蛋白质序列设计（Protein Sequence Design）工具。该模型以蛋白质骨架三维结构（PDB格式）为输入，利用消息传递神经网络（Message Passing Neural Network, MPNN）生成能够折叠到该骨架结构的氨基酸序列。该工作发表于《Science》期刊。

- **论文引用**: Dauparas et al., "Robust deep learning-based protein sequence design using ProteinMPNN", *Science*, 378(6615), 49-56, 2022
- **开源协议**: MIT License
- **主要作者**: Justas Dauparas, Ivan Anishchenko, Nathaniel Bennett 等
- **技术栈**: Python >= 3.0, PyTorch, NumPy
- **核心依赖**: PyTorch (GPU推荐, 支持CUDA), NumPy

---

## 2. 项目整体架构

```
ProteinMPNN/
├── protein_mpnn_run.py          # ★ 推理/设计主入口脚本
├── protein_mpnn_utils.py        # ★ 推理核心模块（模型定义、特征化、数据加载等）
├── vanilla_model_weights/       # 通用模型权重（全骨架模型）
├── soluble_model_weights/       # 可溶性蛋白特化模型权重
├── ca_model_weights/            # CA-only模型权重（仅Cα原子）
├── helper_scripts/              # 辅助脚本目录
│   ├── parse_multiple_chains.py # PDB解析为JSONL格式
│   ├── parse_multiple_chains.sh # Shell版本解析器
│   ├── assign_fixed_chains.py   # 指定设计/固定链
│   ├── make_fixed_positions_dict.py  # 指定固定残基位置
│   ├── make_tied_positions_dict.py   # 指定对称/绑定残基
│   ├── make_bias_AA.py          # 氨基酸组成偏好
│   ├── make_bias_per_res_dict.py     # 逐残基偏好
│   ├── make_pssm_input_dict.py  # PSSM输入构建
│   ├── make_pos_neg_tied_positions_dict.py  # 正负绑定位置
│   ├── make_omit_AA.py          # 排除特定氨基酸
│   └── other_tools/
│       ├── make_omit_AA.py
│       └── make_pssm_dict.py
├── training/                    # 训练模块
│   ├── training.py              # ★ 训练主脚本
│   ├── model_utils.py           # 训练用模型定义与特征化
│   ├── utils.py                 # 训练数据加载工具
│   ├── parse_cif_noX.py         # CIF/PDB格式解析（mmCIF）
│   ├── colab_training_example.ipynb  # Colab训练示例
│   ├── plot_training_results.ipynb   # 训练结果可视化
│   ├── submit_exp_020.sh        # 训练提交脚本
│   └── test_inference.sh        # 推理测试脚本
├── examples/                    # 示例Shell脚本
│   ├── submit_example_1.sh      # 单体设计
│   ├── submit_example_2.sh      # 多链复合物设计
│   ├── submit_example_3.sh      # 直接从PDB路径设计
│   ├── submit_example_3_score_only.sh       # 仅评分
│   ├── submit_example_3_score_only_from_fasta.sh  # 从FASTA评分
│   ├── submit_example_4.sh      # 固定部分残基
│   ├── submit_example_4_non_fixed.sh  # 指定设计残基
│   ├── submit_example_5.sh      # 绑定对称残基
│   ├── submit_example_6.sh      # 同源寡聚体设计
│   ├── submit_example_7.sh      # 无条件概率输出
│   ├── submit_example_8.sh      # 氨基酸偏好设计
│   └── submit_example_pssm.sh   # PSSM引导设计
├── colab_notebooks/             # Google Colab示例
│   ├── README.md
│   ├── quickdemo.ipynb
│   ├── quickdemo_wAF2.ipynb
│   └── ca_only_quickdemo.ipynb
├── inputs/                      # 示例输入PDB文件
│   ├── PDB_monomers/pdbs/      # 单体PDB
│   ├── PDB_complexes/pdbs/     # 复合物PDB
│   ├── PDB_homooligomers/pdbs/ # 同源寡聚体PDB
│   └── PSSM_inputs/            # PSSM输入
├── outputs/                     # 示例输出结果
└── README.md                    # 项目说明
```

---

## 3. 架构分层与数据流

### 3.1 整体数据流

```
┌─────────────────────────────────────────────────────────────────┐
│                        输入阶段                                  │
│  PDB文件 ──► parse_multiple_chains.py ──► parsed_pdbs.jsonl     │
│                                      (或直接通过PDB路径)          │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      可选配置阶段                                │
│  assign_fixed_chains.py  ──► chain_id_dict (设计/固定链)         │
│  make_fixed_positions_dict.py ──► fixed_positions_dict (固定残基) │
│  make_tied_positions_dict.py ──► tied_positions_dict (对称绑定)   │
│  make_bias_AA.py ──► bias_AA_dict (氨基酸偏好)                  │
│  make_pssm_input_dict.py ──► pssm_dict (PSSM引导)               │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    protein_mpnn_run.py                           │
│  ┌─────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │ 数据加载     │  │  特征化           │  │  模型推理/采样     │  │
│  │ (Structure   │──│ (tied_featurize) │──│ (ProteinMPNN.     │  │
│  │  Dataset)    │  │                  │  │  forward/sample)  │  │
│  └─────────────┘  └──────────────────┘  └───────────────────┘  │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                        输出阶段                                  │
│  *.fa (FASTA序列)    *.npz (分数/概率)    stdout (日志)          │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 推理 vs 训练数据流

- **推理路径**: `protein_mpnn_run.py` → `protein_mpnn_utils.py` (包含完整模型定义)
- **训练路径**: `training/training.py` → `training/model_utils.py` + `training/utils.py` (包含训练专用模型定义、数据加载、优化器)

> 推理和训练代码各自维护了独立的 `ProteinMPNN`、`EncLayer`、`DecLayer`、`ProteinFeatures` 等类定义，存在一定代码重复，但训练版本额外支持 `torch.utils.checkpoint`（梯度检查点）和混合精度训练。

---

## 4. 主要模块职责

### 4.1 `protein_mpnn_run.py` - 推理主入口

**职责**: 整个推理流程的编排中心，负责参数解析、模型加载、数据准备、序列生成/评分。

**主要函数**: `main(args)`

**核心流程**:
1. 解析命令行参数（50+ 参数，涵盖所有功能模式）
2. 根据 `--ca_only` / `--use_soluble_model` 选择模型权重路径
3. 加载 JSONL 配置文件（chain_id、fixed_positions、tied_positions、bias_AA、pssm 等）
4. 解析 PDB 或加载 JSONL 数据 (`parse_PDB` / `StructureDataset`)
5. 加载模型权重，实例化 `ProteinMPNN`
6. 根据模式执行不同操作:
   - **score_only**: 计算给定序列在骨架上的负对数概率
   - **conditional_probs_only**: 输出条件概率 p(s_i | 其余序列, 骨架)
   - **unconditional_probs_only**: 输出无条件概率 p(s_i | 骨架)
   - **默认模式**: 自回归采样生成新序列
7. 输出 FASTA 序列文件、评分 npz 文件、概率 npz 文件

**关键参数表**:

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--ca_only` | bool | False | 使用CA-only模型 |
| `--model_name` | str | "v_48_020" | 模型版本: v_48_002/v_48_010/v_48_020/v_48_030 |
| `--use_soluble_model` | bool | False | 使用可溶性蛋白特化模型 |
| `--num_seq_per_target` | int | 1 | 每个目标生成序列数 |
| `--sampling_temp` | str | "0.1" | 采样温度（空格分隔多个值） |
| `--batch_size` | int | 1 | 批大小 |
| `--seed` | int | 0 | 随机种子（0=随机） |
| `--backbone_noise` | float | 0.00 | 骨架高斯噪声标准差 |
| `--score_only` | int | 0 | 仅评分模式 |
| `--save_score` | int | 0 | 保存分数 |
| `--save_probs` | int | 0 | 保存概率 |
| `--pssm_multi` | float | 0.0 | PSSM混合系数 [0, 1] |
| `--omit_AAs` | list | 'X' | 排除的氨基酸 |

---

### 4.2 `protein_mpnn_utils.py` - 推理核心模块

**职责**: 包含推理所需的所有核心功能：PDB解析、数据加载、特征化、模型定义、损失函数、采样逻辑。

#### 4.2.1 数据类

| 类名 | 说明 |
|------|------|
| `StructureDataset` | 从 JSONL 文件加载结构数据，过滤无效序列 |
| `StructureDatasetPDB` | 从 PDB 字典列表加载结构数据 |
| `StructureLoader` | 按序列长度聚类构建批数据，实现高效 padding |

#### 4.2.2 模型组件类

| 类名 | 说明 |
|------|------|
| `ProteinMPNN` | **主模型类**，包含编码器-解码器架构 |
| `ProteinFeatures` | **全骨架特征提取器**（N, CA, C, O + 虚拟Cβ原子），25组RBF距离特征 |
| `CA_ProteinFeatures` | **CA-only特征提取器**（仅Cα原子），9组RBF + 方向特征 |
| `EncLayer` | 编码器层：消息传递 + 节点/边更新 + 前馈网络 |
| `DecLayer` | 解码器层：自回归消息传递 + 节点更新 + 前馈网络 |
| `PositionWiseFeedForward` | 位置前馈网络（两层MLP + GELU激活） |
| `PositionalEncodings` | 相对位置编码（基于残基索引偏移量） |

#### 4.2.3 关键函数

| 函数名 | 签名 | 说明 |
|--------|------|------|
| `parse_PDB` | `(path_to_pdb, input_chain_list, ca_only) -> list[dict]` | 解析PDB文件，按链提取N/CA/C/O坐标和序列 |
| `parse_PDB_biounits` | `(x, atoms, chain) -> (coords, seq)` | 低层PDB解析器，逐行读取ATOM记录 |
| `parse_fasta` | `(filename, limit, omit) -> (headers, sequences)` | 解析FASTA文件 |
| `tied_featurize` | `(batch, device, ...) -> (X, S, mask, ...)` | 将批次数据打包为张量，处理链掩码、固定位置、偏置等 |
| `_scores` | `(S, log_probs, mask) -> scores` | 计算负对数概率分数 |
| `_S_to_seq` | `(S, mask) -> seq` | 将整数标签张量转换为氨基酸序列字符串 |
| `loss_nll` | `(S, log_probs, mask) -> (loss, loss_av)` | 负对数似然损失 |
| `loss_smoothed` | `(S, log_probs, mask, weight) -> (loss, loss_av)` | 标签平滑损失 |

#### 4.2.4 图操作工具函数

| 函数 | 说明 |
|------|------|
| `gather_edges` | 从边特征中按邻居索引收集 |
| `gather_nodes` | 从节点特征中按邻居索引收集 |
| `gather_nodes_t` | 按时间步索引收集节点特征 |
| `cat_neighbors_nodes` | 拼接邻居节点特征与边特征 |

---

### 4.3 `ProteinMPNN` 模型详解

#### 4.3.1 架构概览

```
输入: X(B,N,4,3) 骨架坐标 + S(B,N) 序列 + 掩码 + 链编码
       │
       ▼
┌──────────────────────────────────────────┐
│  ProteinFeatures / CA_ProteinFeatures    │
│  - 坐标 → 虚拟Cβ原子                      │
│  - KNN图构建 (top_k=48)                  │
│  - 距离RBF编码 (num_rbf=16)              │
│  - 相对位置编码                           │
│  - 输出: 边特征 E(B,N,K,128)             │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  编码器 (3层 EncLayer)                   │
│  - 节点特征 h_V: 初始化为零               │
│  - 边特征 h_E: W_e(E)                   │
│  - 非掩码自注意力 (双向)                  │
│  - 每层: 消息传递 → 节点更新 → 边更新      │
│  - 输出: h_V_enc, h_E_enc               │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│  解码器 (3层 DecLayer)                   │
│  - 序列嵌入: h_S = W_s(S)               │
│  - 随机解码顺序 (自回归)                  │
│  - 因果掩码: 已预测位置不可见              │
│  - 每层: 条件消息传递 → 节点更新           │
│  - 输出: h_V_dec                        │
└──────────────────┬───────────────────────┘
                   │
                   ▼
              W_out(h_V_dec) → logits (B,N,21)
              log_softmax → log_probs
```

#### 4.3.2 关键方法

| 方法 | 说明 |
|------|------|
| `forward(X, S, mask, chain_M, residue_idx, chain_encoding_all, randn, ...)` | 标准前向传播，返回 log_probs |
| `sample(X, randn, S_true, chain_mask, ..., temperature, ...)` | 自回归采样生成新序列，返回 `{S, probs, decoding_order}` |
| `tied_sample(X, randn, S_true, ..., tied_pos, tied_beta, ...)` | 绑定位置同步采样（用于对称设计） |
| `conditional_probs(X, S, mask, chain_M, ..., backbone_only)` | 计算条件概率 p(s_i \| 其余序列, 骨架) |
| `unconditional_probs(X, mask, residue_idx, chain_encoding_all)` | 计算无条件概率 p(s_i \| 骨架) |

#### 4.3.3 采样算法

```
1. 随机打乱待设计位置的解码顺序
2. 按解码顺序逐位置采样:
   a. 编码器: 编码所有骨架信息（双向）
   b. 解码器: 已预测位置使用真实嵌入，未预测位置使用编码器信息
   c. 对当前位置: logits → softmax(带温度) → 应用偏置/PSSM → multinomial采样
3. 返回完整序列 + 概率
```

---

### 4.4 训练模块 (`training/`)

#### 4.4.1 `training/training.py` - 训练主入口

**职责**: 训练ProteinMPNN模型的完整流程。

**关键参数**:
- `--path_for_training_data`: 训练数据路径
- `--num_epochs`: 训练轮数（默认200）
- `--batch_size`: 批大小（按token数，默认10000）
- `--hidden_dim`: 隐藏维度（默认128）
- `--num_neighbors`: 图邻居数（默认48）
- `--backbone_noise`: 训练噪声（默认0.2）
- `--mixed_precision`: 混合精度训练（默认True）

**训练流程**:
1. 从PDB数据集构建训练/验证集划分
2. 使用 `ProcessPoolExecutor` 并行加载数据
3. 按长度聚类的 `StructureLoader` 构建批
4. 前向传播 → 标签平滑损失 → 反向传播
5. 支持混合精度 (AMP) 和梯度裁剪
6. 使用 Noam 学习率调度器（warmup=4000步）
7. 定期保存检查点（含 epoch, step, num_edges, noise_level, model/optimizer state_dict）

#### 4.4.2 `training/utils.py` - 数据加载工具

| 类/函数 | 说明 |
|---------|------|
| `PDB_dataset` | PyTorch Dataset，按PDB ID加载结构 |
| `loader_pdb` | 加载单个PDB条目，处理生物组装体变换 |
| `get_pdbs` | 从DataLoader批量提取PDB数据，去除His标签 |
| `build_training_clusters` | 按分辨率/日期过滤，构建训练/验证/测试集划分 |
| `StructureDataset` | 过滤并存储结构数据 |
| `StructureLoader` | 按长度聚类构建批 |
| `NoamOpt` | Transformer风格的Noam学习率调度器 |
| `get_std_opt` | 创建标准优化器 (Adam + Noam调度) |

#### 4.4.3 `training/model_utils.py` - 训练模型定义

包含训练专用的 `ProteinMPNN`、`ProteinFeatures`、`EncLayer`、`DecLayer` 等类定义。与推理版本的主要区别：
- 使用 `torch.utils.checkpoint.checkpoint` 进行梯度检查点（节省显存）
- 训练时的 `forward` 签名更简单（不需要 `randn` 参数）
- 编码器层的 `forward` 包裹于 `checkpoint` 中

#### 4.4.4 `training/parse_cif_noX.py` - CIF/PDB解析

用于解析 mmCIF 格式的蛋白质结构文件，提取所有标准原子的3D坐标，包含20种标准氨基酸的完整原子名称定义。

---

### 4.5 辅助脚本 (`helper_scripts/`)

| 脚本 | 功能 | 输出格式 |
|------|------|----------|
| `parse_multiple_chains.py` | 批量解析PDB文件夹，输出JSONL格式 | `{"name": "3HTN", "seq_chain_A": "...", "coords_chain_A": {...}, ...}` |
| `assign_fixed_chains.py` | 指定哪些链设计、哪些链固定 | `{"3HTN": [["A", "C"], ["B"]]}` |
| `make_fixed_positions_dict.py` | 指定链上固定/设计的残基位置 | `{"3HTN": {"A": [1,2,3], "B": []}}` |
| `make_tied_positions_dict.py` | 指定对称绑定的残基位置（同源寡聚体） | `{"3HTN": [{"A": [1], "B": [1]}, {"A": [2], "B": [2]}, ...]}` |
| `make_bias_AA.py` | 全局氨基酸组成偏好 | `{"A": -0.01, "G": 0.02}` |
| `make_bias_per_res_dict.py` | 逐残基氨基酸偏好 | `{"3HTN": {"A": [[0.1, -0.2, ...], ...]}}` |
| `make_pssm_input_dict.py` | 从.npz加载PSSM数据 | `{"3HTN": {"A": {"pssm_coef": [...], "pssm_bias": [...], ...}}}` |
| `make_omit_AA.py` | 指定排除的氨基酸 | `{"3HTN": {"A": [[1, "AC"], [5, "WY"]]}}` |
| `make_pos_neg_tied_positions_dict.py` | 正负绑定位置（高级功能） | 类似 tied_positions |

---

### 4.6 示例脚本 (`examples/`)

| 示例 | 功能说明 |
|------|----------|
| `submit_example_1.sh` | 单体蛋白设计（PDB_monomers → 解析 → 生成2条序列） |
| `submit_example_2.sh` | 多链复合物设计（指定A/B链设计） |
| `submit_example_3.sh` | 直接从PDB路径设计，指定设计链 |
| `submit_example_3_score_only.sh` | 仅评分模式，评估PDB原始序列 |
| `submit_example_3_score_only_from_fasta.sh` | 从FASTA加载序列评分 |
| `submit_example_4.sh` | 固定部分残基位置后设计 |
| `submit_example_4_non_fixed.sh` | 指定需要设计的残基位置 |
| `submit_example_5.sh` | 对称绑定设计（tied positions） |
| `submit_example_6.sh` | 同源寡聚体对称设计 |
| `submit_example_7.sh` | 输出无条件概率（类PSSM） |
| `submit_example_8.sh` | 添加氨基酸偏好设计 |
| `submit_example_pssm.sh` | PSSM引导的序列设计 |

---

## 5. 关键数据结构

### 5.1 PDB解析后的JSONL格式

```json
{
  "name": "3HTN",
  "seq": "NMYSYKKIGNKYIVSINNHTEIVKALNAFCKEKGILS...",
  "num_of_chains": 2,
  "seq_chain_A": "NMYSYKKIGNKYIVSINN...",
  "seq_chain_B": "PPPPS...",
  "coords_chain_A": {
    "N_chain_A": [[x1,y1,z1], [x2,y2,z2], ...],
    "CA_chain_A": [[x1,y1,z1], ...],
    "C_chain_A": [[x1,y1,z1], ...],
    "O_chain_A": [[x1,y1,z1], ...]
  },
  "coords_chain_B": { ... }
}
```

### 5.2 Chain ID 字典格式

```json
{"3HTN": [["A", "C"], ["B"]]}
```
- 第一个列表: 待设计的链 (designed/masked chains)
- 第二个列表: 保持不变的链 (fixed/visible chains)

### 5.3 固定位置字典格式

```json
{"3HTN": {"A": [1, 2, 3, 7, 8], "B": []}}
```
- 键为链标识，值为固定残基的1-based索引列表

### 5.4 内部张量表示

| 张量 | 形状 | 说明 |
|------|------|------|
| `X` | `[B, L, 4, 3]` 或 `[B, L, 1, 3]` | 骨架原子坐标 (N,CA,C,O) 或仅CA |
| `S` | `[B, L]` | 氨基酸序列 (整数编码, 0-19对应20种AA, 20=X) |
| `mask` | `[B, L]` | 有效残基掩码 (1.0=有效, 0.0=填充) |
| `chain_M` | `[B, L]` | 需要设计的残基掩码 (1.0=设计, 0.0=固定) |
| `chain_M_pos` | `[B, L]` | 可设计位置掩码 |
| `chain_encoding_all` | `[B, L]` | 链编码 (0,1,2,...) |
| `residue_idx` | `[B, L]` | 残基索引 (跨链有跳跃) |
| `E` | `[B, L, K, hidden_dim]` | 边特征 |
| `E_idx` | `[B, L, K]` | K近邻索引 |

---

## 6. 模型权重体系

### 6.1 预训练权重文件

| 模型系列 | 路径 | 可用版本 | 说明 |
|----------|------|----------|------|
| **Vanilla** | `vanilla_model_weights/` | v_48_002, v_48_010, v_48_020, v_48_030 | 通用全骨架模型，k=48邻居 |
| **Soluble** | `soluble_model_weights/` | v_48_002, v_48_010, v_48_020, v_48_030 | 仅可溶性蛋白训练 |
| **CA-only** | `ca_model_weights/` | v_48_002, v_48_010, v_48_020 | 仅Cα原子模型 |

### 6.2 版本命名规则

- `v_48_002`: 48个邻居，0.02Å噪声
- `v_48_010`: 48个邻居，0.10Å噪声
- `v_48_020`: 48个邻居，0.20Å噪声（推荐默认）
- `v_48_030`: 48个邻居，0.30Å噪声

### 6.3 检查点格式

```python
{
    'epoch': int,              # 训练轮数
    'step': int,               # 训练步数
    'num_edges': int,          # 邻居数 (48)
    'noise_level': float,      # 训练噪声水平
    'model_state_dict': dict,  # 模型权重
    'optimizer_state_dict': dict  # 优化器状态（训练用）
}
```

---

## 7. 依赖关系

### 7.1 外部依赖

```
Python >= 3.0
├── PyTorch (推荐 CUDA 11.3+)
├── NumPy
└── (训练额外依赖)
    ├── python-dateutil
    ├── scipy
    └── pdbx (mmCIF解析)
```

### 7.2 内部模块依赖图

```
protein_mpnn_run.py
    └── protein_mpnn_utils.py (全部)

training/training.py
    ├── training/model_utils.py (featurize, loss_smoothed, loss_nll, get_std_opt, ProteinMPNN)
    └── training/utils.py (worker_init_fn, get_pdbs, loader_pdb, build_training_clusters,
                            PDB_dataset, StructureDataset, StructureLoader)

helper_scripts/parse_multiple_chains.py (独立，不依赖其他模块)
helper_scripts/assign_fixed_chains.py (独立)
helper_scripts/make_fixed_positions_dict.py (独立)
helper_scripts/make_tied_positions_dict.py (独立)
helper_scripts/make_bias_AA.py (独立)
helper_scripts/make_pssm_input_dict.py (独立)
```

---

## 8. 运行方式

### 8.1 环境准备

```bash
# 创建conda环境
conda create --name mlfold
conda activate mlfold

# 安装PyTorch (根据CUDA版本调整)
conda install pytorch torchvision torchaudio cudatoolkit=11.3 -c pytorch

# 安装NumPy
pip install numpy
```

### 8.2 基本推理流程

#### 步骤1: 解析PDB文件

```bash
python helper_scripts/parse_multiple_chains.py \
    --input_path=./inputs/PDB_monomers/pdbs/ \
    --output_path=./outputs/parsed_pdbs.jsonl
```

#### 步骤2: 运行ProteinMPNN

```bash
python protein_mpnn_run.py \
    --jsonl_path ./outputs/parsed_pdbs.jsonl \
    --out_folder ./outputs/ \
    --num_seq_per_target 5 \
    --sampling_temp "0.1" \
    --seed 37 \
    --batch_size 1
```

#### 步骤3 (可选): 指定设计链

```bash
python helper_scripts/assign_fixed_chains.py \
    --input_path=./outputs/parsed_pdbs.jsonl \
    --output_path=./outputs/assigned_pdbs.jsonl \
    --chain_list "A B"

python protein_mpnn_run.py \
    --jsonl_path ./outputs/parsed_pdbs.jsonl \
    --chain_id_jsonl ./outputs/assigned_pdbs.jsonl \
    --out_folder ./outputs/ \
    --num_seq_per_target 5 \
    --sampling_temp "0.1"
```

### 8.3 仅评分模式

```bash
python protein_mpnn_run.py \
    --pdb_path ./inputs/PDB_complexes/pdbs/3HTN.pdb \
    --pdb_path_chains "A C" \
    --out_folder ./outputs/ \
    --score_only 1 \
    --seed 37 \
    --backbone_noise 0.00
```

### 8.4 CA-only模式

```bash
python protein_mpnn_run.py \
    --jsonl_path ./outputs/parsed_pdbs.jsonl \
    --out_folder ./outputs/ \
    --ca_only \
    --model_name v_48_020 \
    --num_seq_per_target 5
```

### 8.5 训练

```bash
python training/training.py \
    --path_for_training_data /path/to/pdb_data \
    --path_for_outputs ./exp_001 \
    --num_epochs 200 \
    --batch_size 10000 \
    --hidden_dim 128 \
    --num_neighbors 48 \
    --backbone_noise 0.2 \
    --mixed_precision True
```

### 8.6 从检查点恢复训练

```bash
python training/training.py \
    --previous_checkpoint ./exp_001/model_weights/epoch_last.pt \
    --path_for_training_data /path/to/pdb_data \
    --path_for_outputs ./exp_001
```

---

## 9. 输出格式说明

### 9.1 FASTA输出

```fasta
>3HTN, score=1.1705, global_score=1.2045, fixed_chains=['B'], designed_chains=['A', 'C'], model_name=v_48_020, git_hash=015ff82, seed=37
NMYSYKKIGNKYIVSINNHTEIVKALNAFCKEKGILS.../NMYSYKKIGNKYIVSINNHTEIVKALNAFCKEKGILS...
>T=0.1, sample=1, score=0.7291, global_score=0.9330, seq_recovery=0.5736
NMYSYKKIGNKYIVSINNHTEIVKALKKFCEEKNIKS.../NMYSYKKIGNKYIVSINNHTDIVTAIKKFCEDKKIKS...
```

**字段说明**:
- `score`: 设计残基的平均负对数概率
- `global_score`: 所有残基（含固定）的平均负对数概率
- `fixed_chains`: 保持不变的链
- `designed_chains`: 重新设计的链
- `T=0.1`: 采样温度
- `sample`: 样本编号
- `seq_recovery`: 与原始序列的恢复率
- `/`: 链分隔符

### 9.2 NPZ输出

- `scores/*.npz`: 包含 `score`, `global_score` 数组
- `probs/*.npz`: 包含 `probs`, `log_probs`, `S`, `mask`, `chain_order`
- `score_only/*.npz`: 包含 `score`, `global_score`, `S`, `seq_str`
- `unconditional_probs_only/*.npz`: 包含 `log_p`, `S`, `mask`, `design_mask`

---

## 10. 模型架构技术细节

### 10.1 图构建

- 基于Cα原子间的欧氏距离构建K近邻图
- 默认 K=48 邻居
- 距离范围: 2.0-22.0 Å，使用16个RBF中心

### 10.2 特征编码

**全骨架模型 (ProteinFeatures)**:
- 从 N, CA, C, O 原子坐标计算虚拟Cβ位置
- 25组原子对间RBF距离特征 (N-N, CA-CA, C-C, O-O, Cb-Cb, 及所有交叉对)
- 相对位置编码: 基于残基索引差 + 链内/链间标识

**CA-only模型 (CA_ProteinFeatures)**:
- 仅Cα原子坐标
- 9组RBF距离特征
- 额外的方向特征: 四元数编码的局部坐标系旋转

### 10.3 编码器层 (EncLayer)

```
输入: h_V (节点), h_E (边), E_idx (邻居索引)
步骤:
  1. 拼接邻居节点特征与边特征: h_EV = cat(h_V_neighbors, h_E)
  2. 消息传递: h_message = W3(GELU(W2(GELU(W1(h_EV)))))
  3. 聚合: dh = sum(h_message) / scale
  4. 残差连接 + LayerNorm + Dropout
  5. 前馈网络: dh = W_out(GELU(W_in(h_V)))
  6. 残差连接 + LayerNorm + Dropout
  7. 边更新: 类似的残差消息传递
输出: h_V (更新后的节点), h_E (更新后的边)
```

### 10.4 解码器层 (DecLayer)

```
输入: h_V (节点), h_E (边特征, 含序列嵌入)
步骤:
  1. 拼接节点与边: h_EV = cat(h_V_expand, h_E)
  2. 消息传递: 同编码器但不更新边
  3. 因果掩码: 已预测位置从编码器信息获取, 未预测位置包含序列信息
  4. 前馈网络 + 残差连接
输出: h_V (更新后的节点)
```

### 10.5 自回归采样

- 解码顺序随机化：`argsort((chain_M + ε) * |randn|)`
- 已预测位置: 使用真实序列嵌入 + 因果掩码
- 未预测位置: 使用编码器信息 (零序列嵌入)
- 温度调节: `logits / temperature`
- 可选的氨基酸排除/偏置/PSSM引导

---

## 11. 扩展与定制

### 11.1 添加新的氨基酸排除规则

```bash
python helper_scripts/other_tools/make_omit_AA.py \
    --input_path=./parsed_pdbs.jsonl \
    --output_path=./omit_AA.jsonl \
    --chain_list "A" \
    --position_list "1 2 3" \
    --AA_list "C"
```

### 11.2 逐残基氨基酸偏好

```bash
python helper_scripts/make_bias_per_res_dict.py \
    --input_path=./parsed_pdbs.jsonl \
    --output_path=./bias.jsonl
```

### 11.3 PSSM引导设计

```bash
# 先准备PSSM的.npz文件 (包含 {chain}_coef, {chain}_bias, {chain}_odds)
python helper_scripts/make_pssm_input_dict.py \
    --PSSM_input_path=./inputs/PSSM_inputs/ \
    --jsonl_input_path=./parsed_pdbs.jsonl \
    --output_path=./pssm.jsonl

python protein_mpnn_run.py \
    --jsonl_path ./parsed_pdbs.jsonl \
    --pssm_jsonl ./pssm.jsonl \
    --pssm_multi 0.5 \
    --pssm_log_odds_flag 1 \
    --out_folder ./outputs/
```

---

## 12. 性能优化建议

1. **批大小**: 在GPU显存充足时增大 `--batch_size`，Titan/Quadro等可设置更高值
2. **CA-only模式**: 速度更快，占用显存更少，适合大型蛋白质
3. **混合精度训练**: 默认开启，可显著加速训练
4. **梯度检查点**: 训练版本使用 `torch.utils.checkpoint` 减少显存占用
5. **多进程数据加载**: 训练使用 `ProcessPoolExecutor` (12 workers) 并行加载数据

---

## 13. 总结

ProteinMPNN 是一个完整的蛋白质序列设计框架，核心特点：

- **消息传递神经网络**: 在蛋白质结构图上进行消息传递，捕获残基间的空间关系
- **编码器-解码器架构**: 双向编码器编码骨架结构，自回归解码器生成序列
- **灵活的设计约束**: 支持固定链/残基、对称绑定、氨基酸偏好、PSSM引导
- **多模态**: 全骨架模型和CA-only模型适应不同输入精度
- **完整工具链**: 从PDB解析到序列生成/评分的端到端流水线
- **可训练**: 提供完整的训练代码，支持从检查点恢复、混合精度训练