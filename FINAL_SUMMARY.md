# 模型从头到尾的完整说明（Academic Paper Recommendation）

最终提交 `v51_gbdt_bw50`，**Public LB = 0.96452**。下面按数据 → 建图 → GNN → 训练 → 集成 → 最终融合 → 输出的顺序，完整讲一遍我们的模型长什么样。

---

## 1. 输入数据
- 6,611 个作者、~79,939 篇论文。
- 四类原始文件：
  - `citation`：论文→论文 引用（有向）
  - `train_refs`：作者→论文 已知正例（作者引用过的论文）
  - `test_refs`：待预测的 author–paper 对
  - `coauthor`：作者—作者 协作
  - `paper_feature`：每篇论文 512 维语义特征（USE 文本向量）
- 任务：对每个 author–paper 对做二分类（是否推荐），评测 **全局 Macro-F1**。

## 2. 建图（异构图 HeteroData）
把数据建成一张异构图，包含两类节点、三类关系：
- `author --ref--> paper` 以及反向 `paper --beref--> author`（双向传消息）
- `paper --cite--> paper`（加反向边，变无向）
- `author --coauthor--> author`（无向）
- `paper` 节点带 512 维特征；`author` 节点无原始特征（靠 embedding + 内容先验）。
- **关键防泄露**：消息传递只用**训练正边**，验证/测试的正边绝不进入图。

## 3. 核心模型：关系感知异构 GNN（`HeteroRecommender`，即 CNS-GNN）

### (a) 节点初始化
- **paper**：512 维特征 → `Linear` 投到 256 维。
- **author**：可学习 `Embedding(256)` ＋ **内容先验**（该作者已引用论文特征的均值，经一层 `Linear`）相加。这个内容先验给**冷启动作者**（链接很少）一个语义暖启动。

### (b) 编码器：L 层 `HeteroMeanConv`（带关系级注意力）
每一层：
1. 对每条关系，目的节点把入边源节点特征做**均值聚合**，再过该关系专属的 `Linear`；
2. 自身变换（self transform）和各条入边关系，用**可学习 logit 经 softmax** 做**关系级注意力加权**——模型能自适应地给噪声关系（如 coauthor）降权、给引用关系升权；
3. 层间 `ReLU + Dropout`。
- 可选 **Jumping Knowledge**：拼接每层输出再投影，缓解过平滑，让解码器同时看到浅层（内容）与深层（结构）表示。

### (c) 解码器（打分函数，训练/验证/测试三处共用）
对一个 (author, paper) 对，取其表示 `h_a, h_p`，拼成
```
[ h_a , h_p , h_a * h_p , |h_a - h_p| ] → MLP → 1 个 logit → sigmoid → 概率
```
- 训练用的打分 = 验证用的打分 = 测试用的打分，**优化目标与排行榜指标对齐**（这是相对 starter 的关键修正）。
- 可选 **SEAL 式特征融合**：把消息传递天然学不到的成对结构/内容启发式直接喂进解码器；其残差模式为「从已知好的结构 blend 起步 ＋ 一个初值为 0 的门控 × GNN 修正」，保证不会比启发式更差。

## 4. 训练
- **负采样**：每个正例锚定它的作者，采 `neg_ratio` 个负例（随机为主，可混入 hard 负例）。
- **损失**：BCE（也支持 ranking margin loss）。
- **优化**：Adam ＋ cosine 学习率 ＋ 梯度裁剪。
- **早停 / 选模型**：在验证集的排名指标（ROC-AUC，稳定）上挑最优 epoch；特征融合版改用与测试分布一致的 `val_random` 选模型，避免 val/test 失配。

## 5. 集成 + 去相关信号
单个 GNN 已到瓶颈，最终基座由三部分组成：
1. **`base`（主基座）**：多个 CNS-GNN 变体（不同层数 / dropout / 损失 / 是否特征融合）的集成 `d13_aggressive_pool` 的排名分。
2. **node2vec / DeepWalk 结构嵌入**：在引用图上无监督学嵌入，构造「作者画像（已引论文均值）↔ 候选论文」的**最大余弦相似度轴（MAX-only）**。它与 GNN 信号**去相关**，是最关键、可迁移的增益来源。
3. **`pool`**：把 node2vec 嵌入**注入 GNN**（特征融合）训练出的 3 个成员（crossview / meta / drop）的排名均值。

## 6. 最终融合（v51_gbdt_bw50）
最终分 = `0.5 · rank(线性锚) + 0.5 · rank(GBDT)`。

- **线性锚**（即此前 0.96416 的管线）：
  ```
  linear = 0.55 · (0.8 · base + 0.2 · n2v_max轴) + 0.45 · pool
  ```
- **GBDT 元学习器**（`HistGradientBoostingClassifier`，lr=0.05 / leaves=31 / iter=300 / L2=1.0）：
  - 输入特征：`base`、`pool`、node2vec 相似度(mean/max)、内容相似度(mean/max)、连接器（overlap、coauthor、cociteauthor、总连接数、冷启动标志 is_cold）。
  - 作用：学到线性融合做不到的**按连通性的非线性门控**——连接器为 0（冷启动）时更靠内容/结构相似度，连通时更信任 base。
- **输出**：按目标正例率 0.4952 取阈值，得到 0/1 标签写入提交文件。

## 7. 验证与效果
- 本地用**强基座尺子**（留出集上 `d13_pure_hold + cns_warm` 的 rank 平均，≈ 0.9555）做近似无限次 A/B，减少真实提交浪费。
- 榜上结果：

| 提交 | 说明 | Public LB |
|---|---|---|
| v49 | MAX-only n2v 输出轴 | 0.96411 |
| v50 | 重调 n2v 轴/池权重（纯线性） | 0.96416 |
| **v51_gbdt_bw50** | **＋GBDT 非线性元学习器** | **0.96452（最佳）** |

本地 +0.0008 与榜上 +0.00036 方向一致（约 1:1 迁移），下行由 0.5 线性锚 ＋ Kaggle 保留最佳分双重保护。

---

### 一句话
**关系感知异构 GNN（CNS-GNN，带关系注意力 + 作者内容先验 + 对齐指标的 MLP 解码器）做主力打分；node2vec 结构嵌入提供去相关信号；多个变体集成后再用 GBDT 学「按连通性门控」的非线性融合修正 → 0.96452。**
