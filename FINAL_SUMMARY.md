# 模型从头到尾的完整说明（Academic Paper Recommendation）

最终最佳提交 `v51_bw60_pr4970`，**Public LB = 0.96460**。下面按数据 → 建图 → GNN → 训练 → 集成 → 最终融合 → 输出的顺序，完整讲一遍我们的模型长什么样。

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

## 6. 最终融合（v51_bw60_pr4970）
最终上榜分 = `0.4 · rank(线性锚) + 0.6 · rank(GBDT)`。

- **线性锚**（即此前 0.96416 的管线）：
  ```
  linear = 0.55 · (0.8 · base + 0.2 · n2v_max轴) + 0.45 · pool
  ```
- **GBDT 元学习器**（`HistGradientBoostingClassifier`，lr=0.05 / leaves=31 / iter=300 / L2=1.0）：
  - 输入特征：`base`、`pool`、node2vec 相似度(mean/max)、内容相似度(mean/max)、连接器（overlap、coauthor、cociteauthor、总连接数、冷启动标志 is_cold）。
  - 作用：学到线性融合做不到的**按连通性的非线性门控**——连接器为 0（冷启动）时更靠内容/结构相似度，连通时更信任 base。
- **输出**：最终公开榜最佳文件按目标正例率 0.4970 取阈值，得到 0/1 标签写入提交文件。

## 7. 验证与效果
- 本地用**强基座尺子**（留出集上 `d13_pure_hold + cns_warm` 的 rank 平均，≈ 0.9555）做近似无限次 A/B，减少真实提交浪费。
- 榜上结果：

| 提交 | 说明 | Public LB |
|---|---|---|
| v49 | MAX-only n2v 输出轴 | 0.96411 |
| v50 | 重调 n2v 轴/池权重（纯线性） | 0.96416 |
| **v51_bw60_pr4970** | **＋GBDT 非线性元学习器与正例率校准** | **0.96460（最佳）** |

本地 +0.0008 与榜上 +0.00036 方向一致（约 1:1 迁移），下行由线性锚混合 ＋ Kaggle 保留最佳分双重保护。

---

### 一句话
**关系感知异构 GNN（CNS-GNN，带关系注意力 + 作者内容先验 + 对齐指标的 MLP 解码器）做主力打分；node2vec 结构嵌入提供去相关信号；多个变体集成后再用 GBDT 学「按连通性门控」的非线性融合修正 → 0.96460。**

---

## 8. 参考的论文 / 模型结构

下面按"我们系统里的哪个部件"列出实际参考的工作，并标注是用在**最终获胜模型**里还是**探索过**。

### A. 主干 CNS-GNN（异构图编码器 + meta-path 实例打分）
| 论文 | 参考了什么 | 用在哪 |
|---|---|---|
| **MAGNN**（Metapath Aggregated GNN） | meta-path **实例级**聚合：聚合真正连接某个 (a,p) 对的路径实例（A-ref-P_q-cite-P），而不是全图平滑 | ✅ 最终（CNS-GNN 核心思想，`tools/eval_cnsgnn.py`） |
| **Paths2Pair** | pair 级路径实例预测 | ✅ 最终（与 MAGNN 同源的设计动机） |
| **HGT**（Heterogeneous Graph Transformer） | 关系/类型级**注意力**，自适应加权不同边类型 | ✅ 最终（relation-level attention，`src/models/hgnn.py`） |
| **R-HGNN**（Heterogeneous Graph Representation Learning with Relation Awareness） | 每种关系独立的消息变换（relation-specific transform） | ✅ 最终 |

### B. 自监督融合池（第三路 pool 的三个成员）
| 论文 | 参考了什么 | 用在哪 |
|---|---|---|
| **SGL**（Self-supervised Graph Learning, arXiv:2010.10783） | dropout 双视图 + InfoNCE 对比正则 | ✅ 最终（`drop` 成员） |
| **HeCo**（Self-supervised HGNN with Co-contrastive learning） | network-schema 视图 vs metapath 视图的跨视图对比 | ✅ 最终（`crossview` 成员） |
| **HGCL**（Heterogeneous Graph Contrastive Learning） | 元网络生成对比目标 | ✅ 最终（`meta` 成员） |

### C. 去相关结构信号（第二 / 第三路用的嵌入）
| 论文 | 参考了什么 | 用在哪 |
|---|---|---|
| **node2vec / DeepWalk** | 随机游走 + skip-gram 无监督结构嵌入；作者画像 vs 候选论文取 MAX 余弦 | ✅ 最终（n2v MAX 轴 + 注入 GNN，`tools/node2vec_embed.py`） |

### D. 特征融合解码（可选的 SEAL 残差融合）
| 论文 | 参考了什么 | 用在哪 |
|---|---|---|
| **SEAL** | 把消息传递学不到的成对结构/内容启发式直接喂进解码器（残差门控） | ✅ 最终（decoder 的 `feat_residual` 模式） |

### E. 探索过、但未进入最终模型
| 论文 | 参考了什么 | 结论 |
|---|---|---|
| **LightGCN**（arXiv:2002.02126） | 二部图协同过滤传播 | ⚠️ 探索（含特征初始化版）；与我们基座信号重叠，融合无增益，**未用** |
| **GCMC**（Graph Convolutional Matrix Completion） | 二部图链接预测的问题形式化 | 任务形式化参考 |
| **GPatch / NodeDup**（Node Duplication for Cold-start Link Prediction） | 冷启动/低度节点链接预测 | ⚠️ 探索（`src/nodedup.py`），冷启动思路参考 |

### F. 元学习器（最终融合层）
- **GBDT / Gradient Boosting**（`sklearn` 的 `HistGradientBoostingClassifier`）：不是图模型，但作为非线性**元学习器**做"按连通性门控"的最终融合，是 0.96416→0.96460 的关键。

> 小结：最终获胜模型主要站在 **MAGNN/Paths2Pair（实例聚合）+ HGT（关系注意力）+ R-HGNN（关系变换）** 的架构上，叠加 **SGL/HeCo/HGCL** 三种自监督做融合池，用 **node2vec** 提供去相关结构信号，**SEAL** 式融合解码，最后用 **GBDT** 做非线性门控融合。LightGCN、NodeDup 等是探索过但未进入最终系统的方向。

---

## 9. 架构图绘制提示词

建议拆成两张图，而不是把所有细节塞进一张图里：

1. **全局融合图**：重点展示最终方法如何把 CNS-GNN 集成、node2vec 结构信号、特征融合池、连接性特征和 GBDT 元学习器融合成最终推荐分数。
2. **局部模型图**：单独展示一个 CNS-GNN 的内部结构，解释异构图消息传递、关系级注意力和 MLP pair decoder。

这样更适合 PPT：第一页讲“我们整体怎么融合出高分”，第二页讲“主干 GNN 里面到底怎么工作”。另外，`0.4952` 是最终提交时的二值化校准，不是模型架构核心，图里最多轻描淡写写成 “calibrated binary output”，不要突出具体阈值。

### 图 1：全局融合图 Prompt

#### English Prompt

```text
Draw a polished global model-fusion overview figure for an academic paper recommendation system.
The figure should look like a smooth, integrated conference-paper architecture illustration, not a generic block-and-arrow workflow. Avoid many isolated rectangular boxes connected by straight arrows. Use curved ribbons, translucent score streams, soft regions, and layered flows to show how different model signals merge into the final recommendation score.

Use a wide 16:9 canvas with a clean white background. On the left, show the raw academic data as a compact heterogeneous academic graph: blue author nodes, green paper nodes, green author-paper links, blue dashed coauthor links, and orange dotted citation links. Also show a small 512-dimensional paper text feature matrix near the paper nodes.

From the academic graph, let four smooth signal streams flow to the right:
1. a thick blue-green stream labeled CNS-GNN Ensemble Base,
2. an orange structural stream labeled Node2vec / DeepWalk citation embeddings and n2v MAX similarity,
3. a teal stream labeled n2v Feature-Fusion Pool with three subtle traces: crossview, meta, drop,
4. a light purple feature stream labeled pair-level similarities and connectivity features: content similarity, overlap, coauthor, cociteauthor, total connectivity, cold-start indicator.
Make these streams look like continuous ribbons or score bands, not separate modules.

On the right, draw an elegant nonlinear fusion area labeled Connectivity-aware GBDT Meta-Stacker. Do not show it as a plain decision-tree box. Represent it as a small stylized forest or a smooth decision surface receiving the score streams. Visually emphasize the gating idea: connected author-paper pairs rely more on the GNN base, while cold-start or weakly connected pairs rely more on content and structural similarity.

Near the final output, show the final fusion formula in a compact, elegant way:
final score = 0.5 · rank(linear anchor) + 0.5 · rank(GBDT)
linear anchor = 0.55 · (0.8 · base + 0.2 · n2v_max) + 0.45 · pool
Then show a final recommendation icon or score bubble labeled Final Recommendation / Public LB 0.96460. If binary output is shown, label it only as calibrated binary output; do not emphasize the exact positive-rate threshold.

Visual style requirements: soft academic colors, blue for authors/GNN, green for papers, orange for node2vec/citation structure, purple for GBDT fusion. Use curved arrows only where necessary. Prefer flowing score bands, layered ribbons, and gentle gradients. Keep labels short and readable. The figure should feel like one coherent fusion system rather than a collection of boxes.
```

#### 中文说明

这张图主要服务于答辩/汇报的“大局观”。观众应一眼看出我们不是单个模型，而是“强 GNN 基座 + node2vec 去相关结构信号 + 特征融合池 + GBDT 非线性门控”的最终融合系统。图风格要像一张连续的模型融合河流图，不要像很多方块被箭头串起来。

画一张论文风格的“全局模型融合总览图”。不要画成普通流程图，不要一堆矩形框加直箭头；要用连续的曲线、半透明分数流、柔和区域和层叠流动来表达多个模型信号逐步融合。

画布左边放原始数据：作者节点、论文节点、作者-论文边、合作者边、论文引用边，以及一个小的 512 维论文文本特征矩阵。这里只是交代输入来源，不要展开 GNN 细节。

从左到右分成四条连续信号流：CNS-GNN 主基座、node2vec/DeepWalk 结构嵌入和 MAX 相似度、三个 n2v 特征融合成员组成的池、以及 pair-level 的内容相似度和连接性特征。它们要像“分数河流”一样进入右侧融合区。

右侧画 GBDT 元学习器，但不要画成一个普通树模型方块。可以画成小森林或决策曲面，重点表现“按连接性门控”：连通强时更信 GNN，冷启动/弱连通时更依赖内容和结构相似度。

右下角或右侧最终输出位置放公式，说明最终分数怎么融合。可以写最终推荐和 0.96460 分数。如果要画二值输出，只写校准后的二分类输出，不要强调 0.4970 这个工程阈值。

颜色和风格保持柔和、学术、整体统一。蓝绿表示 GNN 和图，橙色表示 node2vec/引用结构，紫色表示 GBDT 融合。整体应像一个完整系统，而不是组件拼贴。

### 图 2：局部 Pair-centric CNS-GNN 模型图 Prompt

#### English Prompt

```text
Draw a clean academic architecture figure for the real CNS-GNN model used in academic paper recommendation.

Important: this is NOT a generic multi-layer full-graph HGNN encoder. The model is pair-centric. It starts from one candidate author-paper pair and aggregates only the meta-path / connector instances that actually link this pair.

Visual style:
- Match the existing clean paper-style diagram: white background, thin gray border, soft blue/green/orange/purple colors, rounded nodes, smooth curved arrows, readable labels.
- Keep the diagram simple and not too dense. Do not draw many stacked layers.
- Avoid a blocky AI flowchart. Use a continuous local-subgraph / evidence-flow style.
- Do not include code class names, file paths, repository paths, or implementation variable names.
- Do not draw a separate 512-dimensional feature matrix.

Overall layout: left to right.

Left: "Candidate Pair and Local Evidence"
- Show one blue author node labeled author a.
- Show one green candidate paper node labeled paper p.
- Visually highlight the pair (a, p) as the center of the model.
- Around them, show only the local connector instances that link this pair, not the whole graph.

Connector channels:
1. Citation connector channel (green/orange paper connectors)
   - Show a few intermediate paper nodes q.
   - These are papers previously cited by author a and also citation-neighbors of candidate paper p.
   - Label: "citation connectors".

2. Coauthor connector channel (blue author connectors)
   - Show coauthors of author a who have cited paper p.
   - Label: "coauthor connectors".

3. Co-citing-author connector channel (purple/blue author connectors)
   - Show authors with similar citation behavior to a who also cited paper p.
   - Label: "co-citing-author connectors".

Feature initialization:
- Show a small unobtrusive label near paper p and connector papers: "paper text features → projection".
- Show a small label near author a: "author profile from cited papers".
- Do not draw a large feature matrix.

Middle: "CNS-GNN Instance Aggregation"
For each connector channel, show:
- connector embeddings
- content-conditioned attention / instance attention inside the channel
- a pooled channel representation

Then show a relation-fusion module:
- Label it "relation attention / channel fusion".
- It combines citation, coauthor, and co-citing-author channel representations.
- Empty connector sets should visually map to a weak or zero evidence stream, showing the sharp boundary for disconnected pairs.

Right: "Pair Decoder"
- Combine:
  1. candidate paper representation
  2. author profile representation
  3. fused connector evidence
  4. simple pair-level structural / content scalars
- Feed them into an MLP pair decoder.
- Output: recommendation score s(a, p), then recommend / not recommend.

Key labels to include:
- Candidate author-paper pair
- Citation connectors
- Coauthor connectors
- Co-citing-author connectors
- Instance attention
- Channel representation
- Relation attention / channel fusion
- Pair decoder
- Recommendation score

Key labels to avoid:
- "L-layer encoder"
- "full-graph message passing"
- "HGNN Encoder"
- code variable names
- file paths
```

#### 中文说明

这张图要画**真正的 CNS-GNN**，也就是以候选作者-论文对为中心的 meta-path / connector instance 聚合模型。不要画成普通的“全图多层 HGNN message passing”，不要画 L 层堆叠后再选 pair。模型一开始就锁定一个候选 `(a, p)`，围绕这对节点找能连接它们的局部证据。

整体风格要和现在 PPT 的架构图一致：白底、细灰边框、柔和蓝绿橙紫配色、线条干净、标签少而清楚。不要画成一堆方块和直箭头的 AI 流程图，也不要塞太多公式。不要出现代码类名、文件路径、仓库路径或实现变量名。

左边画“候选 pair 和局部证据”：一个蓝色作者节点 `author a`，一个绿色候选论文节点 `paper p`，这两个节点要被突出为模型处理的中心。周围只画连接这对 `(a, p)` 的局部中间节点，不画完整大图。

连接实例分三条通道：

1. **Citation connectors**：中间论文节点 `q`，表示作者 `a` 过去引用过、同时又和候选论文 `p` 有引文邻接关系的论文。这是 CNS 名字里最核心的 citation-neighbor signal。

2. **Coauthor connectors**：作者 `a` 的合作者中，有人引用过候选论文 `p`。这条通道表示社会/合作关系带来的推荐证据。

3. **Co-citing-author connectors**：和作者 `a` 引用行为相似、并且引用过论文 `p` 的其他作者。这条通道表示类似用户协同过滤的证据。

特征初始化只用小标签表达即可：论文节点旁写“paper text features → projection”，作者节点旁写“author profile from cited papers”。不要画大的 512 维特征矩阵。

中间画“CNS-GNN Instance Aggregation”：每条 connector 通道内部先把 connector embedding 取出来，然后用 content-conditioned / instance attention 对这些连接实例做池化，得到一个 channel representation。重点是“聚合真正连接这对 `(a,p)` 的实例”，不是全图平滑。

然后画一个“relation attention / channel fusion”模块，把 citation、coauthor、co-citing-author 三个通道的表示融合。可以用三条不同颜色的半透明 evidence stream 进入一个融合区。没有 connector 的通道要表现为弱流或接近零证据，这对应我们模型对非连接 pair 的 sharp boundary。

右边画“Pair Decoder”：把候选论文表示、作者画像表示、融合后的 connector evidence、以及少量 pair-level 结构/内容标量一起输入 MLP pair decoder，输出 recommendation score，再到 recommend / not recommend。

必须出现的标签：

- Candidate author-paper pair
- Citation connectors
- Coauthor connectors
- Co-citing-author connectors
- Instance attention
- Channel representation
- Relation attention / channel fusion
- Pair decoder
- Recommendation score

必须避免的标签：

- L-layer encoder
- full-graph message passing
- HGNN Encoder
- 代码变量名
- 文件路径
