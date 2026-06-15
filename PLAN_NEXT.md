# 冲榜计划 — 内容主导的冷启动突破

> 状态(更新 6/15 上午):**团队冠军 = 队友的 `d13_pool` = 0.96257**(我的 v34=0.96219 退居第二)。榜首 ~0.966。
> 核心方针:**先在本地把"对得上榜单的验证集"做准,所有改动先本地验证、涨了才提交,杜绝盲赌。**

---

## 0. 队友进展(6/13-15,分支 feat/crossview-auto-screen-2026-06-13)

- **提交 `d13_pool.csv` → 0.96257,团队新冠军(+0.00038 vs 我的 v34)。**
- 组成 = 多样化 CNS-GNN 配置的 **logit 融合池**(`tools/blend_submission.py`):
  `ag_lt_heads8`(learn-temp+8头) + `ag_lt_w07`/`ag_lt_nr3` + `auto_d13_pure`(纯crossview) + `auto_d13_v20`(dropout SSL),各 7-seed,frac-pos 0.495。
- 本质 = 沿用 v21 的"去相关池融合"杠杆,用更多样配置扩大池子。held-out 仅 0.949,榜单却 0.96257 → **再次证明多样池传导 >> 单模型调参**。
- ⚠️ **队友日志 `experiments.md` 的重要反证**:内容/冷启动救援被反复否决 —— 在全局阈值 macro-F1 下,纯 invisible 对正例率仅 4.5%,内容救援每救 1 真正例带进 ~1.4 假正例 → macro-F1 下降(v12 实测 -0.010)。

### 矛盾与裁决(已裁决:我的方向成立)
我的冷尺子说内容(auc 0.843)> CNS(0.802),但尺子原本是 50% 正例;榜单冷区真实正例率约 20%。
**裁决实验(`tools/cold_real_eval.py`,用真 CNS 冷区分数 + 真实 20% 正例率,region-local oracle 阈值):**
| 冷区正例率 | CNS_mF1 | 内容_mF1 | 最佳融合 | auc(CNS/内容/融合) |
|---|---|---|---|---|
| 0.20(榜单真实) | 0.695 | 0.768 | **0.777 (w=0.8)** | 0.811/0.845/0.861 |
→ **即使 20% 正例率,内容+CNS 融合仍 +0.08 macro-F1 / +0.05 AUC 碾压纯 CNS。方向成立。**

**与队友矛盾的统一**:队友分析的是"严格 invisible"(正例率 4.5%,内容确实没用);但**更广的非连通冷区(58.5% 榜单、~20% 正)是全局阈值真正切过的区域**(因 58.5% 非连通 > 50.5% 预测负,阈值必然切入),那里内容有可转化的空间。**v36 失败的真因(已由 ruler_validate.py 纠正)= GBDT 全局重写分数、搅乱了脆弱的连通区,不是 popularity 反相关。**

### 已确认:全局单一阈值 + 尺子方向校验(`tools/cold_global_eval.py` / `tools/ruler_validate.py`)
用分位保序重排隔离"冷区排序质量"对全局 macro-F1 的净影响。**尺子已通过三项判别校验:**

| 对冷区做保序重排的信号 | 全局 macro-F1 Δ(尺子,基线 CNS=0.8711) | 解读 |
|---|---|---|
| 随机信号(健全性) | −0.019 ~ −0.056 | ✓ 应为负,尺子不是"动就涨" |
| 内容 feat_sim_max | **+0.022 ~ +0.034** | ✓ 冷区余量真实可转化 |
| 流行度(v36 用的杠杆) | +0.040 ~ +0.048 | 其实**有用**(见下,改写 v36 尸检) |
| **扰动连通区**(w=0.1 噪声) | **−0.005 → −0.029** | 连通区极脆,不能碰 |

**关键纠错(改写 v36 尸检)**:之前认为"v36 因 popularity 在冷区反相关而崩盘"是**错的**——尺子显示流行度对冷区排序其实有帮助。v36 真正的死因是它的 **GBDT 全局重写了所有对的分数(把已接近完美的连通区也搅乱了)**。尺子证明连通区只要被轻微扰动(w=0.1)就掉 0.005。**v37 只重排非连通对、连通区一字不动,恰好避开这个死因。**

### 20% 冷区正例率 = 实测,不是假设(`tools/measure_cold_rate.py`)
无标签反推:随机负例 98.6% 非连通、真实正例(去掉直连边后)24.9% 非连通 → 反推非连通占比 0.621(榜单实测 0.583,吻合)→ **非连通区正例率 = 19.8%**,连通区 = 98.2%。

---

## 今日计划(6/15)— v37 压着不交,等队友的 d13_pool 原始分数

> 决定:v37 暂不提交。原始分数到手后,把冷区重排**叠加到冠军 d13_pool 之上**(理论上限更高),并顺便把 d13_pool 真正放上尺子量一量。等分数期间,把唯一杠杆(冷区排序器)推到最高,并备好部署脚本。

- [ ] **T1 — 把冷区排序信号推到最强(尺子上 A/B,只动非连通区)。** `tools/ruler_validate.py` 已证明:内容 +0.034、流行度 +0.048(单独)。今天测**组合信号**在冷区的全局 Δ:
      - `content`、`content+popularity`、`content+indeg`、`content+top5cosine`、轻量 2-tower 内容分;
      - 目标:找到冷区 Δ 最大且**与 board CNS 正交**的组合(注意 popularity 在 board 上 CNS 已部分看得到,可能不传导——以 content 为主、popularity 为辅,各权重在尺子上扫)。
      - 产出:`w_cold` 最优权重 + 最优信号组合,写死进部署脚本。
      - **T1 结果(`tools/cold_signal_search.py`)**:content_t5 +0.0343 / content_max +0.0338 / popularity +0.0482 / **content+popularity +0.0576**(尺子)。
      - ⚠️ **尺子偏差(重要,别被骗)**:尺子把冷论文图边全抹,冷区 CNS 看不到流行度(corr 仅 +0.016 是假正交),但**榜单上论文未抹、CNS 本就看得到流行度** → 流行度增益大概率不传导。**board 只用内容信号(content_t5/max,纯 paper_feature),w≈0.6~0.8;流行度先不碰。**
      - ⚠️ 连带:抹全边使尺子冷区 CNS 比榜单更弱 → **所有 Δ 是乐观上界,方向可信、幅度偏高**(榜单实际涨幅会小不少)。
- [ ] **T2 — 备好"叠加到 d13_pool"的部署脚本** `tools/build_v37_on_champion.py`:
      - 入参 `--base <d13_pool 分数.npy>`(队友给的连续分);缺省回退到 `outputs/scores/v28_cnsgnn_tuned_pool.npy`;
      - 用**完整 train 图**判 board 每对连通性 → 仅对非连通对做 `(1-w)*rank(base)+w*rank(content)` 保序重排;
      - 连通对原封不动;单一全局阈值卡 pos_rate=0.4952;
      - 自检:打印改动对数 / 翻转数 / 与 base 的一致率,确保只动非连通区。
- [ ] **T3 — 分数一到立刻做两件事**:
      1. 把 d13_pool 各成员 dump 到冷+暖 held-out,放上尺子读绝对值(锚定尺子↔榜单);
      2. 跑 T2 脚本出 `v38_champion+cold` 候选,过尺子确认 Δ>0 再提交。
- [ ] **T4(可选,空档做)— 给尺子加绝对锚点**:用我们已有的 board 已知分(v28/v34=0.962、v36=0.957)在尺子上复现其相对排序,标定"ruler Δ → board Δ"的衰减系数,让以后能估榜单绝对涨幅。

---

## 一、已经坐实的关键结论(不要再走回头路)

1. **榜单 = 两个完全不同的人群**(diag_board_dist.py 实测):
   - 连通对 ~42%:结构信号王者(metapath_ra COLD-ruler 之外 auc~0.95),CNS 已经很强。
   - **非连通冷对 ~58%**(其中 12.6% 是零引用 unseen 论文):结构/热度信号**全废**。

2. **冷区只有"内容"信号有效**(`tools/cold_holdout.py` 这把新尺子实测):
   | 信号 | COLD_auc |
   |---|---|
   | 结构(jaccard/metapath/coauthor) | 0.45~0.50(≈瞎猜) |
   | popularity 热度 | **0.115(反相关!)** |
   | 内容 feat_sim_max | **0.843** |
   | **满配冠军 CNS** | **0.8016**(见 logs/cns_coldruler.log) |

3. **决定性发现:内容(0.843)在冷区直接超过满配 CNS(0.802)。**
   → CNS 没吃透冷区内容,**有明确提分空间**。这就是通往 0.966 的路。

4. **历史负结果的统一解释**:held-out(100% 连通)上的提升全都不传导到榜单。
   - v36 GBDT 崩盘(0.95689)的真因(已被 `ruler_validate.py` 纠正)= **GBDT 全局重写所有对、搅乱了脆弱的连通区**,而非 popularity 反相关。
     (注:`cold_holdout.py` 里 popularity auc 0.115 是在 **masked 图**上算的退化特征;用**全图** refcnt 时 popularity 对冷区其实有用 +0.04。)
   - **教训:全局学习器危险在于它会动连通区;安全做法 = 只重排非连通对、连通区一字不动(v37)。**

---

## 二、明天第一优先级:做准本地验证集(省提交次数)

现有尺子 `tools/cold_holdout.py` 已能正确分离冷/连通子群,但有两个**标定偏差**要修:

- [ ] **修连通性判据过度判负**:masked 图让 85% 被判非连通(真实 65.7%)。
      榜单上用**全图**判连通(不 mask),所以判据应在**完整 train 图**上算,只对"零热度论文"强制归冷区。
- [ ] **让冷/连通混合比例对齐榜单 58/42**(目前 65/35),调 `COLD_PAPER_FRAC`/`WARM_FRAC`。
- [ ] **校准锚点**:用尺子复现已知榜单排序 —— 必须满足
      `v34 ≳ v28 > v31/v33 > v35 ≫ v36`。只要尺子能把 v36 判为最差、v34 最好,就算可信。
      (v36 已被反推为最差 ✓;补充 v34/v28 的 ruler 分数即可锚定。)

**目标产出**:一把"ruler 分数 ↔ 榜单分数"单调对应的尺子。之后每个候选先过尺子。

---

## 三、第二优先级:内容主导的冷区注入(主攻提分)

已验证内容 > CNS(冷区)。做**分区间预测**,把冷区交给内容:

- [ ] **Step 1 — 先确认 blend 在尺子冷区涨**(最便宜,已有素材):
      用本次 dump 的 CNS 冷区分数(`logs/cns_cold.npz`,正在生成)+ 在同一批 pair 上算 feat_sim_max,
      扫 `w`:`score = (1-w)*rank(CNS) + w*rank(content)`,看 COLD_mF1/auc 峰值。
      预期 w 在 0.4~0.7 时 auc 冲到 ~0.86+(超过 CNS 0.802 和 content 0.843)。
- [ ] **Step 2 — 增强冷区内容排序器**(把 0.843 再往上推):
      - feat_sim_max 与 feature_sim(mean)、top-k 余弦组合;
      - 轻量 2-tower 内容模型(纯 paper_feature + author profile,**不含任何热度/度/结构**,
        否则重蹈 v36),用 cold_holdout 的 COLD_auc 早停。**严禁 popularity/degree 特征。**
- [ ] **Step 3 — 组装可提交分数(board)**:
      - `board_cns` = v34 全图分数;
      - `board_content` = feat_sim_max(对 unseen 论文也能算,只需 paper_feature);
      - 用**完整 train 图**判 board 每对的连通性;
      - 连通对:用 CNS;非连通对:`(1-w)*rank(CNS) + w*rank(content)`(w 取尺子最优);
      - 单一全局阈值卡 pos_rate=0.4952 出二值。
- [ ] **Step 4 — 提交前必过尺子**:ruler 的 ALL_mF1 必须 > 纯 CNS 基线,且锚点排序不乱,才提交。

---

## 四、风险与纪律

- **每次只改一处**,A/B 干净对比(避免"一堆模型互相稀释"的老问题)。
- **绝不全局重写分数**(v36 死因);只在非连通区内做保序重排,连通区原封不动。
- 分区间组合的**尺度对齐**用 rank-normalize(无需标签,榜单可部署),阈值卡固定 pos_rate。
- 冠军 **v34=0.96219** 永远是 final 兜底;只有尺子明确预示涨才花提交次数。

---

## 五、关键文件索引

| 文件 | 作用 |
|---|---|
| `tools/cold_holdout.py` | 归纳式冷尺子(抹论文边→非连通冷正例);保存 `logs/cold_holdout.npz` |
| `tools/cold_regime_eval.py` | 分区间评估器(结构 vs 内容 vs 分区间) |
| `tools/eval_cnsgnn.py --cold-ruler` | 把 CNS 真实跑到冷尺子,测真冷区 auc(0.8016) |
| `logs/cns_cold.npz` | CNS 冷区 dump(明天直接试 blend，正在生成) |
| `tools/diag_v36_flips.py` | v36 崩盘机理诊断 |
| `tools/kaggle_submit.py` | 提交(CLI 2.2.0 卡 0% 的 workaround，必须用它) |
| `outputs/scores/v28_cnsgnn_tuned_pool.npy` | v34/v28 的 board CNS 分数 |

提交命令:
```
python tools/kaggle_submit.py -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/<file>.csv -m "<msg>"
```

**一句话**:方向已找准 = 冷区用内容、连通区用 CNS、分区间融合;先把尺子做准,再小步快跑提交。冲！
