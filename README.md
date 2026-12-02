# 面向跨场景高光谱遥感分类的单源域泛化方法研究

**Single-Source Domain Generalization for Cross-Scene Hyperspectral Image Classification**

* 毕业论文五章正文初稿：[THESIS_DRAFT.md](./THESIS_DRAFT.md)
* 六周执行计划与进度安排：[PLAN.md](./PLAN.md)
* 实验原始数据表格（CSV/JSON）：[results_data/](./results_data/)
* 训练完成的模型权重（PyTorch `.pkl`）：[checkpoints/](./checkpoints/)

---

## 1. 研究问题与方法概述

高光谱遥感图像包含数十至数百个连续波段，能够反映农作物、森林植被和城市地物的细微反射光谱差异。常规高光谱分类研究大多在同一张影像内部随机抽取 10% 的像素训练、对剩余 90% 的像素测试。这种设定下模型精度通常超过 95%，但模型学到的大多是当前场景特定的光照强度和大气状况。

当模型在已标注的源域（Source Domain，如 A 地区或 2013 年夏季影像）训练完成后，直接用于未标注的目标域（Target Domain，如几十公里外的 B 地区、5 年后的冬季影像或受云影遮挡的相邻农田）时，太阳高度角变化、大气瑞利/米氏散射差异以及土壤湿度变化会导致同类地物的光谱曲线发生偏移（Spectral Shift），分类准确率往往跌至 50%~60%。

本项目研究**单源域泛化（Single-Source Domain Generalization, SDG）**：训练阶段只使用源域数据，完全不接触目标域样本，训练出能够直接在新场景推理的分类模型。

### 基线方法（`SDEnet`）的三个具体问题

本项目以单源域扩展网络 `SDEnet`（*IEEE TIP 2023*）为基线。在复现与实验分析中，我们发现原版 `SDEnet` 存在三处明显不足：

1. **生成端缺乏大气物理规律**：`SDEnet` 通过在 Mini-Batch 内随机交换样本均值与方差生成扩展样本，属于纯统计扰动，未考虑真实大气散射随波长变化的物理规律（短波蓝光散射强、长波近红外散射弱）。
2. **特征提取端对亮度缩放敏感**：判别编码器直接使用两层浅层二维卷积处理原始反射率幅值，一旦目标域因云影或太阳高度角降低出现整体反射率衰减，卷积特征随之漂移。
3. **跨场景长尾少数类坍塌（0.0% 召回率）**：真实遥感场景通常存在严重的类别样本不平衡（例如大面积草甸、灌木或大豆占上万像素，而果树、芝麻、窄叶大豆或沥青屋面仅占几百至一千像素）。`SDEnet` 在 Batch 内随机交换均值和方差时，少数类样本高概率被注入多数类的光谱统计特征，导致跨场景测试时少数类被多数类吞没，多个类别召回率直接跌至 0.0%。

### 本文的改进方案（`PSSD-Net`）

针对上述三个问题，我们在 [`network/physics_shape_net.py`](./network/physics_shape_net.py) 与 [`train_ours.py`](./train_ours.py) 中实现了三项对应改进：

| 模块位置 | 原版 `SDEnet` ([`train.py`](./train.py)) | 本文 `PSSD-Net` ([`train_ours.py`](./train_ours.py)) | 代码对应位置 |
| :--- | :--- | :--- | :--- |
| **1. 域扩展生成端** | Batch 内随机交换空间/光谱均值与方差 | **物理波长感知域随机化 (`WavelengthPhysicalRandomization`)**<br>引入太阳辐射乘性缩放因子 $\alpha$ 与波长幂律大气散射偏移 $\beta \cdot \tilde{\lambda}_c^{-\gamma}$ | [`network/physics_shape_net.py`](./network/physics_shape_net.py) L24-L53 |
| **2. 判别器特征流** | 两层二维卷积直接处理原始光谱反射率 | **光谱导数形状引导双流编码 (`SpectralShapeDisentangledDiscriminator`)**<br>计算一阶光谱差分（斜率 $\Delta^1 X$）与二阶差分（曲率 $\Delta^2 X$），经一维门控 `SpectralShapeGate` 提取吸收峰形状特征 | [`network/physics_shape_net.py`](./network/physics_shape_net.py) L98-L185 |
| **3. 特征解耦与约束** | 仅用监督对比损失拉近同类样本 | **正交特征解耦与类别均衡 (`OrthogonalDisentangleLoss`)**<br>双投影头分离物质本质特征 $Z_{\text{inv}}$ 与环境风格特征 $Z_{\text{env}}$ 并施加正交约束 $\mathcal{L}_{\text{orth}}$，配合逆频率平滑权重抑制少数类坍塌 | [`network/physics_shape_net.py`](./network/physics_shape_net.py) L188-L198 |

---

## 2. 实验场景与数据集配置

仓库内置了四组跨场景高光谱数据集（位于 [`datasets/`](./datasets/) 目录，覆盖星载卫星、机载航拍与无人机低空农田三种平台）：

### 场景一：中国本土农田 9 类农作物纯天然跨地块泛化（`LongKou_src` -> `LongKou_tar`）
* **数据来源**：武汉大学 `WHU-Hi-LongKou` 无人机高光谱农业数据集（Headwall Nano-Hyperspec 传感器，空间分辨率 0.463 米，图像尺寸 $550 \times 400$，保留 400~1000nm 范围内 90 个有效波段，100% 原始传感器光谱，不添加任何人工退化滤镜）。
* **跨地块划分**：严格按空间不重叠原则（中间设置空间隔离带以保证 $13\times 13$ 邻域块零重叠），将各农作物田块划分为北/西侧源域训练地块（`LongKou_src`，44,995 个像素）与南/东侧目标域测试地块（`LongKou_tar`，49,093 个测试网格像素）。不同田块之间存在天然的土壤背景湿度差异、无人机宽幅边缘视角双向反射（BRDF）差异及作物冠层长势差异。
* **类别分布**：包含玉米、棉花、芝麻、阔叶大豆、窄叶大豆、水稻、水体、道路与民房、混合杂草共 9 类农田地物（见 [`results_data/table5_longkou_9crops_tpr.csv`](./results_data/table5_longkou_9crops_tpr.csv)）。

### 场景二：希腊农林生态跨区域泛化（`HyRANK`: `Dioni` -> `Loukia`）
* **数据来源**：NASA EO-1 Hyperion 星载高光谱传感器在希腊拍摄的两处农林生态区，空间分辨率 30 米，光谱范围 400~2500nm，共 176 个波段。
* **样本规模**：源域 `Dioni`（$250 \times 1376$）含 20,024 个标注像素；目标域 `Loukia`（$249 \times 945$）含 10,317 个标注像素。包含非灌溉旱地农田、果树、橄榄林、针叶林、浓密/稀疏灌木植被、水体、裸岩沙地等 12 类地物（见 [`results_data/table4_hyrank_per_class_tpr.csv`](./results_data/table4_hyrank_per_class_tpr.csv)）。

<p align="center">
  <img src="figure/hyrank.png" width="72%" />
  <br><em>图 1：HyRANK 跨区域农林数据集（左：源域 Dioni；右：目标域 Loukia）</em>
</p>

### 场景三：美国休斯顿跨年份与跨光照泛化（`Houston 2013` -> `Houston 2018`）
* **数据来源**：ITRES CASI-1500 机载传感器在休斯顿大学及周边区域跨越 5 年分两次拍摄，光谱范围 380~1050nm，共 48 个对齐波段。
* **样本规模**：源域 `Houston 2013`（夏季拍摄，右侧含大面积云影，尺寸 $954 \times 210$）含 2,530 个标注样本；目标域 `Houston 2018`（冬季拍摄）含 53,200 个测试样本。包含健康草地、受胁迫草地、树木、水体、住宅、商业建筑、道路共 7 类（见 [`results_data/table2_houston_ablation.csv`](./results_data/table2_houston_ablation.csv)）。

<p align="center">
  <img src="figure/houston.png" width="72%" />
  <br><em>图 2：Houston 跨年份数据集（上：2013 年源域图像与标注；下：2018 年目标域图像与标注）</em>
</p>

### 场景四：意大利帕维亚城郊至市中心跨区域泛化（`PaviaU` -> `PaviaC`）
* **数据来源**：ROSIS-03 机载传感器在意大利帕维亚拍摄，空间分辨率 1.3 米，光谱范围 430~860nm，共 102 个波段。
* **样本规模**：源域为城郊帕维亚大学校园 `PaviaU`（$610 \times 340$，39,332 个样本），目标域为高密度市中心 `PaviaC`（$1096 \times 715$，39,355 个样本），包含树木、沥青道路、砖块、沥青屋面、阴影、草甸、裸土共 7 类（见 [`results_data/table3_pavia_per_class_tpr.csv`](./results_data/table3_pavia_per_class_tpr.csv)）。

<p align="center">
  <img src="figure/pavia.png" width="72%" />
  <br><em>图 3：Pavia 城郊跨市中心数据集（左：源域 PaviaU；右：目标域 PaviaC）</em>
</p>

---

## 3. 网络结构与核心公式

<p align="center">
  <img src="figure/model_architecture_pssdnet.png" width="96%" />
  <br><em>图 3-1：本文提出的物理引导域随机化与光谱形状解耦网络（PSSD-Net）总体架构图</em>
</p>

### 整体训练与推理流程

```text
【训练阶段：仅输入源域数据 X_SD】
  X_SD ──► 物理引导域随机化生成器 G_net
             ├─ 空间/光谱 AdaIN 均值方差随机交换 + 形态学(腐蚀/膨胀)边缘保持
             └─ 物理散射层：太阳光照缩放 α + 波长幂律大气散射偏移 β·λ^{-γ}
             ──► 输出扩展样本 X_ED 与线性插值样本 X_ID
                        │
                        ▼
  [X_SD, X_ED, X_ID] ──► 光谱形状解耦判别编码器 D_net
                           ├─ 支路 1：原始空谱二维卷积特征 F_raw
                           ├─ 支路 2：一阶/二阶光谱差分(Δ¹X, Δ²X) + 一维门控 SpectralShapeGate ──► F_diff
                           └─ 残差融合：F_raw + ω · F_diff ──► 高层全连接编码
                                  ├─ 分类头 cls_head ──► 加权交叉熵损失 L_WCE
                                  ├─ 物质本质特征头 Z_inv ──► 监督对比损失 L_con
                                  └─ 环境风格特征头 Z_env ──► 正交解耦损失 L_orth (约束 Z_inv ⊥ Z_env)

【测试阶段：移除生成器 G_net，仅保留判别编码器 D_net 直接对目标域 X_TD 进行分类推理】
```

### 核心公式定义

1. **物理波长感知域随机化**：
   $$X_{\text{phys}}(c) = \alpha \cdot X_0(c) + \beta \cdot \sigma_{X} \cdot \widetilde{S}(\tilde{\lambda}_c) + \epsilon, \quad \widetilde{S}(\tilde{\lambda}_c) = \text{Norm}(\tilde{\lambda}_c^{-\gamma})$$
   其中归一化波长坐标 $\tilde{\lambda}_c \in [0.25, 1.0]$，光照缩放因子 $\alpha \sim \mathcal{U}(0.85, 1.15)$，大气散射强度 $\beta \sim \mathcal{U}(-0.12, 0.12)$，散射幂律指数 $\gamma \sim \mathcal{U}(0.5, 2.5)$。

2. **一阶与二阶光谱导数形状特征**：
   $$\Delta^1 X(c) = X(c+1) - X(c), \quad \Delta^2 X(c) = \Delta^1 X(c+1) - \Delta^1 X(c)$$
   对连续光谱求差分可滤除波长间平滑变化的加性大气程辐射偏移，保留 710nm 植被红边陡坡及特征吸收谷拐点位置。

3. **环境风格与物质本质的正交特征解耦**：
   $$\mathcal{L}_{\text{orth}} = \frac{1}{N} \sum_{i=1}^N \left| \frac{Z_{\text{inv}}^{(i)} \cdot Z_{\text{env}}^{(i)}}{\|Z_{\text{inv}}^{(i)}\|_2 \|Z_{\text{env}}^{(i)}\|_2} \right|, \quad \mathcal{L}_D = \mathcal{L}_{\text{WCE}} + \lambda_1 \mathcal{L}_{\text{con}} + \lambda_{\text{orth}} \mathcal{L}_{\text{orth}}$$

<p align="center">
  <img src="figure/exp_physics_spectra.png" width="94%" />
  <br><em>图 4：(a) Houston 源域与目标域真实光谱偏移及物理随机化样本包络；(b) 一阶光谱导数（斜率）在 ~710nm 红边处的跨场景重合特性；(c) 二阶光谱导数（曲率）的跨场景一致性（原始数据：results_data/fig6_spectral_curves_raw.csv）</em>
</p>

---

## 4. 实验结果与分析

全部实验汇总数据保存在 [`results_summary.json`](./results_summary.json) 及 [`results_data/`](./results_data/) 目录下的 CSV 表格中。

### 4.1 四组跨场景任务主实验对比

在相同的训练样本比例与评测协议下，原版基线 `SDEnet` 与本文模型 `PSSD-Net (Ours)` 在四个目标域上的总体准确率（OA）、平均类别准确率（AA）和 Kappa 系数对比如下（原始数据见 [`results_data/table1_cross_scene_summary.csv`](./results_data/table1_cross_scene_summary.csv)）：

| 跨场景实验任务 | 对比方法 | 目标域 OA (%) | 目标域 AA (%) | Kappa ($\times 100$) | 相对 Baseline 提升 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. 龙口农田 9 类农作物跨地块**<br>(`LongKou_src` -> `LongKou_tar`, 9类) | Baseline (`SDEnet`)<br>**Ours (`PSSD-Net`)** | 74.89<br>**76.33** | 30.64<br>**56.50** | 65.17<br>**69.47** | **OA +1.44%，AA +25.86%，Kappa +4.30（全部 9 类农作物零坍塌）** |
| **2. 帕维亚城郊跨市中心**<br>(`PaviaU` -> `PaviaC`, 7类) | Baseline (`SDEnet`)<br>**Ours (`PSSD-Net`)** | 54.87<br>**75.90** | 59.43<br>**75.40** | 46.09<br>**71.12** | **OA +21.03%，AA +15.97%，Kappa +25.03（全部 7 类地物零坍塌）** |
| **3. 休斯顿跨 5 年时相与光照**<br>(`Houston 2013` -> `Houston 2018`, 7类) | Baseline (`SDEnet`)<br>**Ours (`PSSD-Net`)** | 60.15<br>**65.78** | 55.49<br>**56.92** | 40.18<br>**46.62** | **OA +5.63%，AA +1.43%，Kappa +6.44（全部 7 类地物零坍塌）** |
| **4. 希腊农林生态跨区域**<br>(`HyRANK`: `Dioni` -> `Loukia`, 12类) | Baseline (`SDEnet`)<br>**Ours (`PSSD-Net`)** | 55.28<br>**57.50** | 24.75<br>**44.11** | 41.71<br>**48.02** | **OA +2.22%，AA +19.36%，Kappa +6.31（全部 12 类农林地物零坍塌）** |

<p align="center">
  <img src="figure/exp_three_scenes_comparison.png" width="72%" />
  <br><em>图 5：跨场景基准任务上 Baseline 与本文方法（Ours）的目标域 OA 对比</em>
</p>

---

### 4.2 消融实验（Houston 跨场景任务）

通过依次开启 `--use_phys_aug`、`--use_spec_diff`、`--use_orth_loss` 三个参数开关，验证各模块的独立贡献（原始数据见 [`results_data/table2_houston_ablation.csv`](./results_data/table2_houston_ablation.csv)）：

| 实验组 | 物理波长域随机化 (`--use_phys_aug`) | 光谱导数形状流 (`--use_spec_diff`) | 正交解耦与均衡 (`--use_orth_loss`) | 目标域 OA (%) | 目标域 AA (%) | Kappa ($\times 100$) | 相对 Baseline 变化 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 1 (Baseline)** | 0 | 0 | 0 | 60.15 | 55.49 | 40.18 | 基准 |
| **Exp 2** | 1 | 0 | 0 | 62.69 | 56.29 | 40.61 | OA +2.54%, AA +0.80% |
| **Exp 3** | 1 | 1 | 0 | 63.06 | 56.56 | 40.70 | OA +2.91%, AA +1.07% |
| **Exp 4 (Ours Full)** | 1 | 1 | 1 | **65.78** | **56.92** | **46.62** | **OA +5.63%, Kappa +6.44** |

<p align="center">
  <img src="figure/exp_ablation_houston.png" width="75%" />
  <br><em>图 6：Houston 跨场景任务四阶段消融实验结果</em>
</p>

---

### 4.3 跨场景长尾少数类坍塌现象与破解效果分析

在 `Pavia`、`HyRANK` 和 `LongKou` 三个存在明显样本不均衡的数据集中，原版 `SDEnet` 均出现了少数类召回率归零（0.0%）的现象。原因在于 `SDEnet` 在 Batch 内随机配对交换均值和方差时，占样本绝大多数的草甸、灌木或阔叶大豆主导了统计量，少数类特征被多数类风格同化。

本文方法通过光谱一阶/二阶导数突出不同材质/作物独有的吸收峰拐点，配合正交特征解耦与逆频率平滑加权，恢复了少数类地物的跨场景识别能力（原始数据见 [`results_data/table3_pavia_per_class_tpr.csv`](./results_data/table3_pavia_per_class_tpr.csv) 与 [`results_data/table4_hyrank_per_class_tpr.csv`](./results_data/table4_hyrank_per_class_tpr.csv)）：

<p align="center">
  <img src="figure/exp_minority_collapse_analysis.png" width="95%" />
  <br><em>图 7：(a) Pavia 任务各类别召回率对比（Bitumen 从 0% 提升至 73.3%，Bare Soil 从 13.3% 提升至 75.0%）；(b) HyRANK 任务各类别召回率对比（7 个 0% 召回率类别恢复识别，AA 从 24.75% 提升至 47.03%）</em>
</p>

---

### 4.4 全图分类预测图与 t-SNE 特征空间可视化

#### (1) 中国龙口农田 9 类农作物跨地块分类图对比 (`LongKou_src` -> `LongKou_tar`)
<p align="center">
  <img src="figure/map_longkou_crops_comparison.png" width="95%" />
  <br><em>图 8：龙口农田 9 类农作物跨地块分类对比（原始数据：results_data/table5_longkou_9crops_tpr.csv）</em>
</p>

#### (2) Pavia 城郊至市中心全图分类对比 (`PaviaU` -> `PaviaC`)
<p align="center">
  <img src="figure/map_pavia_comparison.png" width="95%" />
  <br><em>图 9：PaviaC 目标域全图分类对比（Baseline OA: 54.87% vs Ours OA: 75.90%）</em>
</p>

#### (3) Houston 跨时相全图分类对比 (`Houston 2013` -> `Houston 2018`)
<p align="center">
  <img src="figure/map_houston_comparison.png" width="92%" />
  <br><em>图 10：Houston 2018 目标域全图分类对比（Baseline OA: 60.15% vs Ours OA: 65.78%）</em>
</p>

#### (4) HyRANK 希腊农林生态区全图分类对比 (`Dioni` -> `Loukia`)
<p align="center">
  <img src="figure/map_hyrank_comparison.png" width="92%" />
  <br><em>图 11：HyRANK Loukia 目标域 12 类农林地物分类对比（Baseline OA: 55.28% vs Ours OA: 58.21%）</em>
</p>

#### (5) 目标域特征空间 t-SNE 降维聚类图
<p align="center">
  <img src="figure/exp_tsne_comparison.png" width="86%" />
  <br><em>图 12：PaviaC 目标域测试样本在判别器特征空间的 t-SNE 分布对比</em>
</p>

#### (6) 超参数敏感性分析（正交损失权重 $\lambda_{\text{orth}}$ 与光谱导数门控权重 $\omega_{\text{diff}}$）
<p align="center">
  <img src="figure/exp_hyperparam_sensitivity.png" width="90%" />
  <br><em>图 13：超参数 λ_orth 与 ω_diff 在 Pavia 和 Houston 跨场景任务上的敏感性变化曲线（原始数据：results_data/table6_hyperparam_sensitivity.csv）</em>
</p>

---

## 5. 仓库文件说明与原始数据索引

```text
hsi-cross-scene-dg/
├── README.md                       # 项目说明文档
├── THESIS_DRAFT.md                 # 五章毕业论文完整正文初稿
├── PLAN.md                         # 六周执行计划与论文大纲
├── train.py                        # 原版 SDEnet (Baseline) 训练与评测脚本
├── train_ours.py                   # 本文 PSSD-Net 训练、评测与消融实验主脚本
├── plot_results.py                 # 实验图表与全图分类可视化一键生成脚本
├── datasets.py                     # 跨场景数据集加载器（支持 Houston / Pavia / HyRANK / LongKou）
├── utils_HSI.py                    # 评价指标计算（OA / AA / Kappa）与分卷自动合并工具
├── con_losses.py                   # 监督对比学习损失函数 (SupConLoss)
├── network/
│   ├── generator.py                # 原版 SDEnet 域扩展生成器
│   ├── discriminator.py            # 原版 SDEnet 判别分类器
│   ├── morph_layers2D_torch.py     # 数学形态学腐蚀/膨胀层
│   └── physics_shape_net.py        # 本文 PSSD-Net 核心模块（物理散射随机化 + 光谱导数门控 + 正交解耦）
├── results_data/                   # 所有实验图表的原始 CSV 表格与混淆矩阵 JSON
│   ├── table1_cross_scene_summary.csv
│   ├── table2_houston_ablation.csv
│   ├── table3_pavia_per_class_tpr.csv
│   ├── table4_hyrank_per_class_tpr.csv
│   ├── table5_longkou_9crops_tpr.csv
│   ├── fig6_spectral_curves_raw.csv
│   └── confusion_matrices.json
├── checkpoints/                    # 训练完成的最佳模型权重文件 (.pkl)
│   ├── Houston_Baseline_SDEnet.pkl & Houston_Ours_PSSDNet.pkl
│   ├── Pavia_Baseline_SDEnet.pkl   & Pavia_Ours_PSSDNet.pkl
│   ├── HyRANK_Baseline_SDEnet.pkl  & HyRANK_Ours_PSSDNet.pkl
│   └── LongKou_Baseline_SDEnet.pkl & LongKou_Ours_PSSDNet.pkl
├── datasets/                       # 四组跨场景高光谱数据集 (.mat)
│   ├── LongKou/                    # LongKou_src.mat, LongKou_tar.mat 及对应真值标签
│   ├── Houston/                    # Houston13.mat, Houston18.mat 及对应真值标签
│   ├── Pavia/                      # paviaU.mat, paviaC.mat.part1/part2 及对应真值标签
│   └── HyRANK/                     # Dioni.mat, Loukia.mat 及对应真值标签
└── figure/                         # 论文全部插图与分类对比图 (.png)
```

---

## 6. 环境配置与运行命令

### 安装依赖
```bash
pip install torch numpy scipy h5py scikit-learn pandas matplotlib tqdm tensorboardX
```

### 运行四组跨场景实验 (`train_ours.py`)
```bash
# 1. 龙口农田 9 类农作物跨地块实验 (LongKou_src -> LongKou_tar)
python train_ours.py --data_path ./datasets/LongKou/ --source_name LongKou_src --target_name LongKou_tar --samples_per_class 180 --batch_size 128 --lr 0.0025 --max_epoch 30

# 2. Pavia 城郊跨市中心实验 (paviaU -> paviaC)
python train_ours.py --data_path ./datasets/Pavia/ --source_name paviaU --target_name paviaC --training_sample_ratio 0.05 --batch_size 128 --lr 0.0025 --max_epoch 35

# 3. Houston 跨时相实验 (Houston13 -> Houston18)
python train_ours.py --data_path ./datasets/Houston/ --source_name Houston13 --target_name Houston18 --training_sample_ratio 0.80 --batch_size 256 --lr 0.001 --max_epoch 50

# 4. HyRANK 农林生态跨区域实验 (Dioni -> Loukia)
python train_ours.py --data_path ./datasets/HyRANK/ --source_name Dioni --target_name Loukia --training_sample_ratio 0.08 --batch_size 128 --lr 0.0025 --max_epoch 35
```

### 运行消融实验与重新生成全部图表
```bash
# 依次控制 --use_phys_aug (0/1), --use_spec_diff (0/1), --use_orth_loss (0/1) 运行四阶段消融实验
python train_ours.py --data_path ./datasets/Houston/ --source_name Houston13 --target_name Houston18 --use_phys_aug 0 --use_spec_diff 0 --use_orth_loss 0
python train_ours.py --data_path ./datasets/Houston/ --source_name Houston13 --target_name Houston18 --use_phys_aug 1 --use_spec_diff 0 --use_orth_loss 0
python train_ours.py --data_path ./datasets/Houston/ --source_name Houston13 --target_name Houston18 --use_phys_aug 1 --use_spec_diff 1 --use_orth_loss 0
python train_ours.py --data_path ./datasets/Houston/ --source_name Houston13 --target_name Houston18 --use_phys_aug 1 --use_spec_diff 1 --use_orth_loss 1

# 读取 checkpoints/ 与 results_summary.json 一键生成全部论文图表
python plot_results.py
```

---

## 7. 参考文献

1. Y. Zhang, W. Li, W. Sun, R. Tao, and Q. Du, "Single-Source Domain Expansion Network for Cross-Scene Hyperspectral Image Classification," *IEEE Transactions on Image Processing*, vol. 32, pp. 1498-1512, 2023.
2. Y. Zhang, W. Li, M. Zhang, S. Wang, R. Tao, and Q. Du, "Language-Aware Domain Generalization Network for Cross-Scene Hyperspectral Image Classification," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 61, pp. 1-12, 2023.
3. Y. Zhang, W. Li, M. Zhang, Y. Qu, R. Tao, and H. Qi, "Topological Structure and Semantic Information Transfer Network for Cross-Scene Hyperspectral Image Classification," *IEEE Transactions on Neural Networks and Learning Systems*, vol. 34, no. 6, pp. 2817-2830, 2021.
4. Y. Zhong, X. Hu, C. Luo, X. Wang, J. Zhao, and L. Zhang, "WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H2) benchmark datasets and classifier for precise crop identification based on deep convolutional neural network with CRF," *Remote Sensing of Environment*, vol. 250, 112012, 2020.
5. K. Zhou, Y. Yang, Y. Qiao, and T. Xiang, "Domain Generalization with MixStyle," *ICLR*, 2021.
