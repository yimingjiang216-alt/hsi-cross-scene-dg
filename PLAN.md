# 面向跨场景高光谱遥感分类的单源域泛化方法研究 - 实验与写作推进计划

**论文题目**：面向跨场景高光谱遥感分类的单源域泛化方法研究  
**英文题目**：Single-Source Domain Generalization for Cross-Scene Hyperspectral Image Classification

---

## 1. 仓库文件结构

```text
hsi-cross-scene-dg/
├── README.md                       # 项目说明、方法结构与实验结果汇总
├── THESIS_DRAFT.md                 # 五章毕业论文正文初稿
├── PLAN.md                         # 实验与论文推进计划
├── train.py                        # 基线模型 SDEnet 训练与评测脚本
├── train_ours.py                   # 本文方法 PSSD-Net 训练、评测与消融实验脚本
├── plot_results.py                 # 实验图表与分类预测图生成脚本
├── datasets.py                     # 跨场景数据集加载器（LongKou / HyRANK / Houston / Pavia）
├── utils_HSI.py                    # 评价指标计算（OA / AA / Kappa）与分卷自动合并
├── con_losses.py                   # 监督对比学习损失函数 (SupConLoss)
├── network/
│   ├── generator.py                # 基线域扩展生成器
│   ├── discriminator.py            # 基线特征提取与分类判别器
│   ├── morph_layers2D_torch.py     # 形态学空谱算子层
│   └── physics_shape_net.py        # 本文方法：物理散射随机化 + 光谱导数形状流 + 正交特征解耦
├── results_data/                   # 实验原始数据表格 (.csv) 与混淆矩阵 (.json)
├── checkpoints/                    # 训练完成的模型权重 (.pkl)
├── datasets/                       # 四组跨场景高光谱数据集 (.mat)
└── figure/                         # 论文插图与全图分类预测对比图 (.png)
```

---

## 2. 方法设计概要（对应论文第三章）

针对基线方法 `SDEnet`（*IEEE TIP 2023*）在跨场景高光谱分类中的三点不足，本文设计了 `PSSD-Net`，包含三个核心模块（实现在 [`network/physics_shape_net.py`](./network/physics_shape_net.py)）：

1. **物理波长感知的光谱域随机化（`WavelengthPhysicalRandomization`）**
   * 模拟跨场景太阳高度角与阴影引起的乘性缩放 $\alpha$，以及大气瑞利/米氏散射引起的波长幂律加性偏移 $\beta \cdot \tilde{\lambda}_c^{-\gamma}$：
     $$X_{\text{phys}}(c) = \alpha \cdot X_0(c) + \beta \cdot \sigma_X \cdot \text{Norm}(\tilde{\lambda}_c^{-\gamma}) + \epsilon$$
2. **光谱导数形状引导的双流编码器（`SpectralShapeDisentangledDiscriminator`）**
   * 沿光谱维度计算一阶差分（斜率 $\Delta^1 X$）与二阶差分（曲率 $\Delta^2 X$），消除平滑加性大气偏移影响，通过一维跨波段门控 `SpectralShapeGate` 提取吸收峰形状特征并与原始空谱特征融合。
3. **正交特征解耦与类别均衡优化（`OrthogonalDisentangleLoss`）**
   * 分离场景不变物质特征 $Z_{\text{inv}}$ 与场景变化环境特征 $Z_{\text{env}}$，施加余弦正交约束 $\mathcal{L}_{\text{orth}}$，配合逆频率类别加权抑制跨场景长尾少数类坍塌。

---

## 3. 六周推进安排

| 周次 | 阶段任务 | 具体内容 | 产出物 |
| :--- | :--- | :--- | :--- |
| 第 1 周 | 文献调研与代码梳理 | 阅读 `SDEnet`、`LDGnet`、`TSTnet` 等跨场景高光谱分类文献，梳理 `datasets.py` 与 `network/physics_shape_net.py` 代码结构。 | 文献综述笔记与开题报告 |
| 第 2 周 | 基线模型复现 | 运行 `train.py` 复现基线模型在 LongKou、HyRANK、Houston、Pavia 四组数据集上的表现。 | 基线模型测试记录 |
| 第 3 周 | 本文方法训练与调参 | 运行 `train_ours.py` 训练完整模型 `PSSD-Net`，测试不同正交损失权重与学习率配置。 | 四组场景最佳模型权重 (`checkpoints/*.pkl`) |
| 第 4 周 | 消融实验与少数类分析 | 在 Houston 数据集上完成四阶段消融实验，统计 Pavia、HyRANK、LongKou 各单个类别的召回率变化。 | 原始数据表格 (`results_data/*.csv`) |
| 第 5 周 | 图表绘制与结果整理 | 运行 `plot_results.py` 导出全图分类预测对比图、光谱导数分析图与 t-SNE 特征聚类图。 | 论文全部配图 (`figure/*.png`) |
| 第 6 周 | 论文撰写与修改 | 按五章结构完成毕业论文正文撰写、格式排版与查重修改。 | 毕业论文定稿 (`THESIS_DRAFT.md`) |

---

## 4. 毕业论文五章结构

* **第一章 绪论**
  * 1.1 研究背景与意义
  * 1.2 跨场景光谱漂移成因与单源域泛化问题定义
  * 1.3 国内外研究现状
  * 1.4 本文主要研究内容与章节安排
* **第二章 相关理论与技术基础**
  * 2.1 高光谱大气辐射传输机理与光谱导数不变性分析
  * 2.2 数学形态学空谱算子与监督对比学习
* **第三章 基于物理引导域随机化与光谱形状解耦的跨场景分类方法**
  * 3.1 总体网络架构
  * 3.2 物理波长感知的光谱域随机化生成模块
  * 3.3 光谱导数形状引导的双流特征编码器
  * 3.4 正交特征解耦与类别均衡优化目标
* **第四章 跨场景高光谱遥感分类实验与分析**
  * 4.1 四组跨场景实验数据集介绍
  * 4.2 实验环境配置与评价指标
  * 4.3 跨场景基准定量对比与全图可视化分析
  * 4.4 消融实验分析
  * 4.5 目标域特征空间 t-SNE 可解释性分析
  * 4.6 跨场景长尾少数类坍塌现象的实验发现与破解机制分析
* **第五章 总结与展望**
