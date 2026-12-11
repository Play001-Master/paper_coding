# ASD 抑制控制 ALE × AHBA 影像转录组分析代码包

本压缩包按照分析步骤整理了此前讨论的代码，并对文件命名、路径和方法学注意事项做了统一。

## 一、建议分析顺序

| 顺序 | 脚本 | 用途 |
|---|---|---|
| 00 | `00_environment_check.py` | 检查 Python 环境和依赖 |
| 01 | `01_inspect_input_files.py` | 检查项目文件 |
| 02 | `02_extract_AAL_ROI_from_NIfTI.py` | 从 ALE NIfTI 按 AAL 提取 ROI 指标 |
| 03 | `03_extract_AHBA_expression_abagen.py` | Abagen 提取 AHBA 表达 |
| 04 | `04_match_ALE_AHBA.py` | ALE 与 AHBA 按 ROI 标签匹配 |
| 05 | `05_Spearman_BH_FDR.py` | Spearman + BH-FDR |
| 06 | `06_PLS1_exploratory.py` | 探索性 PLS1、权重、VIP、五折 CV |
| 07 | `07_PLS1_bootstrap.py` | PLS1 普通 ROI bootstrap |
| 08 | `08_BrainSMASH_spatial_null.py` | BrainSMASH 全局空间 Null 检验 |
| 09 | `09_enrichment_input_prepare.py` | 准备后续富集分析基因列表 |

## 二、项目路径

脚本默认项目目录：

`E:\桌面的文件\ALE论文撰写\文章3——自闭症的抑制控制的ale元分析\ABHB\temp`

如果实际路径不同，请在各脚本开头修改 `BASE_DIR` / `base_dir`。

默认 AAL 文件：

`aal.nii.gz`

## 三、重要输入文件

建议目录中至少有：

- `aal.nii.gz`
- 未阈值化 ALE Z-score NIfTI（建议命名 `ASD_ALE_Z.nii`）
- Abagen 输出目录 `AHBA_results`
- `ASD_ALE_ROI_Zscore.csv`
- `AHBA_results\ASD_AHBA_expression.csv`

如果已有 `ASD_ALE_AHBA_Matched_105ROI.csv`，可以从步骤 05 开始。

## 四、安装依赖

在 AHBA 环境的 CMD 中运行：

```bash
C:\Users\49362\anaconda3\envs\AHBA\python.exe -m pip install numpy pandas scipy nibabel matplotlib scikit-learn brainsmash
```

Abagen 如已安装，不要为了运行其他步骤随意升级 pandas / numpy。当前项目历史环境为 Python 3.10、NumPy 1.26.4、Pandas 2.3.3、Abagen 0.1.3；Abagen 0.1.3 与较新 Pandas API 存在兼容性问题。若步骤 03 已成功生成 AHBA CSV，不必重复运行步骤 03。

## 五、ALE 图的关键区别

必须区分：

1. 未阈值化 ALE Z 图：保留完整 Z 值分布，建议作为主要空间关联分析来源。
2. 显著阈值化 ALE 图：用于显著簇定位和补充/敏感性分析。

步骤 02 默认对输入图每个 ROI 的所有体素计算 Mean_Z，包括零值。若输入本身是阈值化图，零值可能代表被阈值删除的体素，而不是原始 ALE 的真实零值。因此不要把显著图和未阈值化图混用。

## 六、方法学限制（必须阅读）

### 1. ROI 数量和维度
当前已知数据为 105 个共同 ROI、约 15,632 个基因。样本（脑区）数量远小于特征数量，单基因相关和 PLS 都容易受到多重比较、共线性和过拟合影响。

### 2. Spearman + FDR
BH-FDR 对每个基因的单变量检验进行多重比较校正。此前结果为 FDR < 0.05 基因数 0。不要通过任意放宽 FDR 阈值来制造显著结果。

### 3. PLS1
此前模型训练 R² 约 0.170，五折平均 CV R² 约 -0.204，显示预测泛化能力较差。PLS 权重、VIP 和训练拟合不能被称为显著基因或预测标志物。

### 4. Bootstrap
步骤 07 是普通 ROI 有放回 bootstrap，不保留空间结构。方向稳定和百分位 CI 仅用于初步权重稳定性描述，不能代替空间检验，也不等于基因层面的空间校正显著性。

### 5. BrainSMASH
步骤 08 使用 AAL ROI 质心的三维欧氏距离，适用于体积空间的近似距离构建。AAL116 同时包含皮层、皮层下和小脑结构，质心欧氏距离不等于皮层表面测地距离。需要检查 variogram 诊断图；若 surrogate 与经验 variogram 匹配不佳，不应解释空间 P 值。

步骤 08 的检验是整体 PLS1 空间关联的全局检验，不产生单个基因的显著性。其统计量使用每张 surrogate Y 下重新拟合模型的 in-sample R²；这不是预测性能检验。建议将其作为空间 Null 敏感性分析，并在正式论文中明确说明。

### 6. 图谱标签
不能仅凭文件名判断 AAL 图谱一致。请核对 ALE 与 AAL 的空间、分辨率、affine、标签定义及 ROI 编号。若标签体系不一致，必须先解决标签映射问题。

### 7. 富集分析
步骤 09 只准备候选基因列表，不自动宣称显著富集。富集分析应选择合理背景集，优先使用本次 AHBA 中实际检测且纳入分析的基因。若没有稳定候选基因，应先报告没有达到预设筛选标准，不要任意降低门槛。

## 七、目前已知的项目结果（来自此前对话）

- ALE ROI CSV：105 行，4列（ROI、Mean_Z、SD_Z、Voxel_Count）。
- AHBA：116 个 AAL 标签；11个 ROI 没有有效表达匹配。
- 联合矩阵：105 × 15,636（4个 ALE 指标 + 15,632个基因）。
- Spearman：15,632个基因；此前 BH-FDR < 0.05 为 0。
- PLS1：训练 R² = 0.1703；训练拟合相关约 0.4127；五折平均 CV R² = -0.2037；CV 平均相关约 -0.0187。

这些数值是此前运行日志中的结果，不是本代码包重新计算的结果。

## 八、运行建议

1. 先运行 00 和 01。
2. 核实 NIfTI 文件，尤其确认 `ASD_ALE_Z.nii` 是否为未阈值化 Z 图。
3. 如果已有 ROI CSV 和 AHBA CSV，不必重复运行 02、03。
4. 先运行 04，确认共同 ROI 和基因数与已知结果一致。
5. 依次运行 05、06、07、08。
6. 只有在候选基因的筛选依据充分、空间检验和稳定性结果可解释后，再开展功能富集。

本代码包是可编辑的研究起始代码，不保证在未核对用户本地文件、图谱标签及软件版本前可直接无修改运行。
