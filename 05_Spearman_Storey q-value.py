# -*- coding: utf-8 -*-
"""
ASD 抑制控制影像转录组分析：
每个基因与 ALE Mean_Z 的 Spearman 相关 + Storey q-value 校正。

说明：
1. 对每个基因计算 Spearman 相关系数和原始 P 值。
2. 使用 Storey 方法估计真实零假设比例 pi0。
3. 根据 pi0 计算 Storey q-value。
4. 主要显著性标准：Storey q-value < 0.05。
5. NaN / 无效 P 值不参与校正，输出中保留为 NaN。

注意：
这里采用多个 lambda 下 pi0(lambda) 估计值的中位数，
属于 Storey q-value 的一种常用简化估计实现。正式发表时，
建议报告 lambda 网格、pi0 估计值，并进行敏感性分析。
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# =========================================================
# 1. 路径设置
# =========================================================

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "ASD_Imaging_Transcriptomics"
)

INPUT = os.path.join(
    OUT_DIR,
    "ASD_ALE_AHBA_Matched_105ROI.csv"
)

os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================
# 2. Storey q-value 函数
# =========================================================

def storey_qvalues(p_values, lambdas=None):
    """
    计算 Storey q-values。

    Parameters
    ----------
    p_values : array-like
        原始 P 值。允许包含 NaN。
    lambdas : array-like or None
        用于估计 pi0 的 lambda 网格。
        默认使用 0.05, 0.10, ..., 0.90。

    Returns
    -------
    q_values : ndarray
        与输入 p_values 等长；无效位置为 NaN。
    pi0 : float
        估计的真实零假设比例。
    pi0_lambda : pandas.DataFrame
        每个 lambda 对应的 pi0(lambda) 估计值。
    """

    p_values = np.asarray(p_values, dtype=float)

    q_values = np.full(
        p_values.shape,
        np.nan,
        dtype=float
    )

    valid = (
        np.isfinite(p_values)
        & (p_values >= 0)
        & (p_values <= 1)
    )

    p = p_values[valid]
    m = len(p)

    if m == 0:
        raise ValueError("没有可用于 Storey q-value 校正的有效 P 值。")

    if lambdas is None:
        lambdas = np.arange(0.05, 0.91, 0.05)

    lambdas = np.asarray(lambdas, dtype=float)

    # 避免 lambda >= 1 或 lambda < 0
    lambdas = lambdas[
        (lambdas >= 0)
        & (lambdas < 1)
    ]

    if len(lambdas) == 0:
        raise ValueError("lambda 网格无效，请设置在 [0, 1) 范围内。")

    # -----------------------------------------------------
    # 估计 pi0(lambda)
    # pi0(lambda) = #{p_i > lambda} / [m * (1-lambda)]
    # -----------------------------------------------------

    pi0_estimates = []

    for lam in lambdas:
        pi0_lam = np.sum(p > lam) / (
            m * (1.0 - lam)
        )
        pi0_estimates.append(pi0_lam)

    pi0_table = pd.DataFrame({
        "Lambda": lambdas,
        "Pi0_Estimate": pi0_estimates
    })

    # 使用多个 lambda 估计值的中位数，降低单一 lambda 的波动
    pi0 = float(np.median(pi0_estimates))

    # 理论上 pi0 位于 (0, 1]；进行数值边界处理
    pi0 = float(np.clip(pi0, 0.0, 1.0))

    # -----------------------------------------------------
    # 根据 Storey 方法计算 q-value
    # q(p_(i)) = min_{t >= p_(i)} [pi0 * m * t / rank(t)]
    # -----------------------------------------------------

    order = np.argsort(p)
    sorted_p = p[order]

    ranks = np.arange(1, m + 1, dtype=float)

    raw_q = (
        pi0 * m * sorted_p
        / ranks
    )

    # 从大到小取累积最小值，保证 q-value 单调
    sorted_q = np.minimum.accumulate(
        raw_q[::-1]
    )[::-1]

    sorted_q = np.clip(
        sorted_q,
        0.0,
        1.0
    )

    # 恢复原始顺序
    restored_q = np.empty(m, dtype=float)
    restored_q[order] = sorted_q

    q_values[valid] = restored_q

    return q_values, pi0, pi0_table


# =========================================================
# 3. 读取 ALE-AHBA 匹配矩阵
# =========================================================

if not os.path.exists(INPUT):
    raise FileNotFoundError(
        "找不到输入文件：\n{}\n"
        "请检查文件路径和文件名。".format(INPUT)
    )

data = pd.read_csv(INPUT)

print("数据读取成功")
print("Data shape:", data.shape)

meta = [
    "ROI",
    "Mean_Z",
    "SD_Z",
    "Voxel_Count",
    "Valid_Voxel_Count"
]

missing_meta = [
    col for col in ["ROI", "Mean_Z"]
    if col not in data.columns
]

if missing_meta:
    raise ValueError(
        "输入文件缺少必要列：{}".format(missing_meta)
    )

genes = [
    col for col in data.columns
    if col not in meta
]

y = pd.to_numeric(
    data["Mean_Z"],
    errors="coerce"
).to_numpy(dtype=float)

print("ROI number:", len(data))
print("Gene number:", len(genes))


# =========================================================
# 4. 逐基因 Spearman 相关分析
# =========================================================

rows = []

print("\n开始 Spearman 相关分析...")

for i, gene in enumerate(genes):

    x = pd.to_numeric(
        data[gene],
        errors="coerce"
    ).to_numpy(dtype=float)

    ok = (
        np.isfinite(x)
        & np.isfinite(y)
    )

    # 至少需要 3 个有效脑区，且基因表达不能为常数
    if (
        ok.sum() < 3
        or np.unique(x[ok]).size < 2
        or np.unique(y[ok]).size < 2
    ):
        r, p = np.nan, np.nan

    else:
        r, p = spearmanr(
            x[ok],
            y[ok]
        )

    rows.append({
        "Gene": gene,
        "Spearman_r": r,
        "P_value": p,
        "N_ROI": int(ok.sum())
    })

    if (i + 1) % 2000 == 0:
        print(
            "Completed: {}/{}".format(
                i + 1,
                len(genes)
            )
        )

result = pd.DataFrame(rows)


# =========================================================
# 5. Storey q-value 多重比较校正
# =========================================================

print("\n开始 Storey q-value 校正...")

storey_q, pi0, pi0_table = storey_qvalues(
    result["P_value"].to_numpy(dtype=float)
)

result["Storey_q"] = storey_q

result["Direction"] = np.where(
    result["Spearman_r"] >= 0,
    "Positive",
    "Negative"
)

# 按原始 P 值排序
result = result.sort_values(
    "P_value",
    na_position="last"
)


# =========================================================
# 6. 按预设阈值筛选
# =========================================================

# 主要分析阈值
sig_005 = result[
    result["Storey_q"] < 0.05
].copy()

# 补充探索性阈值
sig_010 = result[
    result["Storey_q"] < 0.10
].copy()

# 未校正 P 值仅作为探索性候选结果
exploratory_p001 = result[
    result["P_value"] < 0.001
].copy()


# =========================================================
# 7. 保存结果
# =========================================================

all_file = os.path.join(
    OUT_DIR,
    "Spearman_All_Genes_Storey_qvalue.csv"
)

sig_file = os.path.join(
    OUT_DIR,
    "Spearman_Storey_q_lt_005.csv"
)

explore_file = os.path.join(
    OUT_DIR,
    "Spearman_Storey_q_lt_010_Exploratory.csv"
)

p001_file = os.path.join(
    OUT_DIR,
    "Spearman_P_lt_001_Uncorrected_Exploratory.csv"
)

pi0_file = os.path.join(
    OUT_DIR,
    "Storey_Pi0_Lambda_Estimates.csv"
)

result.to_csv(
    all_file,
    index=False,
    encoding="utf-8-sig"
)

sig_005.to_csv(
    sig_file,
    index=False,
    encoding="utf-8-sig"
)

sig_010.to_csv(
    explore_file,
    index=False,
    encoding="utf-8-sig"
)

exploratory_p001.to_csv(
    p001_file,
    index=False,
    encoding="utf-8-sig"
)

pi0_table.to_csv(
    pi0_file,
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 8. 正相关和负相关结果
# =========================================================

positive = result[
    result["Spearman_r"] > 0
].copy()

negative = result[
    result["Spearman_r"] < 0
].copy()

positive.to_csv(
    os.path.join(
        OUT_DIR,
        "Spearman_Positive_All_Storey.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)

negative.to_csv(
    os.path.join(
        OUT_DIR,
        "Spearman_Negative_All_Storey.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# =========================================================
# 9. 输出统计摘要
# =========================================================

print("\n" + "=" * 60)
print("Storey q-value Spearman Analysis Completed")
print("=" * 60)

print("Total genes:", len(result))
print("Valid tests:", result["P_value"].notna().sum())

print("Estimated pi0:", round(pi0, 6))

print("\nResults under different thresholds:")
print("Storey q < 0.05:", len(sig_005))
print("Storey q < 0.10:", len(sig_010))
print("Uncorrected P < 0.001:", len(exploratory_p001))

print("\nTop 20 genes:")
print(
    result[
        [
            "Gene",
            "Spearman_r",
            "P_value",
            "Storey_q",
            "Direction",
            "N_ROI"
        ]
    ].head(20).to_string(index=False)
)

print("\nOutput directory:")
print(OUT_DIR)

print("\nSaved files:")
print(all_file)
print(sig_file)
print(explore_file)
print(p001_file)
print(pi0_file)
