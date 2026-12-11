
# -*- coding: utf-8 -*-
"""
ASD Imaging Transcriptomics
PLS1 Bootstrap Stability Analysis

修复内容：
1. 不再直接使用原始匹配数据
2. 优先读取 PLS1_Cleaned_ROI_Data.csv
3. 自动检查 Y 中 NaN / Inf
4. 自动检查 X 中 NaN / Inf
5. 删除无效 ROI
6. 删除无效基因
7. 执行 2000 次 Bootstrap
8. 输出权重、95% CI、方向稳定性

注意：
普通 ROI Bootstrap 不保留空间结构。
不能将 Bootstrap 稳定性直接解释为基因显著性。
"""

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression


# =====================================================
# 1. 路径设置
# =====================================================

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "ASD_Imaging_Transcriptomics"
)

os.makedirs(OUT_DIR, exist_ok=True)


# 优先使用 PLS1 已经清理的数据
CLEAN_FILE = os.path.join(
    OUT_DIR,
    "PLS1_Cleaned_ROI_Data.csv"
)

ORIGINAL_FILE = os.path.join(
    OUT_DIR,
    "ASD_ALE_AHBA_Matched_116ROI_CLEAN.csv"
)

if os.path.exists(CLEAN_FILE):

    INPUT_FILE = CLEAN_FILE

    print("使用清理后的 PLS1 数据")

elif os.path.exists(ORIGINAL_FILE):

    INPUT_FILE = ORIGINAL_FILE

    print("警告：没有找到清理后的数据，使用原始数据并重新清理")

else:

    raise FileNotFoundError(
        "找不到 PLS1 输入文件，请检查目录"
    )


# =====================================================
# 2. Bootstrap 参数
# =====================================================

N_BOOT = 2000

RANDOM_SEED = 2026

DIRECTION_THRESHOLD = 0.95


# =====================================================
# 3. 读取数据
# =====================================================

data = pd.read_csv(INPUT_FILE)

print("\n原始数据维度:", data.shape)


# =====================================================
# 4. 检查必要列
# =====================================================

required = ["ROI", "Mean_Z"]

for col in required:

    if col not in data.columns:

        raise ValueError(
            "缺少必要列：" + col
        )


# =====================================================
# 5. 确定基因列
# =====================================================

meta_columns = [
    "ROI",
    "Mean_Z",
    "SD_Z",
    "Voxel_Count",
    "Valid_Voxel_Count"
]

genes = [
    c for c in data.columns
    if c not in meta_columns
]

print("原始基因数量:", len(genes))


# =====================================================
# 6. 数值转换
# =====================================================

data["Mean_Z"] = pd.to_numeric(
    data["Mean_Z"],
    errors="coerce"
)

for gene in genes:

    data[gene] = pd.to_numeric(
        data[gene],
        errors="coerce"
    )

data = data.replace(
    [np.inf, -np.inf],
    np.nan
)


# =====================================================
# 7. 删除无效 ROI
# =====================================================

valid_roi = (
    data["ROI"].notna()
    &
    data["Mean_Z"].notna()
    &
    np.isfinite(data["Mean_Z"])
)

clean_data = data.loc[
    valid_roi
].copy()

clean_data = clean_data.reset_index(
    drop=True
)

print("\nROI 清理结果")

print("原始 ROI:", len(data))

print("有效 ROI:", len(clean_data))

print("删除 ROI:", len(data) - len(clean_data))


if len(clean_data) < 10:

    raise ValueError(
        "有效 ROI 少于10个，停止 Bootstrap"
    )


# =====================================================
# 8. 清理基因表达数据
# =====================================================

X_df = clean_data[genes].copy()

# 删除存在 NaN / Inf 的基因
valid_gene = (
    X_df.notna().all(axis=0)
    &
    np.isfinite(X_df).all(axis=0)
)

X_df = X_df.loc[:, valid_gene]

print("\n删除缺失基因后:", X_df.shape[1])

# 删除零方差基因
variance = X_df.var(axis=0)

X_df = X_df.loc[
    :,
    variance > 1e-12
]

print("删除零方差基因后:", X_df.shape[1])


# =====================================================
# 9. 最终 X 和 Y
# =====================================================

X = X_df.to_numpy(dtype=float)

Y = clean_data[
    "Mean_Z"
].to_numpy(dtype=float)

Y = Y.reshape(-1, 1)

genes = X_df.columns.tolist()

roi_ids = clean_data["ROI"].to_numpy()


# =====================================================
# 10. 最终数据检查
# =====================================================

print("\n" + "=" * 60)

print("最终数据检查")

print("=" * 60)

print("X shape:", X.shape)

print("Y shape:", Y.shape)

print("ROI 数量:", len(roi_ids))

print("Gene 数量:", len(genes))

print("X NaN:", np.isnan(X).sum())

print("Y NaN:", np.isnan(Y).sum())

print("X Inf:", np.isinf(X).sum())

print("Y Inf:", np.isinf(Y).sum())

assert np.isfinite(X).all()

assert np.isfinite(Y).all()

assert X.shape[0] == Y.shape[0]


# 保存实际用于 Bootstrap 的数据
clean_data = pd.concat(
    [
        clean_data[["ROI", "Mean_Z"]].reset_index(drop=True),
        X_df.reset_index(drop=True)
    ],
    axis=1
)

clean_data.to_csv(
    os.path.join(
        OUT_DIR,
        "Bootstrap_Cleaned_Data.csv"
    ),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 11. 原始 PLS1 模型
# =====================================================

print("\n开始拟合原始 PLS1...")

Xs = StandardScaler().fit_transform(X)

Ys = StandardScaler().fit_transform(Y)

original = PLSRegression(
    n_components=1,
    scale=False,
    max_iter=3000,
    tol=1e-8
)

original.fit(Xs, Ys)

w0 = original.x_weights_[:, 0].copy()

# 原始模型权重作为统一方向参考
w0_norm = np.linalg.norm(w0)

if w0_norm < 1e-12:

    raise ValueError("原始 PLS1 权重接近零")

w0 = w0 / w0_norm


# =====================================================
# 12. Bootstrap
# =====================================================

print("\n开始 Bootstrap...")

rng = np.random.default_rng(
    RANDOM_SEED
)

boot_weights = np.zeros(
    (N_BOOT, len(genes)),
    dtype=np.float32
)

n_roi = X.shape[0]

successful = 0

for b in range(N_BOOT):

    # ROI 有放回抽样
    idx = rng.choice(
        n_roi,
        size=n_roi,
        replace=True
    )

    xb = X[idx]

    yb = Y[idx]

    # 标准化
    xb = StandardScaler().fit_transform(xb)

    yb = StandardScaler().fit_transform(yb)

    # 如果重抽样后 Y 没有变化，则跳过
    if np.std(yb) < 1e-12:

        continue

    model = PLSRegression(
        n_components=1,
        scale=False,
        max_iter=3000,
        tol=1e-8
    )

    try:

        model.fit(xb, yb)

        w = model.x_weights_[:, 0].copy()

        # 统一 PLS 成分方向
        if np.dot(w, w0) < 0:

            w *= -1

        boot_weights[successful] = w

        successful += 1

    except Exception as e:

        print(
            "Bootstrap {} 失败: {}".format(
                b + 1,
                str(e)
            )
        )

    if (b + 1) % 100 == 0:

        print(
            "完成 {}/{}".format(
                b + 1,
                N_BOOT
            )
        )


# =====================================================
# 13. 检查成功次数
# =====================================================

print("\nBootstrap 成功次数:", successful)

if successful < 500:

    raise RuntimeError(
        "有效 Bootstrap 次数不足500，请检查数据"
    )

boot_weights = boot_weights[:successful]


# =====================================================
# 14. 计算权重稳定性
# =====================================================

boot_mean = np.mean(
    boot_weights,
    axis=0
)

boot_sd = np.std(
    boot_weights,
    axis=0,
    ddof=1
)

ci_lower = np.percentile(
    boot_weights,
    2.5,
    axis=0
)

ci_upper = np.percentile(
    boot_weights,
    97.5,
    axis=0
)

positive_probability = np.mean(
    boot_weights > 0,
    axis=0
)

negative_probability = np.mean(
    boot_weights < 0,
    axis=0
)


# =====================================================
# 15. 整理结果
# =====================================================

results = pd.DataFrame({

    "Gene": genes,

    "Original_PLS1_Weight": original.x_weights_[:, 0],

    "Bootstrap_Mean": boot_mean,

    "Bootstrap_SD": boot_sd,

    "CI_Lower": ci_lower,

    "CI_Upper": ci_upper,

    "Positive_Probability": positive_probability,

    "Negative_Probability": negative_probability

})


# 方向稳定性
results["Stable_Direction"] = (

    (results["Positive_Probability"] >= DIRECTION_THRESHOLD)

    |

    (results["Negative_Probability"] >= DIRECTION_THRESHOLD)

)


# 95% CI 是否跨越零
results["CI_Excludes_Zero"] = (

    (results["CI_Lower"] > 0)

    |

    (results["CI_Upper"] < 0)

)


# 综合稳定性
results["Stable_and_CI_Excludes_Zero"] = (

    results["Stable_Direction"]

    &

    results["CI_Excludes_Zero"]

)


results["Abs_Original_Weight"] = np.abs(
    results["Original_PLS1_Weight"]
)

results = results.sort_values(
    "Abs_Original_Weight",
    ascending=False
)


# =====================================================
# 16. 保存结果
# =====================================================

all_output = os.path.join(
    OUT_DIR,
    "PLS1_Bootstrap_Stability.csv"
)

results.to_csv(
    all_output,
    index=False,
    encoding="utf-8-sig"
)


stable = results[
    results["Stable_and_CI_Excludes_Zero"]
].copy()

stable_output = os.path.join(
    OUT_DIR,
    "PLS1_Bootstrap_Stable_Genes.csv"
)

stable.to_csv(
    stable_output,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 17. 输出统计结果
# =====================================================

print("\n" + "=" * 60)

print("PLS1 Bootstrap Completed")

print("=" * 60)

print("ROI:", len(roi_ids))

print("Genes:", len(genes))

print("Successful Bootstrap:", successful)

print(
    "方向稳定基因:",
    results["Stable_Direction"].sum()
)

print(
    "方向稳定且 CI 不包含0的基因:",
    results["Stable_and_CI_Excludes_Zero"].sum()
)

print("\nTop 20 genes:")

print(
    results.head(20).to_string(
        index=False
    )
)

print("\n结果保存位置:")

print(all_output)

print(stable_output)

print(
    "\n注意：普通 ROI Bootstrap 不保留脑区空间结构。"
    "结果反映的是当前抽样方案下的权重稳定性，"
    "不能直接作为空间校正后的基因显著性。"
)
