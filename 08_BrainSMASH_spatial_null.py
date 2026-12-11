# -*- coding: utf-8 -*-
"""
BrainSMASH spatial null test for the global PLS1 association.

关键说明：
- 使用 AAL ROI 质心三维欧氏距离，属于体积空间近似。
- 对 Mean_Z（包括 ROI 全部体素的均值）生成空间替代图。
- 对每张 surrogate Y 重新拟合 PLS1，并比较 in-sample R2。
- 该检验是全局空间关联检验，不产生单基因显著性。
- 先检查 variogram；若拟合明显不佳，不应解释空间 P 值。
- 本脚本使用未阈值化 ALE ROI Mean_Z 为首选输入。
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
from brainsmash.mapgen.base import Base

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
OUT_DIR = os.path.join(BASE_DIR, "ASD_Imaging_Transcriptomics")
FIG_DIR = os.path.join(OUT_DIR, "BrainSMASH_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

MATCHED = os.path.join(OUT_DIR, "ASD_ALE_AHBA_Matched_116ROI_CLEAN.csv")
AAL_PATH = os.path.join(BASE_DIR, "aal.nii.gz")

N_SURROGATES = 5000
SEED = 2026
NH = 20
PV = 25

if not os.path.exists(AAL_PATH):
    raise FileNotFoundError(
        "找不到 AAL 文件，请修改 AAL_PATH: " + AAL_PATH
    )

data = pd.read_csv(MATCHED)
roi = data["ROI"].astype(int).to_numpy()
y = data["Mean_Z"].to_numpy(float)

meta = ["ROI", "Mean_Z", "SD_Z", "Voxel_Count", "Valid_Voxel_Count"]
genes = [c for c in data.columns if c not in meta]
X = data[genes].to_numpy(float)

if len(y) != 113:
    raise ValueError(f"预期105个 ROI，实际 {len(y)}")
if not np.isfinite(X).all() or not np.isfinite(y).all():
    raise ValueError("X/Y 存在 NaN 或 Inf")

# 生成原始 observed PLS1 R2
Xs = StandardScaler().fit_transform(X)
Ys = StandardScaler().fit_transform(y.reshape(-1, 1))
observed = PLSRegression(n_components=1, scale=False, max_iter=3000)
observed.fit(Xs, Ys)
pred = observed.predict(Xs)
obs_r2 = r2_score(Ys, pred)
obs_r = np.corrcoef(Ys[:, 0], pred[:, 0])[0, 1]
print("Observed in-sample R2:", obs_r2)
print("Observed fitted correlation:", obs_r)

# AAL atlas -> ROI centroid in world coordinates
atlas_img = nib.load(AAL_PATH)
atlas = atlas_img.get_fdata()
affine = atlas_img.affine

centroids = []
for label in roi:
    vox = np.argwhere(np.isclose(atlas, label))
    if len(vox) == 0:
        raise ValueError(
            f"AAL atlas 中没有 ROI={label}。"
            "请核查 AAL 标签编号及 atlas 版本。"
        )
    centroid_vox = vox.mean(axis=0)
    centroid_world = nib.affines.apply_affine(affine, centroid_vox)
    centroids.append(centroid_world)

centroids = np.asarray(centroids)
dist = cdist(centroids, centroids, metric="euclidean")
np.fill_diagonal(dist, 0)
if not np.allclose(dist, dist.T):
    raise ValueError("距离矩阵不对称")

pd.DataFrame({
    "ROI": roi,
    "MNI_X": centroids[:, 0],
    "MNI_Y": centroids[:, 1],
    "MNI_Z": centroids[:, 2]
}).to_csv(os.path.join(OUT_DIR, "AAL105_MNI_Centroids.csv"),
          index=False, encoding="utf-8-sig")
np.save(os.path.join(OUT_DIR, "AAL105_Euclidean_Distance.npy"), dist)

# BrainSMASH surrogate generation
print("Generating BrainSMASH surrogates...")
generator = Base(
    x=y,
    D=dist,
    seed=SEED,
    resample=False,
    nh=NH,
    pv=PV,
    n_jobs=1
)
surrogates = np.asarray(generator(n=N_SURROGATES), dtype=np.float64)
if surrogates.shape != (N_SURROGATES, len(y)):
    raise ValueError(f"Surrogate shape unexpected: {surrogates.shape}")

np.save(os.path.join(OUT_DIR, "BrainSMASH_Surrogate_Maps.npy"), surrogates)

# Empirical variogram and surrogate variograms (diagnostic)
def empirical_variogram(values, distance, n_bins=20):
    iu = np.triu_indices_from(distance, k=1)
    d = distance[iu]
    v = values[iu[0]]
    w = values[iu[1]]
    semivar = 0.5 * (v - w) ** 2
    edges = np.linspace(d.min(), d.max(), n_bins + 1)
    centers, means = [], []
    for i in range(n_bins):
        mask = (d >= edges[i]) & (d < edges[i + 1])
        if mask.sum() > 0:
            centers.append((edges[i] + edges[i + 1]) / 2)
            means.append(semivar[mask].mean())
    return np.asarray(centers), np.asarray(means)

h_obs, v_obs = empirical_variogram(y, dist, n_bins=NH)
sample_idx = np.linspace(0, N_SURROGATES - 1,
                         min(100, N_SURROGATES)).astype(int)
v_surr = []
for i in sample_idx:
    h_i, v_i = empirical_variogram(surrogates[i], dist, n_bins=NH)
    if len(v_i) == len(v_obs):
        v_surr.append(v_i)
v_surr = np.asarray(v_surr)
if len(v_surr):
    v_mean = v_surr.mean(axis=0)
    v_sd = v_surr.std(axis=0)
    plt.figure(figsize=(8, 6))
    plt.plot(h_obs, v_obs, label="Observed ALE")
    plt.plot(h_obs, v_mean, label="Mean surrogate")
    plt.fill_between(h_obs, v_mean-v_sd, v_mean+v_sd, alpha=0.2)
    plt.xlabel("ROI centroid distance")
    plt.ylabel("Semivariance")
    plt.title("BrainSMASH variogram diagnostic")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "BrainSMASH_Variogram_Diagnostic.png"),
                dpi=300)
    plt.close()

# Spatial null distribution: re-fit PLS1 for each surrogate Y
print("Testing PLS1 against spatial null...")
null_r2 = np.zeros(N_SURROGATES)
null_abs_r = np.zeros(N_SURROGATES)

for b, yb in enumerate(surrogates):
    ybs = StandardScaler().fit_transform(yb.reshape(-1, 1))
    model = PLSRegression(n_components=1, scale=False, max_iter=3000)
    model.fit(Xs, ybs)
    pred_b = model.predict(Xs)
    null_r2[b] = r2_score(ybs, pred_b)
    score_b = model.x_scores_[:, 0]
    null_abs_r[b] = abs(np.corrcoef(score_b, ybs[:, 0])[0, 1])
    if (b + 1) % 100 == 0:
        print(f"Spatial null {b+1}/{N_SURROGATES}")

p_r2 = (1 + np.sum(null_r2 >= obs_r2)) / (N_SURROGATES + 1)
p_corr = (1 + np.sum(null_abs_r >= abs(obs_r))) / (N_SURROGATES + 1)

pd.DataFrame({
    "Permutation": np.arange(1, N_SURROGATES + 1),
    "Null_R2": null_r2,
    "Null_Absolute_Correlation": null_abs_r
}).to_csv(os.path.join(OUT_DIR, "BrainSMASH_PLS1_Null_Distribution.csv"),
          index=False, encoding="utf-8-sig")

summary = pd.DataFrame({
    "Statistic": [
        "Observed_PLS1_R2",
        "Observed_PLS1_Fitted_Correlation",
        "Null_Mean_R2",
        "Null_SD_R2",
        "Spatial_P_R2",
        "Null_Mean_Absolute_Correlation",
        "Spatial_P_Correlation"
    ],
    "Value": [
        obs_r2, obs_r, null_r2.mean(), null_r2.std(ddof=1),
        p_r2, null_abs_r.mean(), p_corr
    ]
})
summary.to_csv(os.path.join(OUT_DIR, "BrainSMASH_PLS1_Spatial_Test.csv"),
               index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))

plt.figure(figsize=(8, 6))
plt.hist(null_r2, bins=40)
plt.axvline(obs_r2, linestyle="--", linewidth=2, label="Observed R2")
plt.xlabel("PLS1 in-sample R2 under spatial null")
plt.ylabel("Frequency")
plt.title("BrainSMASH spatial null distribution")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "BrainSMASH_PLS1_Null_R2.png"), dpi=300)
plt.close()

print("Spatial P (R2):", p_r2)
print("Spatial P (absolute score correlation):", p_corr)
print("WARNING: This is a global spatial association test, not gene-wise inference.")
