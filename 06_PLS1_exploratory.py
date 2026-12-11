# -*- coding: utf-8 -*-
"""
探索性 PLS1。
注意：105 ROI / 15k genes 极易过拟合。训练集拟合不能证明预测能力。
该脚本保留此前项目的 PLS1 权重与五折 CV 输出，并明确记录 CV。
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
OUT_DIR = os.path.join(BASE_DIR, "ASD_Imaging_Transcriptomics")
FIG_DIR = os.path.join(OUT_DIR, "PLS_Figures")
os.makedirs(FIG_DIR, exist_ok=True)

data = pd.read_csv(os.path.join(OUT_DIR, "ASD_ALE_AHBA_Matched_116ROI_CLEAN.csv"))
meta = ["ROI", "Mean_Z", "SD_Z", "Voxel_Count", "Valid_Voxel_Count"]
genes = [c for c in data.columns if c not in meta]
X = data[genes].to_numpy(float)
Y = data["Mean_Z"].to_numpy(float).reshape(-1, 1)

sx = StandardScaler()
sy = StandardScaler()
Xs = sx.fit_transform(X)
Ys = sy.fit_transform(Y)

pls = PLSRegression(n_components=1, scale=False, max_iter=3000, tol=1e-8)
pls.fit(Xs, Ys)
weights = pls.x_weights_[:, 0].copy()
scores = pls.x_scores_[:, 0].copy()
pred = pls.predict(Xs)
r2 = r2_score(Ys, pred)
r = np.corrcoef(Ys[:, 0], pred[:, 0])[0, 1]

if r < 0:
    weights *= -1
    scores *= -1

# 单成分下的 VIP；用于排序描述，不作为显著性检验
T = pls.x_scores_
W = pls.x_weights_
Q = pls.y_loadings_
ss = np.diag(T.T @ T @ Q.T @ Q)
den = np.sum(W ** 2, axis=0)
vip = np.sqrt(X.shape[1] * np.sum((W ** 2) * (ss / den), axis=1) / np.sum(ss))

out = pd.DataFrame({
    "Gene": genes,
    "PLS1_Weight": weights,
    "PLS1_Loading": pls.x_loadings_[:, 0],
    "VIP": vip
})
out["Abs_Weight"] = np.abs(out["PLS1_Weight"])
out = out.sort_values("Abs_Weight", ascending=False)
out.to_csv(os.path.join(OUT_DIR, "PLS1_Gene_Weights.csv"),
           index=False, encoding="utf-8-sig")

scores_df = pd.DataFrame({
    "ROI": data["ROI"],
    "ALE_Mean_Z": Y[:, 0],
    "PLS1_Score": scores
})
scores_df.to_csv(os.path.join(OUT_DIR, "PLS1_ROI_Scores.csv"),
                 index=False, encoding="utf-8-sig")

# CV：每折必须只用训练折拟合标准化器
kf = KFold(n_splits=5, shuffle=True, random_state=2026)
cv_rows = []
for fold, (tr, te) in enumerate(kf.split(X), 1):
    sx_fold = StandardScaler()
    sy_fold = StandardScaler()
    xtr = sx_fold.fit_transform(X[tr])
    xte = sx_fold.transform(X[te])
    ytr = sy_fold.fit_transform(Y[tr])
    yte = sy_fold.transform(Y[te])
    model = PLSRegression(n_components=1, scale=False, max_iter=3000)
    model.fit(xtr, ytr)
    p = model.predict(xte)
    cv_rows.append({
        "Fold": fold,
        "R2": r2_score(yte, p),
        "Correlation": np.corrcoef(yte[:, 0], p[:, 0])[0, 1]
    })
cv = pd.DataFrame(cv_rows)
cv.to_csv(os.path.join(OUT_DIR, "PLS1_Cross_Validation.csv"),
          index=False, encoding="utf-8-sig")

plt.figure(figsize=(8, 5))
plt.hist(weights, bins=60)
plt.xlabel("PLS1 weight")
plt.ylabel("Gene count")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "PLS1_Weight_Distribution.png"), dpi=300)
plt.close()

top = out.head(30).sort_values("PLS1_Weight")
plt.figure(figsize=(9, 9))
plt.barh(top["Gene"], top["PLS1_Weight"])
plt.xlabel("PLS1 weight")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "PLS1_Top30_Genes.png"), dpi=300)
plt.close()

print("Training R2:", r2)
print("Training fitted correlation:", r)
print(cv)
print("Mean CV R2:", cv["R2"].mean())
print("Mean CV correlation:", cv["Correlation"].mean())
print("WARNING: exploratory PLS1 weights/VIP are not gene-level significance.")
