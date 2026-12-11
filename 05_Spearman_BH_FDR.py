# -*- coding: utf-8 -*-
"""每个基因与 ALE Mean_Z 的 Spearman 相关 + Benjamini-Hochberg FDR。"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
OUT_DIR = os.path.join(BASE_DIR, "ASD_Imaging_Transcriptomics")
INPUT = os.path.join(OUT_DIR, "ASD_ALE_AHBA_Matched_105ROI.csv")
os.makedirs(OUT_DIR, exist_ok=True)

def bh_fdr(p_values):
    """Benjamini-Hochberg adjusted p-values; NaN values remain NaN."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    pv = p[valid]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    restored = np.empty(m)
    restored[order] = adj
    out[valid] = restored
    return out

data = pd.read_csv(INPUT)
meta = ["ROI", "Mean_Z", "SD_Z", "Voxel_Count", "Valid_Voxel_Count"]
genes = [c for c in data.columns if c not in meta]
y = data["Mean_Z"].to_numpy(float)

rows = []
for i, gene in enumerate(genes):
    x = data[gene].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.nanstd(x[ok]) == 0:
        r, p = np.nan, np.nan
    else:
        r, p = spearmanr(x[ok], y[ok])
    rows.append({"Gene": gene, "Spearman_r": r, "P_value": p})
    if (i + 1) % 2000 == 0:
        print(f"Completed {i+1}/{len(genes)}")

result = pd.DataFrame(rows)
result["FDR"] = bh_fdr(result["P_value"].values)
result["Direction"] = np.where(result["Spearman_r"] >= 0, "Positive", "Negative")
result = result.sort_values("P_value")

result.to_csv(os.path.join(OUT_DIR, "Spearman_All_Genes.csv"),
              index=False, encoding="utf-8-sig")
sig = result[result["FDR"] < 0.05].copy()
sig.to_csv(os.path.join(OUT_DIR, "Spearman_FDR_Significant.csv"),
           index=False, encoding="utf-8-sig")
result[result["Spearman_r"] > 0].to_csv(
    os.path.join(OUT_DIR, "Spearman_Positive_All.csv"),
    index=False, encoding="utf-8-sig")
result[result["Spearman_r"] < 0].to_csv(
    os.path.join(OUT_DIR, "Spearman_Negative_All.csv"),
    index=False, encoding="utf-8-sig")

print("Genes:", len(result))
print("FDR < .05:", len(sig))
print(result.head(20).to_string(index=False))
