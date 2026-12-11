# -*- coding: utf-8 -*-
"""按 ROI 标签匹配 ALE ROI 指标与 AHBA 基因表达矩阵。"""
import os
import numpy as np
import pandas as pd

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
ALE_CSV = os.path.join(BASE_DIR, "ASD_ALE_ROI_Zscore.csv")
AHBA_CSV = os.path.join(BASE_DIR, "AHBA_results", "ASD_AHBA_expression_116ROI.csv")
OUT_DIR = os.path.join(BASE_DIR, "ASD_Imaging_Transcriptomics")
os.makedirs(OUT_DIR, exist_ok=True)

ale = pd.read_csv(ALE_CSV)
ahba = pd.read_csv(AHBA_CSV, index_col=0)

ale["ROI"] = pd.to_numeric(ale["ROI"], errors="coerce").astype("Int64")
ahba.index = pd.to_numeric(ahba.index, errors="coerce")
ahba = ahba.loc[ahba.index.notna()].copy()
ahba.index = ahba.index.astype(int)

if ahba.index.has_duplicates:
    raise ValueError("AHBA 表达矩阵存在重复 ROI 行，请先检查导出文件。")

common = sorted(set(ale["ROI"].dropna().astype(int)) & set(ahba.index))
print("ALE shape:", ale.shape)
print("AHBA shape:", ahba.shape)
print("共同脑区:", len(common))
print("ALE未匹配:", sorted(set(ale["ROI"].dropna().astype(int)) - set(common)))
print("AHBA未匹配:", sorted(set(ahba.index) - set(common)))

ale_sub = ale.set_index("ROI").loc[common].reset_index()
ahba_sub = ahba.loc[common].reset_index(drop=True)

# 统一数值类型并清理非有限/全缺失基因
ahba_sub = ahba_sub.apply(pd.to_numeric, errors="coerce")
valid_genes = [
    c for c in ahba_sub.columns
    if np.isfinite(ahba_sub[c].to_numpy(dtype=float)).all()
    and ahba_sub[c].nunique(dropna=True) > 1
]
ahba_sub = ahba_sub[valid_genes]

matched = pd.concat(
    [ale_sub.reset_index(drop=True), ahba_sub.reset_index(drop=True)],
    axis=1
)

out_path = os.path.join(OUT_DIR, "ASD_ALE_AHBA_Matched_105ROI.csv")
matched.to_csv(out_path, index=False, encoding="utf-8-sig")
print("最终矩阵:", matched.shape)
print("有效基因:", len(valid_genes))
print("Saved:", out_path)
