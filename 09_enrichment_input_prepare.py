# -*- coding: utf-8 -*-
"""
准备 GO/KEGG/Reactome 富集分析输入。
默认优先读取 Bootstrap 方向稳定且 CI 不含 0 的候选基因。
如果没有候选基因，不要随意放宽阈值；应先检查 Bootstrap 和空间检验。
"""
import os
import pandas as pd

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
OUT_DIR = os.path.join(BASE_DIR, "ASD_Imaging_Transcriptomics")
INPUT = os.path.join(OUT_DIR, "PLS1_Bootstrap_Stable_Genes.csv")
OUTPUT = os.path.join(OUT_DIR, "Enrichment_Candidate_Genes.txt")

if not os.path.exists(INPUT):
    raise FileNotFoundError(
        "尚未生成 Bootstrap 稳定基因文件：" + INPUT
    )

df = pd.read_csv(INPUT)
if "Gene" not in df.columns:
    raise ValueError("候选基因文件中没有 Gene 列")

genes = (
    df["Gene"].dropna().astype(str).str.strip()
    .loc[lambda x: x != ""].drop_duplicates().tolist()
)
with open(OUTPUT, "w", encoding="utf-8") as f:
    f.write("\n".join(genes))
print("Candidate genes:", len(genes))
print("Saved:", OUTPUT)
print("注意：富集分析应使用合理背景集，优先考虑本次 AHBA 中实际检测并纳入分析的基因。")
