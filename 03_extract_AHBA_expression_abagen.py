# -*- coding: utf-8 -*-
"""
使用 abagen 从 AHBA 提取 AAL 区域基因表达。

请先确认 abagen / pandas 版本兼容。
本脚本沿用此前项目使用的参数。atlas_info 未显式提供时，
abagen 需要能识别所用图谱；若出现标签/空间定义警告，应先核查图谱。
"""
import os
import nibabel as nib
import abagen

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
ATLAS_PATH = os.path.join(BASE_DIR, "aal.nii.gz")
OUT_DIR = os.path.join(BASE_DIR, "AHBA_results")
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(ATLAS_PATH):
    raise FileNotFoundError(ATLAS_PATH)

atlas_img = nib.load(ATLAS_PATH)
print("Atlas shape:", atlas_img.shape)
print("Atlas affine:\n", atlas_img.affine)
print("Abagen:", abagen.__version__)

expression = abagen.get_expression_data(
    atlas=ATLAS_PATH,
    probe_selection="diff_stability",
    ibf_threshold=0.5,
    lr_mirror="bidirectional",
    missing="centroids",
    tolerance=2,
    sample_norm="srs",
    gene_norm="srs",
    norm_matched=True,
    norm_structures=True,
    region_agg="donors",
    agg_metric="mean",
    corrected_mni=True,
    reannotated=True,
    verbose=1
)

out_path = os.path.join(OUT_DIR, "ASD_AHBA_expression.csv")
expression.to_csv(out_path, encoding="utf-8-sig")
print("Expression shape:", expression.shape)
print("Saved:", out_path)
