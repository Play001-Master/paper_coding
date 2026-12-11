# -*- coding: utf-8 -*-
"""
从 ALE Z-score NIfTI 按 AAL 标签提取 ROI 指标。

重要：
- 本脚本默认计算每个 ROI 内所有体素的 Mean_Z（包括 Z=0）。
- 若输入 NIfTI 本身已经阈值化，未达到阈值的体素可能已被置零；
  此时“包括零值”不等同于使用未阈值化 ALE 图。
- 主分析建议使用未阈值化 ALE Z 图；显著图可作为补充分析。
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)
ALE_NIFTI = os.path.join(BASE_DIR, "ASD_VS_TD_Z.nii")
AAL_NIFTI = os.path.join(BASE_DIR, "aal.nii.gz")
OUT_CSV = os.path.join(BASE_DIR, "ASD_ALE_ROI_Zscore.csv")

# 如需分析显著图，可将 ALE_NIFTI 改成显著图文件名，并另存为另一份 CSV。
if not os.path.exists(ALE_NIFTI):
    raise FileNotFoundError(f"请修改 ALE_NIFTI，未找到：{ALE_NIFTI}")
if not os.path.exists(AAL_NIFTI):
    raise FileNotFoundError(f"请修改 AAL_NIFTI，未找到：{AAL_NIFTI}")

ale_img = nib.load(ALE_NIFTI)
aal_img = nib.load(AAL_NIFTI)

# 若网格不一致，使用 nearest-neighbour 重采样标签图谱
if ale_img.shape != aal_img.shape or not np.allclose(ale_img.affine, aal_img.affine):
    from nibabel.processing import resample_from_to
    aal_img = resample_from_to(aal_img, ale_img, order=0)

ale = ale_img.get_fdata()
aal = aal_img.get_fdata()

labels = np.unique(aal)
labels = labels[np.isfinite(labels)]
labels = labels[(labels > 0) & (np.abs(labels - np.round(labels)) < 1e-5)]

rows = []
for label in labels.astype(int):
    mask = np.isclose(aal, label)
    vals = ale[mask]
    vals = vals[np.isfinite(vals)]
    rows.append({
        "ROI": label,
        "Mean_Z": np.mean(vals) if len(vals) else np.nan,
        "SD_Z": np.std(vals, ddof=1) if len(vals) > 1 else np.nan,
        "Voxel_Count": int(mask.sum()),
        "Valid_Voxel_Count": int(np.isfinite(ale[mask]).sum())
    })

result = pd.DataFrame(rows)
result.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(result.head())
print("ROI count:", len(result))
print("Saved:", OUT_CSV)
