# -*- coding: utf-8 -*-
"""列出项目目录中的 NIfTI/CSV/XLSX/NPY 文件及大小。"""
import os

BASE_DIR = (
    r"E:\桌面的文件\ALE论文撰写"
    r"\文章3——自闭症的抑制控制的ale元分析"
    r"\ABHB\temp"
)

if not os.path.isdir(BASE_DIR):
    raise FileNotFoundError(f"目录不存在：{BASE_DIR}")

print("=" * 70)
print("ASD ALE / AHBA 文件清单")
print("=" * 70)

extensions = (".nii", ".nii.gz", ".csv", ".xlsx", ".npy", ".txt", ".tsv")
for root, dirs, files in os.walk(BASE_DIR):
    level = root.replace(BASE_DIR, "").count(os.sep)
    if level > 3:
        dirs[:] = []
        continue
    indent = "    " * level
    print(f"\n{indent}{os.path.basename(root) or BASE_DIR}")
    for filename in sorted(files):
        if filename.lower().endswith(extensions):
            path = os.path.join(root, filename)
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"{indent}    {filename} | {size_mb:.2f} MB")
