# -*- coding: utf-8 -*-
"""检查当前 Python 环境及影像转录组依赖。"""
import sys
print("Python:", sys.executable)
print("Version:", sys.version)

packages = [
    "numpy", "pandas", "scipy", "nibabel", "sklearn",
    "matplotlib", "brainsmash", "abagen"
]
for name in packages:
    try:
        mod = __import__(name)
        print(f"{name}: {getattr(mod, '__version__', 'installed')}")
    except Exception as exc:
        print(f"{name}: NOT AVAILABLE ({exc})")
