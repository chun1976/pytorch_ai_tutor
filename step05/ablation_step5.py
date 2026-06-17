# 文件 3: ablation_step5.py  （一键跑 ablation 对比实验）
from __future__ import annotations

import subprocess
configs = [
    ("baseline", []),
    ("flash", ["--flash"]),
    ("flash_rope", ["--flash", "--rope"]),
]

for name, flags in configs:
    cmd = ["python", "train_step5.py", "--epochs", "8"] + flags
    print(f"\nRunning {name}...")
    subprocess.run(cmd, check=True)