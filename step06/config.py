from __future__ import annotations

import torch
from dataclasses import dataclass


# ------------------- 1. 配置类 -------------------
@dataclass
class Config:
    batch_size: int = 256
    test_batch_size: int = 1000
    epochs: int = 5
    lr: float = 1e-3
    patch_size: int = 7
    d_model: int = 384
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def print_info(self) -> None:
        print("训练配置：")
        print(f"  Device          : {self.device}")
        print(f"  Batch size      : {self.batch_size}")
        print(f"  Test batch size : {self.test_batch_size}")
        print(f"  Epochs          : {self.epochs}")
        print(f"  Learning rate   : {self.lr}")
        print(f"  Patch size      : {self.patch_size}")
        print(f"  d_model         : {self.d_model}")
        print(f"  Num heads       : {self.num_heads}")
        print(f"  Num layers      : {self.num_layers}")
        print(f"  Dropout         : {self.dropout:.2f}")
        print("-" * 50)
