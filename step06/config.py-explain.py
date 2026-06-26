# config.py（教学注释版）
from __future__ import annotations

import torch
from dataclasses import dataclass


# ------------------- 1. 配置类 -------------------
'''
1. 为什么用 @dataclass？
   dataclass 是 Python 3.7+ 引入的装饰器，自动生成 __init__、__repr__、__eq__ 等方法。
   相比手写 __init__，dataclass 的好处：
   - 代码简洁：一行定义一个字段
   - 类型提示：每个字段都有明确的类型
   - 默认值：可以为字段设置默认值
   - 不可变性：可以通过 frozen=True 使配置不可变
   
   在深度学习项目中，配置类是管理超参数的标准做法。
'''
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
        '''
        2. print_info 方法
           打印所有配置参数，方便调试和实验记录。
           在多项实验中，记录配置是复现结果的关键。
        '''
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
