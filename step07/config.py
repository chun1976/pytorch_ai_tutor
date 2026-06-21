from __future__ import annotations

import torch
from dataclasses import dataclass, field


@dataclass
class Config:
    """Configuration for DDP Vision Transformer training."""
    # Original Config fields (from step06)
    batch_size: int = 256
    test_batch_size: int = 1000
    epochs: int = 5
    lr: float = 1e-3
    patch_size: int = 7
    d_model: int = 384
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    device: torch.device = field(default=torch.device("cuda" if torch.cuda.is_available() else "cpu"), repr=False)

    # DDP-specific fields
    master_addr: str = "localhost"
    master_port: str = "12357"
    rank: int = 0
    world_size: int = 1
    backend: str = "nccl"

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

    def print_ddp_info(self) -> None:
        """Print DDP-specific environment information."""
        if self.world_size > 1:
            print(f"\nDDP Configuration:")
            print(f"  World size : {self.world_size}")
            print(f"  Rank       : {self.rank}")
            print(f"  Backend    : {self.backend}")
            print(f"  Master     : {self.master_addr}:{self.master_port}")
            print("-" * 50)
