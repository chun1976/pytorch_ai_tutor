#!/usr/bin/env python3
"""
Step 07: Distributed Data Parallel (DDP) Training
===================================================
Unified entry point supporting both DDP (torchrun) and single-card modes.

Usage:
    # Single-card (debugging):
    python train.py --epochs 5

    # DDP (torchrun):
    torchrun --standalone --nproc_per_node=2 train.py --epochs 5
"""
from __future__ import annotations

import os
import sys
import argparse
import torch
import torch.nn.parallel
import torch.distributed as dist

# Ensure step07 directory is importable when running from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from model import VisionTransformer
from datamanager import MNISTDataLoader
from trainer_ddp import DDPTrainer


def parse_args() -> argparse.Namespace:
    default_config = Config()
    parser = argparse.ArgumentParser(description="DDP Distributed Training")
    parser.add_argument("--epochs", type=int, default=default_config.epochs)
    parser.add_argument("--batch-size", type=int, default=default_config.batch_size)
    parser.add_argument("--test-batch-size", type=int, default=default_config.test_batch_size)
    parser.add_argument("--lr", type=float, default=default_config.lr)
    parser.add_argument("--patch-size", type=int, default=default_config.patch_size)
    parser.add_argument("--d-model", type=int, default=default_config.d_model)
    parser.add_argument("--num-heads", type=int, default=default_config.num_heads)
    parser.add_argument("--num-layers", type=int, default=default_config.num_layers)
    parser.add_argument("--dropout", type=float, default=default_config.dropout)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Check if running under torchrun (DDP mode)
    is_ddp = "RANK" in os.environ or "LOCAL_RANK" in os.environ

    if is_ddp:
        # --- DDP Mode ---
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("LOCAL_WORLD_SIZE", 1)))

        config = Config()
        for key, value in vars(args).items():
            if hasattr(config, key):
                setattr(config, key, value)

        config.rank = rank
        config.world_size = world_size

        # Setup DDP
        dataloader = MNISTDataLoader(config, rank)
        dataloader.setup_ddp(rank, world_size)
        device = torch.device(f"cuda:{rank}") if torch.cuda.is_available() else torch.device("cpu")

        if rank == 0:
            config.print_info()
            config.print_ddp_info()

        # Create data loaders with DistributedSampler
        train_loader, test_loader = dataloader.get_train_test_loaders(rank, world_size)

        # Build model
        model = VisionTransformer(
            patch_size=config.patch_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(device)

        # Wrap with DDP
        if torch.cuda.is_available():
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[rank], output_device=rank
            )
        else:
            model = torch.nn.parallel.DistributedDataParallel(model)

        trainer = DDPTrainer(model, train_loader, test_loader, config, rank, device)
        trainer.run(sampler=None)  # sampler is managed internally by MNISTDataLoader

        dataloader.cleanup_ddp()
    else:
        # --- Single-card Mode (debugging) ---
        config = Config()
        for key, value in vars(args).items():
            if hasattr(config, key):
                setattr(config, key, value)

        config.print_info()
        device = config.device

        # Simple data loader (no DDP)
        dataloader = MNISTDataLoader(config)
        train_loader, test_loader = dataloader.get_train_test_loaders(0, 1)

        # Build model
        model = VisionTransformer(
            patch_size=config.patch_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(device)

        trainer = DDPTrainer(model, train_loader, test_loader, config, rank=0, device=device)
        trainer.run(sampler=None)


if __name__ == "__main__":
    main()
