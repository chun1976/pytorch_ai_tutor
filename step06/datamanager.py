from __future__ import annotations

from config import Config
from typing import Tuple
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


# ------------------- 2. 数据管理器（职责：数据加载与变换） -------------------
class MNISTDataManager:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def get_loaders(self) -> Tuple[DataLoader, DataLoader]:
        train_set = torchvision.datasets.MNIST(
            './data', train=True, download=True, transform=self.transform
        )
        test_set = torchvision.datasets.MNIST(
            './data', train=False, download=True, transform=self.transform
        )

        train_loader = DataLoader(
            train_set,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        test_loader = DataLoader(
            test_set,
            batch_size=self.config.test_batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        return train_loader, test_loader