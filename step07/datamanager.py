import os
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from config import Config

# MNIST data directory: relative to this file's parent (step07/)
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class MNISTDataLoader:
    """Data loader with DistributedSampler support for DDP training."""

    def __init__(self, config: Config, rank: int = 0) -> None:
        self.config = config
        self.rank = rank
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    def setup_ddp(self, rank: int, world_size: int) -> None:
        """Initialize DDP process group. Auto-select backend: nccl for GPU, gloo for CPU.

        When running under torchrun, MASTER_ADDR/MASTER_PORT are already set in
        the environment.  Fall back to config defaults only when those env vars
        are absent (e.g. manual single-process DDP testing).
        """
        import os
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = self.config.master_addr
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = self.config.master_port

        if torch.cuda.is_available():
            backend = "nccl"
            torch.cuda.set_device(rank)
        else:
            backend = "gloo"
        dist.init_process_group(backend, rank=rank, world_size=world_size)

    def get_train_test_loaders(
        self, rank: int, world_size: int
    ) -> tuple[DataLoader, DataLoader]:
        """Create train/test DataLoaders with DistributedSampler for training."""
        train_set = torchvision.datasets.MNIST(
            _DATA_DIR, train=True, download=True, transform=self.transform
        )
        test_set = torchvision.datasets.MNIST(
            _DATA_DIR, train=False, download=True, transform=self.transform
        )

        # DistributedSampler ensures different ranks get different data subsets
        train_sampler = DistributedSampler(
            train_set, num_replicas=world_size, rank=rank
        )
        train_loader = DataLoader(
            train_set,
            batch_size=self.config.batch_size,
            sampler=train_sampler,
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

    def cleanup_ddp(self) -> None:
        """Destroy the distributed process group."""
        dist.destroy_process_group()
