"""Dataset loading and client-wise IID partitioning utilities."""

from typing import Dict, List, Tuple, TypedDict

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    from .config import FLConfig
except ImportError:  # pragma: no cover - supports direct script execution
    from config import FLConfig


class ClientPartition(TypedDict):
    """Typed record describing one simulated client partition."""

    client_id: int
    train_loader: DataLoader
    num_samples: int
    stats: Dict[str, float]


def _load_dataset(config: FLConfig):
    """Load train/test datasets according to selected dataset name."""
    if config.DATASET.upper() == "MNIST":
        transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
        return train_set, test_set

    if config.DATASET.upper() == "CIFAR10":
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)),
            ]
        )
        train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
        test_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
        return train_set, test_set

    raise ValueError(f"Unsupported dataset: {config.DATASET}")


def _subset_stats(subset: Subset) -> Dict[str, float]:
    """Estimate mean and variance for Bayesian DP noise scaling."""
    loader = DataLoader(subset, batch_size=128, shuffle=False)
    n = 0
    mean_sum = 0.0
    sq_sum = 0.0

    for images, _ in loader:
        flat = images.view(images.size(0), -1)
        n += flat.numel()
        mean_sum += flat.sum().item()
        sq_sum += (flat * flat).sum().item()

    mean = mean_sum / max(n, 1)
    variance = max(sq_sum / max(n, 1) - mean * mean, 1e-12)
    return {"mean": float(mean), "variance": float(variance)}


def prepare_federated_dataloaders(config: FLConfig) -> Tuple[List[ClientPartition], DataLoader]:
    """Create IID client partitions and the shared test loader.

    Each client receives exactly config.CLIENT_DATA_POINTS data points.
    """
    train_set, test_set = _load_dataset(config)

    per_client = config.CLIENT_DATA_POINTS
    required = config.NUM_CLIENTS * per_client
    if required > len(train_set):
        raise ValueError(
            f"Requested {required} training samples but dataset has only {len(train_set)}"
        )

    generator = torch.Generator().manual_seed(config.SEED)
    shuffled_indices = torch.randperm(len(train_set), generator=generator).tolist()
    selected = shuffled_indices[:required]

    client_info: List[ClientPartition] = []
    for client_id in range(config.NUM_CLIENTS):
        start = client_id * per_client
        end = start + per_client
        indices = selected[start:end]
        subset = Subset(train_set, indices)
        train_loader = DataLoader(
            subset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            drop_last=False,
            num_workers=0,
        )
        stats = _subset_stats(subset)
        client_info.append(
            {
                "client_id": client_id,
                "train_loader": train_loader,
                "num_samples": per_client,
                "stats": stats,
            }
        )

    test_loader = DataLoader(
        test_set,
        batch_size=256,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    return client_info, test_loader
