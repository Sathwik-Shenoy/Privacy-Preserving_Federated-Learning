"""Utility helpers for evaluation, logging, and visualization."""

import csv
import os
import random
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducible simulation runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    """Create directory if missing."""
    os.makedirs(path, exist_ok=True)


def compute_accuracy(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, device: str) -> float:
    """Compute top-1 classification accuracy in percentage."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            pred = torch.argmax(logits, dim=1)
            correct += (pred == labels).sum().item()
            total += labels.numel()
    return 100.0 * correct / max(total, 1)


def compute_compression_ratio(update: Dict[str, torch.Tensor]) -> float:
    """Return uploaded/total parameter ratio based on non-zero entries."""
    total = 0
    uploaded = 0
    for tensor in update.values():
        total += tensor.numel()
        uploaded += torch.count_nonzero(tensor).item()
    return float(uploaded) / max(float(total), 1.0)


def save_csv(path: str, rows: Iterable[Dict[str, object]], fieldnames: List[str]) -> None:
    """Save dictionary rows to CSV with fixed columns."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_accuracy_curves(histories: Dict[str, List[Dict[str, float]]], output_path: str, title: str) -> None:
    """Plot accuracy per communication round across experiment settings."""
    plt.figure(figsize=(10, 6))
    style_cycle = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2))]
    for idx, (label, rows) in enumerate(histories.items()):
        rounds = [r["round"] for r in rows]
        acc = [r["accuracy"] for r in rows]
        plt.plot(rounds, acc, linestyle=style_cycle[idx % len(style_cycle)], linewidth=2, label=label)

    plt.title(title)
    plt.xlabel("Communication Round")
    plt.ylabel("Global Accuracy (%)")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def print_summary_tables(all_histories: Dict[str, List[Dict[str, float]]]) -> None:
    """Print table-style summaries inspired by Table 3 and Table 4 layouts."""
    print("\nTable 3-like Summary: DP Method Comparison")
    print("Method, Final Accuracy(%), Best Accuracy(%), Final Privacy Cost(epsilon)")
    for label, rows in all_histories.items():
        if "|Non-SDG|" not in label:
            continue
        final_row = rows[-1]
        best_acc = max(r["accuracy"] for r in rows)
        print(
            f"{label}, {final_row['accuracy']:.2f}, {best_acc:.2f}, {final_row['privacy_cost']:.4f}"
        )

    print("\nTable 4-like Summary: SDG vs Non-SDG")
    print("Method, SDG, Final Accuracy(%), Avg Compression Ratio")
    for label, rows in all_histories.items():
        final_row = rows[-1]
        avg_comp = sum(r["compression_ratio"] for r in rows) / max(len(rows), 1)
        sdg_flag = "SDG" if "|SDG|" in label else "Non-SDG"
        print(f"{label}, {sdg_flag}, {final_row['accuracy']:.2f}, {avg_comp:.4f}")
