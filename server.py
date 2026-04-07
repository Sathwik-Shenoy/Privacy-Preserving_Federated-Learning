"""Federated server orchestration with FedAvg aggregation and evaluation."""

import os
from typing import Dict, List, Sequence

import torch

try:
    from .config import FLConfig
    from .data_loader import ClientPartition
    from .dp_mechanism import RDPAccountant, bayesian_dp_mechanism, gaussian_dp_mechanism
    from .model import create_model
    from .utils import compute_accuracy, ensure_dir, save_csv
except ImportError:  # pragma: no cover - supports direct script execution
    from config import FLConfig
    from data_loader import ClientPartition
    from dp_mechanism import RDPAccountant, bayesian_dp_mechanism, gaussian_dp_mechanism
    from model import create_model
    from utils import compute_accuracy, ensure_dir, save_csv


TensorDict = Dict[str, torch.Tensor]


class FederatedServer:
    """Coordinates FL rounds and aggregates client updates using FedAvg."""

    def __init__(self, config: FLConfig, test_loader: torch.utils.data.DataLoader, device: str) -> None:
        self.config = config
        self.device = device
        self.test_loader = test_loader

        self.model = create_model(config.DATASET).to(device)
        self.global_state: TensorDict = {
            k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
        }
        self.accountant = RDPAccountant()

    def _aggregate_fedavg(self, client_payloads: Sequence[Dict[str, object]]) -> TensorDict:
        """Weighted average of client updates by local dataset size."""
        total_samples = sum(int(p["num_samples"]) for p in client_payloads)
        agg_update: TensorDict = {k: torch.zeros_like(v) for k, v in self.global_state.items()}

        for payload in client_payloads:
            weight = float(payload["num_samples"]) / max(float(total_samples), 1.0)
            update: TensorDict = payload["update"]
            for name in agg_update:
                agg_update[name] += update[name] * weight

        return agg_update

    def _apply_global_update(self, update: TensorDict) -> None:
        """Apply update to global parameters and sync model state."""
        for name in self.global_state:
            self.global_state[name] = self.global_state[name] + update[name]
        self.model.load_state_dict(self.global_state)

    def _maybe_privatize(
        self,
        update: TensorDict,
        client_payloads: Sequence[Dict[str, object]],
    ) -> TensorDict:
        """Apply selected DP mechanism to aggregated updates when enabled."""
        if not self.config.USE_DP:
            return update

        if self.config.DP_TYPE == "classical":
            return gaussian_dp_mechanism(
                update=update,
                sigma=self.config.NOISE_SIGMA,
                clip_norm=self.config.CLIP_NORM,
            )

        stats = [p["stats"] for p in client_payloads]
        return bayesian_dp_mechanism(
            update=update,
            sigma=self.config.NOISE_SIGMA,
            clip_norm=self.config.CLIP_NORM,
            stats=stats,
        )

    def train(self, clients: Sequence[ClientPartition], experiment_name: str, result_label: str) -> List[Dict[str, float]]:
        """Run all communication rounds and persist per-round metrics to CSV."""
        history: List[Dict[str, float]] = []

        for rnd in range(1, self.config.COMMUNICATION_ROUNDS + 1):
            payloads: List[Dict[str, object]] = []
            for client in clients:
                payload = client.local_train(
                    global_state=self.global_state,
                    local_epochs=self.config.LOCAL_EPOCHS,
                )
                payloads.append(payload)

            aggregated = self._aggregate_fedavg(payloads)
            privatized = self._maybe_privatize(aggregated, payloads)
            self._apply_global_update(privatized)

            acc = compute_accuracy(self.model, self.test_loader, self.device)
            mean_comp = sum(float(p["compression_ratio"]) for p in payloads) / max(len(payloads), 1)
            privacy_cost = 0.0
            if self.config.USE_DP:
                privacy_cost = self.accountant.step(sigma=self.config.NOISE_SIGMA, sensitivity=1.0)

            row = {
                "round": float(rnd),
                "accuracy": float(acc),
                "compression_ratio": float(mean_comp),
                "privacy_cost": float(privacy_cost),
                "epsilon_budget": float(self.config.EPSILON),
                "label": result_label,
            }
            history.append(row)

            if rnd % 10 == 0:
                print(
                    f"[{experiment_name}] Round {rnd:03d} | "
                    f"Acc: {acc:.2f}% | Comp: {mean_comp:.4f} | Eps_spent: {privacy_cost:.4f}"
                )

        ensure_dir(self.config.RESULTS_DIR)
        csv_name = f"{experiment_name.replace(' ', '_').replace('|', '_').lower()}.csv"
        csv_path = os.path.join(self.config.RESULTS_DIR, csv_name)
        save_csv(
            csv_path,
            history,
            ["round", "accuracy", "compression_ratio", "privacy_cost", "epsilon_budget", "label"],
        )
        return history
