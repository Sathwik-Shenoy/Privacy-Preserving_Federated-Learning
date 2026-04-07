"""Entry point for running federated learning simulation experiments."""

from typing import Dict, List

import torch

try:
    from .client import FederatedClient
    from .config import FLConfig, build_experiment_matrix
    from .data_loader import ClientPartition, prepare_federated_dataloaders
    from .model import model_parameter_count
    from .server import FederatedServer
    from .utils import ensure_dir, plot_accuracy_curves, print_summary_tables, save_csv, set_seed
except ImportError:  # pragma: no cover - supports direct script execution
    from client import FederatedClient
    from config import FLConfig, build_experiment_matrix
    from data_loader import ClientPartition, prepare_federated_dataloaders
    from model import model_parameter_count
    from server import FederatedServer
    from utils import ensure_dir, plot_accuracy_curves, print_summary_tables, save_csv, set_seed


def experiment_name_for(config: FLConfig) -> str:
    """Build a human-readable experiment name."""
    dp_label = "Non-DP"
    if config.USE_DP and config.DP_TYPE == "classical":
        dp_label = "FL-DP"
    elif config.USE_DP and config.DP_TYPE == "bayesian":
        dp_label = "Bayesian-DP"

    sdg_label = "SDG" if config.USE_SDG else "Non-SDG"
    return f"{dp_label}|{sdg_label}|{config.DATASET}|{config.NUM_CLIENTS}clients"


def run_all_experiments(base_config: FLConfig) -> Dict[str, List[Dict[str, float]]]:
    """Run all required combinations and collect full histories."""
    all_histories: Dict[str, List[Dict[str, float]]] = {}
    experiment_configs = build_experiment_matrix(base_config)

    for cfg in experiment_configs:
        cfg.validate()
        set_seed(cfg.SEED)

        name = experiment_name_for(cfg)
        print(f"\nStarting experiment: {name}")

        client_entries: List[ClientPartition]
        client_entries, test_loader = prepare_federated_dataloaders(cfg)
        clients = [
            FederatedClient(
                client_id=entry["client_id"],
                train_loader=entry["train_loader"],
                num_samples=entry["num_samples"],
                data_stats=entry["stats"],
                config=cfg,
                device=cfg.DEVICE,
            )
            for entry in client_entries
        ]

        server = FederatedServer(config=cfg, test_loader=test_loader, device=cfg.DEVICE)
        result_label = "Non-DP"
        if cfg.USE_DP and cfg.DP_TYPE == "classical":
            result_label = "FL-DP"
        elif cfg.USE_DP and cfg.DP_TYPE == "bayesian":
            result_label = "Bayesian-DP"

        history = server.train(clients=clients, experiment_name=name, result_label=result_label)
        all_histories[name] = history

    return all_histories


def save_summary_csv(all_histories: Dict[str, List[Dict[str, float]]], output_path: str) -> None:
    """Persist final experiment metrics into one consolidated CSV."""
    rows = []
    for name, history in all_histories.items():
        final = history[-1]
        rows.append(
            {
                "experiment": name,
                "final_accuracy": final["accuracy"],
                "best_accuracy": max(r["accuracy"] for r in history),
                "avg_compression_ratio": sum(r["compression_ratio"] for r in history) / len(history),
                "final_privacy_cost": final["privacy_cost"],
                "epsilon_budget": final["epsilon_budget"],
            }
        )

    save_csv(
        output_path,
        rows,
        [
            "experiment",
            "final_accuracy",
            "best_accuracy",
            "avg_compression_ratio",
            "final_privacy_cost",
            "epsilon_budget",
        ],
    )


def main() -> None:
    """Execute the full simulation suite and emit tables/plots/results."""
    base_config = FLConfig()
    set_seed(base_config.SEED)

    if torch.cuda.is_available() and base_config.DEVICE == "cpu":
        # Keep default deterministic CPU unless the user changes config.
        pass

    total_params, trainable_params = model_parameter_count(base_config.DATASET)
    print(
        f"Model parameters ({base_config.DATASET}): "
        f"total={total_params}, trainable={trainable_params}"
    )

    ensure_dir(base_config.RESULTS_DIR)
    histories = run_all_experiments(base_config)

    summary_csv = f"{base_config.RESULTS_DIR}/summary.csv"
    save_summary_csv(histories, summary_csv)

    plot_accuracy_curves(
        histories,
        output_path=f"{base_config.RESULTS_DIR}/accuracy_curves.png",
        title="Federated Learning Accuracy Curves (Figure 3/4 style)",
    )

    print_summary_tables(histories)
    print(f"\nResults written to: {base_config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
