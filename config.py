"""Configuration objects for the federated learning simulation."""

from dataclasses import dataclass, replace
from typing import List


@dataclass(frozen=True)
class FLConfig:
    """Holds all configurable hyperparameters for simulation runs."""

    NUM_CLIENTS: int = 30
    DATASET: str = "MNIST"  # "MNIST" or "CIFAR10"
    USE_DP: bool = False
    DP_TYPE: str = "classical"  # "classical" or "bayesian"
    USE_SDG: bool = False

    COMMUNICATION_ROUNDS: int = 200
    LOCAL_EPOCHS: int = 5

    LEARNING_RATE: float = 0.001
    NOISE_SIGMA: float = 0.5
    EPSILON: float = 8.0
    CLIP_NORM: float = 1.0
    SDG_THRESHOLD: float = 0.000001

    CLIENT_DATA_POINTS: int = 500
    BATCH_SIZE: int = 32
    SEED: int = 42

    DEVICE: str = "cpu"
    RESULTS_DIR: str = "results"

    def clone_with(self, **kwargs: object) -> "FLConfig":
        """Create an updated config copy while keeping original immutable."""
        return replace(self, **kwargs)

    def validate(self) -> None:
        """Validate configuration constraints required by the experiments."""
        if self.NUM_CLIENTS not in (30, 50, 100):
            raise ValueError("NUM_CLIENTS must be one of: 30, 50, 100")
        if self.DATASET not in ("MNIST", "CIFAR10"):
            raise ValueError("DATASET must be either 'MNIST' or 'CIFAR10'")
        if self.DP_TYPE not in ("classical", "bayesian"):
            raise ValueError("DP_TYPE must be either 'classical' or 'bayesian'")


def build_experiment_matrix(base_config: FLConfig) -> List[FLConfig]:
    """Generate all required experiment combinations automatically."""
    matrix: List[FLConfig] = []
    for use_sdg in (False, True):
        matrix.append(base_config.clone_with(USE_DP=False, USE_SDG=use_sdg, DP_TYPE="classical"))
        matrix.append(base_config.clone_with(USE_DP=True, USE_SDG=use_sdg, DP_TYPE="classical"))
        matrix.append(base_config.clone_with(USE_DP=True, USE_SDG=use_sdg, DP_TYPE="bayesian"))
    return matrix
