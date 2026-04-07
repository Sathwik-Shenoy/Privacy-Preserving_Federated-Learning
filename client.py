"""Federated client simulation with local SGD, clipping, and SDG support."""

from typing import Dict

import torch
from torch import nn

try:
    from .config import FLConfig
    from .model import create_model
    from .utils import compute_compression_ratio
except ImportError:  # pragma: no cover - supports direct script execution
    from config import FLConfig
    from model import create_model
    from utils import compute_compression_ratio


TensorDict = Dict[str, torch.Tensor]


class FederatedClient:
    """Represents one simulated FL client."""

    def __init__(
        self,
        client_id: int,
        train_loader: torch.utils.data.DataLoader,
        num_samples: int,
        data_stats: Dict[str, float],
        config: FLConfig,
        device: str,
    ) -> None:
        self.client_id = client_id
        self.train_loader = train_loader
        self.num_samples = num_samples
        self.data_stats = data_stats
        self.config = config
        self.device = device
        self.prev_local_state = None

    def _state_delta(self, current: TensorDict, previous: TensorDict) -> TensorDict:
        """Compute element-wise parameter delta between two model states."""
        return {k: current[k].detach().cpu() - previous[k].detach().cpu() for k in current}

    def _apply_sdg_threshold(self, update: TensorDict) -> TensorDict:
        """Keep only updates larger than threshold to simulate sparse uploads."""
        threshold = self.config.SDG_THRESHOLD
        sparse_update: TensorDict = {}
        for name, tensor in update.items():
            mask = torch.abs(tensor) > threshold
            sparse_update[name] = torch.where(mask, tensor, torch.zeros_like(tensor))
        return sparse_update

    def local_train(self, global_state: TensorDict, local_epochs: int) -> Dict[str, object]:
        """Train locally and return update payload to the server."""
        model = create_model(self.config.DATASET).to(self.device)
        model.load_state_dict(global_state)
        model.train()

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=self.config.LEARNING_RATE)

        for _ in range(local_epochs):
            for images, labels in self.train_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()

                if self.config.USE_DP:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.config.CLIP_NORM)

                optimizer.step()

        trained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # First round uploads full update from current global model.
        if self.prev_local_state is None:
            upload_update = self._state_delta(trained_state, global_state)
        else:
            # Subsequent rounds in SDG mode upload increments vs previous local state.
            if self.config.USE_SDG:
                upload_update = self._state_delta(trained_state, self.prev_local_state)
                upload_update = self._apply_sdg_threshold(upload_update)
            else:
                upload_update = self._state_delta(trained_state, global_state)

        self.prev_local_state = trained_state
        compression_ratio = compute_compression_ratio(upload_update)

        return {
            "client_id": self.client_id,
            "update": upload_update,
            "num_samples": self.num_samples,
            "compression_ratio": compression_ratio,
            "stats": self.data_stats,
        }
