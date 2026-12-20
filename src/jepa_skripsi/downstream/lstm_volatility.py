"""A transparent per-asset LSTM baseline for 21-day volatility.

The model consumes the same normalized [context, asset, feature] tensor as the
JEPA volatility runner and predicts log(volatility + epsilon).  It deliberately
does not load a JEPA checkpoint.  All architecture and optimizer values are
provided by the caller and written to the run metadata.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


class VolatilityLSTM(nn.Module):
    """Shared LSTM applied independently to each ticker's context sequence."""

    def __init__(
        self,
        *,
        input_features: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        bidirectional: bool = False,
        use_ticker_embedding: bool = False,
        num_assets: int = 100,
        ticker_embedding_dim: int = 16,
        head_hidden_size: int = 0,
    ) -> None:
        super().__init__()
        if input_features <= 0 or hidden_size <= 0 or num_layers <= 0:
            raise ValueError("LSTM dimensions must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("LSTM dropout must be in [0, 1).")
        if num_layers == 1 and dropout != 0.0:
            raise ValueError("PyTorch LSTM ignores dropout for num_layers=1; use 0.")
        if use_ticker_embedding:
            raise ValueError("The universal LSTM baseline must not use ticker embeddings.")
        if bidirectional:
            raise ValueError("The universal LSTM baseline must be unidirectional.")
        self.input_features = input_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_ticker_embedding = use_ticker_embedding
        direction_count = 2 if bidirectional else 1
        representation_dim = hidden_size * direction_count
        self.ticker_embedding = (
            nn.Embedding(num_assets, ticker_embedding_dim)
            if use_ticker_embedding
            else None
        )
        head_input = representation_dim + (ticker_embedding_dim if use_ticker_embedding else 0)
        if head_hidden_size > 0:
            self.head = nn.Sequential(
                nn.Linear(head_input, head_hidden_size),
                nn.ReLU(),
                nn.Linear(head_hidden_size, 1),
            )
        else:
            self.head = nn.Linear(head_input, 1)
        self.lstm = nn.LSTM(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )

    def forward(self, features: torch.Tensor, asset_mask: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or asset_mask.shape != features.shape[:3]:
            raise ValueError("Expected features [B,L,N,F] and asset_mask [B,L,N].")
        batch_size, context, assets, feature_count = features.shape
        if feature_count != self.input_features:
            raise ValueError(f"Expected {self.input_features} features, got {feature_count}.")
        clean = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        clean = clean * asset_mask.to(clean.dtype).unsqueeze(-1)
        # Treat every ticker as a separate sequence while sharing LSTM weights.
        # Invalid context steps are removed rather than being treated as valid
        # zero-valued observations. The final hidden state is therefore the
        # state after the last valid observation for that ticker.
        sequence = clean.permute(0, 2, 1, 3).reshape(batch_size * assets, context, feature_count)
        sequence_mask = asset_mask.permute(0, 2, 1).reshape(batch_size * assets, context).bool()
        valid_indices = torch.nonzero(sequence_mask.any(dim=1), as_tuple=False).flatten()
        representation = torch.zeros(
            batch_size * assets,
            self.hidden_size,
            dtype=clean.dtype,
            device=clean.device,
        )
        if valid_indices.numel() > 0:
            sequences = [sequence[index, sequence_mask[index]] for index in valid_indices.tolist()]
            lengths = torch.as_tensor(
                [value.shape[0] for value in sequences], dtype=torch.long, device=clean.device
            )
            order = torch.argsort(lengths, descending=True)
            sorted_sequences = [sequences[index] for index in order.tolist()]
            sorted_lengths = lengths.index_select(0, order).cpu()
            padded = pad_sequence(sorted_sequences, batch_first=True)
            packed = pack_padded_sequence(
                padded, sorted_lengths, batch_first=True, enforce_sorted=True
            )
            _, (hidden, _) = self.lstm(packed)
            sorted_representation = hidden[-1]
            representation[valid_indices.index_select(0, order)] = sorted_representation
        directions = 2 if self.bidirectional else 1
        if directions != 1:
            raise RuntimeError("The volatility LSTM baseline must be unidirectional.")
        if self.ticker_embedding is not None:
            raise RuntimeError("Ticker embedding is disabled for the universal LSTM baseline.")
        output = self.head(representation)
        return output.reshape(batch_size, assets, 1)


def lstm_config_from_mapping(config: dict[str, Any], *, num_assets: int) -> VolatilityLSTM:
    """Build the model from the explicit YAML LSTM section."""
    required = (
        "configuration_origin", "implementation_status", "model_role",
        "source_status", "source_note",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"LSTM metadata is incomplete: {missing}")
    return VolatilityLSTM(num_assets=num_assets, **{
        key: config[key]
        for key in (
            "input_features", "hidden_size", "num_layers", "dropout",
            "bidirectional", "use_ticker_embedding", "ticker_embedding_dim",
            "head_hidden_size",
        )
    })
