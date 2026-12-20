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


class VolatilityLSTM(nn.Module):
    """Shared LSTM applied independently to each ticker's context sequence."""

    def __init__(
        self,
        *,
        input_features: int,
        hidden_size: int,
        num_layers: int = 1,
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
        if use_ticker_embedding and (num_assets <= 0 or ticker_embedding_dim <= 0):
            raise ValueError("Ticker embedding dimensions must be positive.")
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
        sequence = clean.permute(0, 2, 1, 3).reshape(batch_size * assets, context, feature_count)
        _, (hidden, _) = self.lstm(sequence)
        directions = 2 if self.bidirectional else 1
        final = hidden.reshape(self.num_layers, directions, batch_size * assets, self.hidden_size)[-1]
        representation = final.transpose(0, 1).reshape(batch_size * assets, self.hidden_size * directions)
        if self.ticker_embedding is not None:
            ticker_ids = torch.arange(assets, device=features.device)
            ticker = self.ticker_embedding(ticker_ids).unsqueeze(0).expand(batch_size, -1, -1)
            representation = torch.cat([representation.reshape(batch_size, assets, -1), ticker], dim=-1)
            representation = representation.reshape(batch_size * assets, -1)
        output = self.head(representation)
        return output.reshape(batch_size, assets, 1)


def lstm_config_from_mapping(config: dict[str, Any], *, num_assets: int) -> VolatilityLSTM:
    """Build the model from the explicit YAML LSTM section."""
    return VolatilityLSTM(num_assets=num_assets, **{
        key: config[key]
        for key in (
            "input_features", "hidden_size", "num_layers", "dropout",
            "bidirectional", "use_ticker_embedding", "ticker_embedding_dim",
            "head_hidden_size",
        )
    })
