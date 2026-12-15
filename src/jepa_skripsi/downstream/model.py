"""Market-aware multi-horizon equity forecasting models."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _vendor_models() -> tuple[type[nn.Module], type[nn.Module]]:
    project_root = Path(__file__).resolve().parents[3]
    vendor_root = project_root / "third_party" / "equities-jepa"
    if str(vendor_root) not in sys.path:
        sys.path.insert(0, str(vendor_root))

    from equitiesjepa.models import EquityTokenizer
    from equitiesjepa.models.encoder import TemporalEncoder

    return EquityTokenizer, TemporalEncoder


class MarketFactorBackbone(nn.Module):
    """Run the pretrained tokenizer and temporal encoder over a market window."""

    def __init__(
        self,
        tokenizer: nn.Module,
        temporal_encoder: nn.Module,
        *,
        num_tokens: int,
        dim: int,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.temporal_encoder = temporal_encoder
        self.num_tokens = num_tokens
        self.dim = dim

    def forward(
        self, features: torch.Tensor, asset_mask: torch.Tensor
    ) -> torch.Tensor:
        batch_size, context_length, asset_count, feature_count = features.shape
        flat_features = torch.nan_to_num(
            features, nan=0.0, posinf=0.0, neginf=0.0
        ).reshape(
            batch_size * context_length, asset_count, feature_count
        )
        flat_mask = asset_mask.reshape(batch_size * context_length, asset_count)
        tokens = self.tokenizer(flat_features, mask=flat_mask)
        tokens = tokens.reshape(
            batch_size, context_length, self.num_tokens, self.dim
        )
        encoded = self.temporal_encoder(tokens, mask=None, stride=1)
        return self.temporal_encoder.get_cls_output(encoded)


class MarketForecaster(nn.Module):
    """Fuse JEPA CLS context, latest asset features, and ticker embeddings."""

    def __init__(
        self,
        backbone: nn.Module | None,
        *,
        input_features: int,
        num_assets: int,
        horizons: int,
        ticker_embedding_dim: int = 16,
        head_dimensions: tuple[int, ...] = (128, 64),
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        use_market: bool = True,
        use_latest: bool = True,
        use_ticker: bool = True,
        latest_feature_dim: int | None = None,
    ) -> None:
        super().__init__()
        if (
            input_features <= 0
            or num_assets <= 0
            or horizons <= 0
            or ticker_embedding_dim <= 0
            or not head_dimensions
            or any(dimension <= 0 for dimension in head_dimensions)
        ):
            raise ValueError("Downstream model dimensions must be positive.")
        if not (use_market or use_latest or use_ticker):
            raise ValueError("At least one input component is required.")
        if use_market and backbone is None:
            raise ValueError("Market context requires a backbone.")
        self.use_market = use_market
        self.use_latest = use_latest
        self.use_ticker = use_ticker
        self.latest_feature_dim = input_features if latest_feature_dim is None else latest_feature_dim
        if self.latest_feature_dim <= 0:
            raise ValueError("latest_feature_dim must be positive.")
        self.backbone = backbone if use_market else None
        self.freeze_backbone = freeze_backbone and use_market
        self.num_assets = num_assets
        self.input_features = input_features
        market_dim = int(getattr(backbone, "dim")) if use_market else 0
        self.ticker_embedding = nn.Embedding(num_assets, ticker_embedding_dim) if use_ticker else None
        head_layers: list[nn.Module] = []
        layer_input = market_dim + (self.latest_feature_dim if use_latest else 0) + (ticker_embedding_dim if use_ticker else 0)
        for layer_output in head_dimensions:
            head_layers.extend(
                [
                    nn.Linear(layer_input, layer_output),
                    nn.LayerNorm(layer_output),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            layer_input = layer_output
        head_layers.append(nn.Linear(layer_input, horizons))
        self.head = nn.Sequential(*head_layers)
        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True) -> MarketForecaster:
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(
        self, features: torch.Tensor, asset_mask: torch.Tensor,
        latest_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if features.ndim != 4 or asset_mask.shape != features.shape[:3]:
            raise ValueError(
                "features and asset_mask must have shapes [B,L,N,F] and [B,L,N]."
            )
        batch_size, _, asset_count, feature_count = features.shape
        if asset_count != self.num_assets:
            raise ValueError(
                f"Expected {self.num_assets} assets in the configured ticker order, "
                f"got {asset_count}."
            )
        if feature_count != self.input_features:
            raise ValueError(
                f"Expected {self.input_features} input features, got {feature_count}."
            )
        asset_mask = asset_mask.bool()
        clean_features = torch.nan_to_num(
            features, nan=0.0, posinf=0.0, neginf=0.0
        )

        parts = []
        if self.use_market:
            if self.freeze_backbone:
                with torch.no_grad():
                    market_context = self.backbone(clean_features, asset_mask)
            else:
                market_context = self.backbone(clean_features, asset_mask)
            if market_context.shape != (batch_size, int(getattr(self.backbone, "dim"))):
                raise ValueError("JEPA backbone must return one CLS vector per sample.")
            parts.append(market_context.unsqueeze(1).expand(-1, asset_count, -1))
        if self.use_latest:
            if latest_features is None:
                latest_features = clean_features[:, -1]
            if latest_features.shape != (batch_size, asset_count, self.latest_feature_dim):
                raise ValueError("Invalid direct-head feature shape.")
            latest_features = torch.nan_to_num(latest_features, nan=0.0, posinf=0.0, neginf=0.0)
            parts.append(latest_features * asset_mask[:, -1].unsqueeze(-1).to(latest_features.dtype))
        if self.use_ticker:
            ticker_ids = torch.arange(asset_count, device=features.device)
            parts.append(self.ticker_embedding(ticker_ids).unsqueeze(0).expand(batch_size, -1, -1))
        return self.head(torch.cat(parts, dim=-1))


def forward_batch(model: nn.Module, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Keep the existing model interface, with optional independent head features."""
    features = batch["features"].to(device, non_blocking=True)
    mask = batch["asset_mask"].to(device, non_blocking=True)
    if "latest_features" in batch:
        return model(features, mask, latest_features=batch["latest_features"].to(device, non_blocking=True))
    return model(features, mask)


def build_market_backbone(
    pretraining_config: dict[str, Any],
    *,
    checkpoint_path: str | Path | None,
    checkpoint_state_keys: dict[str, str],
) -> MarketFactorBackbone:
    """Build a JEPA backbone and optionally load a pretraining checkpoint."""
    checkpoint = None
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"JEPA checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        saved_config = checkpoint.get("config")
        if saved_config is not None:
            for section in ("tokenizer", "model"):
                if saved_config.get(section) != pretraining_config.get(section):
                    raise ValueError(
                        f"Configured {section} does not match the JEPA checkpoint."
                    )

    tokenizer_config = pretraining_config["tokenizer"]
    model_config = pretraining_config["model"]
    if int(tokenizer_config["dim_hidden"]) != int(model_config["dim"]):
        raise ValueError("tokenizer.dim_hidden must match model.dim.")
    if not model_config["use_cls"]:
        raise ValueError("The downstream design requires a JEPA CLS token.")
    tokenizer_class, encoder_class = _vendor_models()
    tokenizer = tokenizer_class(
        dim_input=tokenizer_config["dim_input"],
        dim_hidden=tokenizer_config["dim_hidden"],
        num_tokens=tokenizer_config["num_tokens"],
        num_inds=tokenizer_config["num_inds"],
        num_heads=tokenizer_config["num_heads"],
        num_isab_layers=tokenizer_config["num_isab_layers"],
        ln=tokenizer_config.get("ln", True),
        dropout=tokenizer_config.get("dropout", 0.0),
    )
    encoder = encoder_class(
        dim=model_config["dim"],
        depth=model_config["encoder_depth"],
        num_heads=model_config["num_heads"],
        mlp_ratio=model_config["mlp_ratio"],
        max_delta=model_config["max_delta"],
        num_slots=tokenizer_config["num_tokens"],
        use_fourier_pos=model_config["use_fourier_pos"],
        drop_rate=model_config["drop_rate"],
        attn_drop_rate=model_config["attn_drop_rate"],
        drop_path_rate=model_config["drop_path_rate"],
        use_cls=model_config["use_cls"],
        init_std=model_config["init_std"],
    )

    if checkpoint is not None:
        tokenizer_key = checkpoint_state_keys["tokenizer"]
        model_key = checkpoint_state_keys["model"]
        encoder_prefix = checkpoint_state_keys["encoder_prefix"]
        if tokenizer_key not in checkpoint or model_key not in checkpoint:
            raise ValueError(
                f"Checkpoint must contain {tokenizer_key!r} and {model_key!r}."
            )
        tokenizer.load_state_dict(checkpoint[tokenizer_key], strict=True)
        model_state = checkpoint[model_key]
        encoder_state = {
            key[len(encoder_prefix) :]: value
            for key, value in model_state.items()
            if key.startswith(encoder_prefix)
        }
        if not encoder_state:
            raise ValueError(
                f"Checkpoint has no temporal encoder parameters under "
                f"{model_key}.{encoder_prefix}."
            )
        encoder.load_state_dict(encoder_state, strict=True)

    return MarketFactorBackbone(
        tokenizer,
        encoder,
        num_tokens=int(tokenizer_config["num_tokens"]),
        dim=int(model_config["dim"]),
    )
