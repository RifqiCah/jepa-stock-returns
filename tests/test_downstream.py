from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts import run_downstream
from jepa_skripsi.downstream.evaluation import (
    calculate_metrics,
    calculate_total_metrics,
    reconstruct_price_forecasts,
)
from jepa_skripsi.downstream.model import (
    MarketForecaster,
    _vendor_models,
    build_market_backbone,
)
from jepa_skripsi.downstream.training import (
    WarmupStableDecay,
    masked_mse,
    select_training_indices,
    train_forecaster,
)
from jepa_skripsi.downstream.windows import ForecastWindowDataset


class TinyBackbone(nn.Module):
    def __init__(self, *, input_features: int = 3, dim: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.projection = nn.Linear(input_features, self.dim)

    def forward(
        self, features: torch.Tensor, asset_mask: torch.Tensor
    ) -> torch.Tensor:
        valid = asset_mask.unsqueeze(-1).to(features.dtype)
        pooled = (features * valid).sum(dim=(1, 2)) / valid.sum(
            dim=(1, 2)
        ).clamp_min(1.0)
        return self.projection(pooled)


def _forecast_dataset(
    start: int, end: int, *, context_length: int = 2, horizon: int = 2
) -> ForecastWindowDataset:
    dates = pd.date_range("2020-01-01", periods=18)
    rng = np.random.default_rng(42)
    features = rng.normal(size=(18, 2, 3)).astype(np.float32)
    close = np.stack(
        [
            100.0 * np.exp(np.arange(18) * 0.01),
            80.0 * np.exp(np.arange(18) * -0.003),
        ],
        axis=1,
    )
    valid = np.ones((18, 2), dtype=bool)
    return ForecastWindowDataset(
        features,
        close,
        valid,
        dates,
        {"start_idx": start, "end_idx": end},
        "train",
        context_length,
        horizon,
    )


class _TinyEvaluationDataset(Dataset):
    def __init__(self, split: str) -> None:
        self.split = split

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "features": torch.zeros((1, 1, 1), dtype=torch.float32),
            "asset_mask": torch.ones((1, 1), dtype=torch.bool),
            "targets": torch.tensor([[0.1, 0.2]], dtype=torch.float32),
            "target_mask": torch.ones((1, 2), dtype=torch.bool),
            "base_close": torch.tensor([100.0], dtype=torch.float32),
            "future_close": torch.tensor([[110.0, 120.0]], dtype=torch.float32),
            "origin_date": f"{self.split}-date",
        }


def test_market_forecaster_returns_asset_and_horizon_dimensions() -> None:
    model = MarketForecaster(
        TinyBackbone(),
        input_features=3,
        num_assets=2,
        horizons=5,
        ticker_embedding_dim=2,
        head_dimensions=(6, 4),
        dropout=0.0,
    )
    features = torch.randn(4, 3, 2, 3)
    asset_mask = torch.ones(4, 3, 2, dtype=torch.bool)

    prediction = model(features, asset_mask)

    assert prediction.shape == (4, 2, 5)


def test_forecast_window_exposes_prices_for_price_level_evaluation() -> None:
    sample = _forecast_dataset(0, 8, context_length=2, horizon=2)[0]

    assert sample["base_close"].shape == (2,)
    assert sample["future_close"].shape == (2, 2)
    np.testing.assert_allclose(
        np.log(sample["future_close"] / sample["base_close"][:, None]),
        sample["targets"],
        rtol=1e-6,
    )


def test_price_reconstruction_converts_log_returns_to_close_prices() -> None:
    base_close = np.asarray([[10.0, 100.0]])
    future_close = np.asarray([[[11.0, 12.0], [90.0, 110.0]]])
    returns = np.log(future_close / base_close[:, :, None])
    forecasts = {
        "predictions": returns.copy(),
        "targets": returns,
        "target_mask": np.ones_like(returns, dtype=bool),
        "base_close": base_close,
        "future_close": future_close,
    }

    prices = reconstruct_price_forecasts(forecasts)

    np.testing.assert_allclose(prices["predictions"], future_close)
    np.testing.assert_allclose(prices["targets"], future_close)
    assert prices["target_mask"].all()


def test_price_reconstruction_rejects_overflowing_return_forecasts() -> None:
    base_close = np.asarray([[10.0]])
    future_close = np.asarray([[[11.0]]])
    forecasts = {
        "predictions": np.asarray([[[1000.0]]]),
        "targets": np.asarray([[[np.log(1.1)]]]),
        "target_mask": np.ones((1, 1, 1), dtype=bool),
        "base_close": base_close,
        "future_close": future_close,
    }

    with pytest.raises(ValueError, match="overflowed"):
        reconstruct_price_forecasts(forecasts)


def test_invalid_asset_history_cannot_affect_its_forecast() -> None:
    model = MarketForecaster(
        TinyBackbone(),
        input_features=3,
        num_assets=2,
        horizons=2,
        ticker_embedding_dim=2,
        head_dimensions=(6, 4),
        dropout=0.0,
    )
    model.eval()
    features = torch.randn(1, 3, 2, 3)
    asset_mask = torch.tensor([[[False, True], [False, True], [False, True]]])
    changed = features.clone()
    changed[:, :, 0] = 10000.0

    original_prediction = model(features, asset_mask)
    changed_prediction = model(changed, asset_mask)

    assert torch.allclose(original_prediction, changed_prediction)


def test_frozen_probe_trains_head_and_saves_best_checkpoint(tmp_path, capsys) -> None:
    backbone = TinyBackbone()
    initial_backbone = backbone.projection.weight.detach().clone()
    model = MarketForecaster(
        backbone,
        input_features=3,
        num_assets=2,
        horizons=2,
        ticker_embedding_dim=2,
        head_dimensions=(6, 4),
        dropout=0.0,
        freeze_backbone=True,
    )
    dataset = _forecast_dataset(0, 8)
    loader = DataLoader(dataset, batch_size=2)
    history = train_forecaster(
        model,
        loader,
        DataLoader(_forecast_dataset(8, 13), batch_size=2),
        training_config={
            "epochs": 2,
            "patience": 2,
            "lr_schedule": "wsd",
            "warmup_epochs": 0,
            "decay_epochs": 0,
            "wsd_start_factor": 0.002,
            "wsd_final_factor": 0.02,
            "ticker_embedding_learning_rate": 1e-3,
            "regression_head_learning_rate": 2e-3,
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
        },
        device=torch.device("cpu"),
        checkpoint_path=tmp_path / "best.pt",
        run_metadata={"method": "frozen_backbone_probe"},
    )

    assert history
    assert history[0]["lr_ticker_embedding"] == pytest.approx(1e-3)
    assert history[0]["lr_regression_head"] == pytest.approx(2e-3)
    assert (tmp_path / "best.pt").is_file()
    checkpoint = torch.load(
        tmp_path / "best.pt", map_location="cpu", weights_only=True
    )
    best_history_row = min(history, key=lambda row: row["validation_masked_mse"])
    assert checkpoint["epoch"] == int(best_history_row["epoch"])
    assert checkpoint["best_validation_masked_mse"] == pytest.approx(
        best_history_row["validation_masked_mse"]
    )
    assert torch.equal(backbone.projection.weight, initial_backbone)
    output = capsys.readouterr().out
    assert "Epoch 1/2" in output
    assert "train masked MSE=" in output
    assert "validation masked MSE=" in output


def test_downstream_head_uses_configured_cls_feature_and_ticker_widths() -> None:
    model = MarketForecaster(
        TinyBackbone(input_features=28, dim=128),
        input_features=28,
        num_assets=100,
        horizons=100,
    )

    assert model.head[0].in_features == 172
    assert isinstance(model.head[0], nn.Linear)
    assert isinstance(model.head[1], nn.LayerNorm)
    assert isinstance(model.head[4], nn.Linear)
    assert isinstance(model.head[5], nn.LayerNorm)
    assert model.head[-1].out_features == 100
    assert model.ticker_embedding.num_embeddings == 100
    assert model.ticker_embedding.embedding_dim == 16


def test_wsd_scheduler_uses_selected_start_and_final_lr_factors() -> None:
    parameter = nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW([{"params": [parameter], "lr": 0.5}])
    scheduler = WarmupStableDecay(
        optimizer,
        steps_per_epoch=1,
        epochs=6,
        warmup_epochs=2,
        decay_epochs=2,
        start_factor=0.002,
        final_factor=0.02,
    )

    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    for _ in range(5):
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.01)


def test_masked_mse_and_label_fraction_validation() -> None:
    prediction = torch.tensor([[[1.0, 2.0]]])
    target = torch.tensor([[[0.0, 4.0]]])
    mask = torch.tensor([[[True, False]]])

    assert masked_mse(prediction, target, mask).item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no valid forecast targets"):
        masked_mse(prediction, target, torch.zeros_like(mask))
    selected = select_training_indices(20, 0.25, seed=7)
    assert len(selected) == 5
    assert np.array_equal(selected, select_training_indices(20, 0.25, seed=7))


def test_metrics_cover_requested_volatility_groups() -> None:
    targets = np.zeros((2, 3, 2), dtype=np.float32)
    predictions = np.ones_like(targets)
    mask = np.ones_like(targets, dtype=bool)
    groups = np.asarray(["low_vol", "medium_vol", "high_vol"])

    rows = calculate_metrics(
        targets, predictions, mask, volatility_groups=groups
    )

    assert {row["group"] for row in rows} == {
        "all",
        "low_vol",
        "medium_vol",
        "high_vol",
    }
    assert all(row["mae"] == pytest.approx(1.0) for row in rows)


def test_total_metrics_pool_valid_targets_across_horizons() -> None:
    targets = np.asarray([[[0.0, 2.0], [1.0, 3.0]]])
    predictions = np.zeros_like(targets)
    target_mask = np.ones_like(targets, dtype=bool)

    metrics = calculate_total_metrics(targets, predictions, target_mask)

    assert metrics["n_valid"] == 4
    assert metrics["mae"] == pytest.approx(1.5)
    assert metrics["rmse"] == pytest.approx(np.sqrt(3.5))


def test_downstream_saves_metrics_for_each_split_but_only_test_predictions(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(run_downstream, "PROJECT_ROOT", tmp_path)
    dataset_cache = {
        (21, split): _TinyEvaluationDataset(split)
        for split in ("train", "validation", "test")
    }
    config = {
        "training": {"seed": 7, "batch_size": 1, "num_workers": 0},
        "data": {
            "market": "id",
            "price_currency": "IDR",
            "zarr_path": str(tmp_path / "data" / "id_100" / "features.zarr"),
            "prediction_horizons": [1, 2],
            "max_assets": 1,
            "feature_count": 1,
        },
        "model": {},
        "pretraining": {"configs": {}, "checkpoints": {}},
        "evaluation": {
            "group_by_volatility": False,
            "report_horizons": [1, 2],
            "save_predictions": True,
        },
        "output": {"directory": str(tmp_path / "results")},
    }

    run_downstream._run_one(
        config=config,
        dataset_cache=dataset_cache,
        context=21,
        backbone_name="none",
        method="zero_return_baseline",
        label_fraction=None,
        device=torch.device("cpu"),
        smoke=False,
        volatility_groups=np.asarray(["low_vol"]),
        tickers=["AAA"],
    )
    output = capsys.readouterr().out

    run_dir = next((tmp_path / "results").iterdir())
    split_metrics = pd.read_csv(run_dir / "split_metrics.csv")
    split_totals = pd.read_csv(run_dir / "split_total_metrics.csv")
    assert set(split_metrics["split"]) == {"train", "validation", "test"}
    assert set(split_totals["split"]) == {"train", "validation", "test"}
    assert split_metrics.groupby("split")["origin_count"].first().to_dict() == {
        "train": 1,
        "validation": 1,
        "test": 1,
    }
    assert set(pd.read_csv(run_dir / "metrics.csv")["horizon"]) == {1, 2}
    assert "Evaluating train split..." in output
    assert "Evaluating validation split..." in output
    assert "Evaluating test split..." in output
    assert "Selected horizon matrix" in output
    with np.load(run_dir / "predictions.npz") as predictions:
        assert predictions["origin_dates"].tolist() == ["test-date"]


def test_pretrained_backbone_loads_tokenizer_and_encoder_states(tmp_path) -> None:
    tokenizer_config = {
        "dim_input": 3,
        "dim_hidden": 8,
        "num_tokens": 2,
        "num_inds": 2,
        "num_heads": 2,
        "num_isab_layers": 1,
        "ln": True,
        "dropout": 0.0,
    }
    model_config = {
        "dim": 8,
        "encoder_depth": 1,
        "num_heads": 2,
        "mlp_ratio": 2.0,
        "max_delta": 32,
        "use_fourier_pos": True,
        "drop_rate": 0.0,
        "attn_drop_rate": 0.0,
        "drop_path_rate": 0.0,
        "use_cls": True,
        "init_std": 0.02,
    }
    tokenizer_class, encoder_class = _vendor_models()
    tokenizer = tokenizer_class(
        dim_input=3,
        dim_hidden=8,
        num_tokens=2,
        num_inds=2,
        num_heads=2,
        num_isab_layers=1,
        ln=True,
        dropout=0.0,
    )
    encoder = encoder_class(
        dim=8,
        depth=1,
        num_heads=2,
        mlp_ratio=2.0,
        max_delta=32,
        num_slots=2,
        use_fourier_pos=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        use_cls=True,
        init_std=0.02,
    )
    checkpoint_path = tmp_path / "pretrain.pt"
    torch.save(
        {
            "tokenizer": tokenizer.state_dict(),
            "model": {
                f"encoder.{key}": value
                for key, value in encoder.state_dict().items()
            },
            "config": {
                "tokenizer": tokenizer_config,
                "model": model_config,
            },
        },
        checkpoint_path,
    )

    backbone = build_market_backbone(
        {"tokenizer": tokenizer_config, "model": model_config},
        checkpoint_path=checkpoint_path,
        checkpoint_state_keys={
            "tokenizer": "tokenizer",
            "model": "model",
            "encoder_prefix": "encoder.",
        },
    )
    output = backbone(
        torch.randn(2, 3, 4, 3),
        torch.ones(2, 3, 4, dtype=torch.bool),
    )

    assert output.shape == (2, 8)
