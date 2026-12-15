from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from jepa_skripsi.downstream.ablation import (
    SOURCES, DirectFeatureDataset, archive_results, atomic_json, completed_files,
    experiment_matrix, prepare_ohlcv, verify_alignment, verify_completed,
)
from jepa_skripsi.downstream.model import MarketForecaster
from jepa_skripsi.downstream.training import train_forecaster
from jepa_skripsi.downstream.windows import ForecastWindowDataset
from jepa_skripsi.downstream.evaluation import collect_predictions, calculate_total_metrics


class TinyBackbone(nn.Module):
    dim = 4

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 4)

    def forward(self, features, mask):
        return self.projection(features.mean(dim=(1, 2)))


def dataset():
    rng = np.random.default_rng(42)
    return ForecastWindowDataset(
        rng.normal(size=(15, 2, 3)).astype(np.float32),
        rng.uniform(10, 20, size=(15, 2)), np.ones((15, 2), dtype=bool),
        pd.date_range("2020-01-01", periods=15), {"start_idx": 0, "end_idx": 15}, "train", 2, 2,
    )


def model(market=True, latest=True, ticker=True, direct=3):
    return MarketForecaster(TinyBackbone() if market else None, input_features=3,
                            num_assets=2, horizons=2, ticker_embedding_dim=2,
                            head_dimensions=(4, 3), dropout=0.1, use_market=market,
                            use_latest=latest, use_ticker=ticker, latest_feature_dim=direct)


def loaders(ds):
    return tuple(DataLoader(ds, batch_size=4, shuffle=shuffle,
                           generator=torch.Generator().manual_seed(42)) for shuffle in (True, False))


def training():
    return dict(epochs=4, patience=10, min_delta=0.0, gradient_clip_norm=1.0,
                ticker_embedding_learning_rate=0.001, regression_head_learning_rate=0.001,
                backbone_learning_rate=0.001, weight_decay=0.01, lr_schedule="wsd",
                warmup_epochs=1, decay_epochs=1, wsd_start_factor=0.002, wsd_final_factor=0.02)


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def test_matrix_has_shared_random_and_no_backbone_duplicates():
    one = experiment_matrix([SOURCES[0]])
    all_sources = experiment_matrix(list(SOURCES))
    assert len(one) == 8
    assert len(all_sources) == 14
    assert len({j["run_name"] for j in all_sources}) == 14
    for variant in ("no_latest", "no_ticker", "ohlcv_head"):
        assert sum(j["variant"] == variant and j["method"] == "random_initialization" for j in all_sources) == 1
    for variant in ("no_cls", "ticker_only"):
        found = [j for j in all_sources if j["variant"] == variant]
        assert len(found) == 1 and found[0]["backbone"] == "none"
    with pytest.raises(ValueError):
        experiment_matrix([SOURCES[0], SOURCES[0]])


@pytest.mark.parametrize("market,latest,ticker,direct", [(False,True,True,3),(True,False,True,3),
                                                        (True,True,False,3),(False,False,True,3),(True,True,True,5)])
def test_each_variant_trains_evaluates_and_saves_best(tmp_path, market, latest, ticker, direct):
    seed()
    ds = dataset()
    if direct == 5:
        ds = DirectFeatureDataset(ds, np.ones((15, 2, 5), dtype=np.float32))
    m = model(market, latest, ticker, direct)
    train, val = loaders(ds)
    history = train_forecaster(m, train, val, training_config=training(), device=torch.device("cpu"),
                               checkpoint_path=tmp_path / "best.pt", resume_path=tmp_path / "last.pt",
                               run_metadata={"run_signature":"test"})
    predictions = collect_predictions(m, val, torch.device("cpu"))
    metrics = calculate_total_metrics(predictions["targets"], predictions["predictions"], predictions["target_mask"])
    assert metrics["n_valid"] == len(ds) * 4
    assert np.isfinite(metrics["rmse"])
    state = torch.load(tmp_path / "best.pt", weights_only=True)
    assert state["best_validation_masked_mse"] == min(h["validation_masked_mse"] for h in history)
    assert m.head[0].in_features == 4 * market + direct * latest + 2 * ticker
    assert (m.backbone is None) == (not market)
    assert (m.ticker_embedding is None) == (not ticker)


def test_ticker_only_is_invariant_to_features_dates_and_masks():
    m = model(False, False, True).eval()
    x = torch.randn(3, 2, 2, 3)
    assert torch.equal(m(x, torch.ones(3,2,2,dtype=torch.bool)),
                       m(x * 200, torch.zeros(3,2,2,dtype=torch.bool)))
    assert torch.equal(m(x, torch.ones(3,2,2,dtype=torch.bool))[0], m(x, torch.ones(3,2,2,dtype=torch.bool))[2])


def test_no_cls_does_not_depend_on_earlier_prices():
    m = model(False, True, True).eval()
    x = torch.randn(2, 2, 2, 3)
    altered = x.clone()
    altered[:, 0] += 100
    mask = torch.ones(2,2,2,dtype=torch.bool)
    assert torch.equal(m(x,mask),m(altered,mask))


def test_default_full_model_matches_original_forward():
    seed()
    m = model().eval()
    x = torch.randn(2,2,2,3)
    mask = torch.ones(2,2,2,dtype=torch.bool)
    original = m.head(torch.cat([m.backbone(x,mask).unsqueeze(1).expand(-1,2,-1), x[:,-1],
                                 m.ticker_embedding(torch.arange(2)).unsqueeze(0).expand(2,-1,-1)], dim=-1))
    assert torch.equal(m(x,mask),original)


def test_resume_matches_uninterrupted_training(tmp_path):
    cfg = training()
    def run(directory, stop=None):
        seed()
        m = model()
        train, val = loaders(dataset())
        h = train_forecaster(m,train,val,training_config=cfg,device=torch.device("cpu"),
                            checkpoint_path=directory/'best.pt',resume_path=directory/'last.pt',
                            run_metadata={"run_signature":"same"},stop_after_epoch=stop)
        return m,h
    expected, full = run(tmp_path/'full')
    run(tmp_path/'resumed',2)
    actual, resumed = run(tmp_path/'resumed')
    for key in expected.state_dict():
        assert torch.equal(expected.state_dict()[key],actual.state_dict()[key]), key
    for a,b in zip(full,resumed):
        assert {k:v for k,v in a.items() if k!='epoch_seconds'} == {k:v for k,v in b.items() if k!='epoch_seconds'}
    train,val=loaders(dataset())
    with pytest.raises(ValueError,match='signature'):
        train_forecaster(model(),train,val,training_config=cfg,device=torch.device('cpu'),
                         checkpoint_path=tmp_path/'resumed/best.pt',resume_path=tmp_path/'resumed/last.pt',
                         run_metadata={'run_signature':'different'})


def test_direct_dataset_preserves_targets_and_origins():
    ds=dataset()
    values=np.arange(15*2*5,dtype=np.float32).reshape(15,2,5)
    wrapped=DirectFeatureDataset(ds,values)
    for i in range(len(ds)):
        sample=wrapped[i]
        for key in ('targets','target_mask','features','asset_mask'):
            assert np.array_equal(sample[key],ds[i][key])
        assert np.array_equal(sample['latest_features'],values[ds.origins[i]])


def test_ohlcv_normalization_train_only_and_close_conflicts(tmp_path):
    import zarr
    p=tmp_path/'dataset';p.mkdir()
    raw=tmp_path/'raw';raw.mkdir()
    dates=pd.date_range('2020-01-01',periods=8)
    pd.DataFrame({'Date':dates}).to_csv(p/'dates.csv',index=False)
    atomic_json(p/'tickers.json',['AAA','BBB'])
    atomic_json(p/'manifest.json',{'splits':{'train':{'start_date':'2020-01-01','end_date':'2020-01-04'}}})
    group=zarr.open_group(str(p/'features.zarr'),mode='w')
    group.create_dataset('asset_valid',data=np.ones((8,2),dtype=bool))
    close=np.column_stack([np.arange(8)+10.,np.arange(8)+20.])
    group.create_dataset('Close',data=close)
    frames=[]
    for i,ticker in enumerate(['AAA','BBB']):
        f=pd.DataFrame({'Date':dates,'Open':close[:,i],'High':close[:,i]+1,'Low':close[:,i]-1,
                        'Close':close[:,i],'Volume':np.arange(8)+100*(i+1)})
        f.to_csv(raw/f'{ticker}.csv',index=False);frames.append(f)
    a=prepare_ohlcv(p,raw,tmp_path/'a')
    frames[0].loc[4:,'Volume'] *= 20
    frames[0].to_csv(raw/'AAA.csv',index=False)
    b=prepare_ohlcv(p,raw,tmp_path/'b')
    left=json.loads((tmp_path/'a/ohlcv_normalization.json').read_text())
    right=json.loads((tmp_path/'b/ohlcv_normalization.json').read_text())
    assert left['temporal_mean']==right['temporal_mean'] and left['temporal_std']==right['temporal_std']
    assert np.array_equal(a[:4],b[:4])
    frames[0].loc[0,'Close'] += 10
    frames[0].to_csv(raw/'AAA.csv',index=False)
    with pytest.raises(ValueError,match='Close differs'):
        prepare_ohlcv(p,raw,tmp_path/'bad')


def test_completion_integrity_and_partial_archive(tmp_path):
    root=tmp_path/'results'; run=root/'run';run.mkdir(parents=True)
    (run/'metrics.csv').write_text('mae\n0.1\n')
    assert not verify_completed(run,'s')
    atomic_json(run/'complete.json',{'signature':'s','files':completed_files(run)})
    assert verify_completed(run,'s')
    (run/'metrics.csv').write_text('mae\n0.2\n')
    with pytest.raises(ValueError,match='CONFLICT'):
        verify_completed(run,'s')
    atomic_json(root/'run_manifest.json',{'status':'FAILED'})
    path=archive_results(root,tmp_path/'partial.zip')
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        assert 'results/run_manifest.json' in archive.namelist()


def test_alignment_rejects_different_support(tmp_path):
    data=dict(targets=np.zeros((1,2,2)),target_mask=np.ones((1,2,2),dtype=bool),
              origin_dates=np.array(['2020-01-01']),tickers=np.array(['A','B']))
    np.savez(tmp_path/'a.npz',**data)
    np.savez(tmp_path/'b.npz',**data)
    verify_alignment(tmp_path/'a.npz',tmp_path/'b.npz')
    data['target_mask'][0,0,0]=False
    np.savez(tmp_path/'b.npz',**data)
    with pytest.raises(ValueError,match='target_mask'):
        verify_alignment(tmp_path/'a.npz',tmp_path/'b.npz')
