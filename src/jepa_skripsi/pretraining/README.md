# Pretraining adapter

This package adapts the project's processed Zarr datasets and structured masks
to the vendored `equitiesjepa` trainer. The experiment configurations live in
`configs/pretrain/`; the trainer and its project-specific schedule adjustments
are in `third_party/equities-jepa/equitiesjepa/scripts/train_joint.py`.

Run preflight, bounded smoke tests, full training, and resume commands from the
root README. Pretraining runs for the configured 200 epochs without validation
checkpoint selection; downstream loads the `epoch_200.pt` snapshot.
