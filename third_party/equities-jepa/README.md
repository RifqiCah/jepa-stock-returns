# Equities-JEPA (third-party code)

This directory contains the JEPA implementation used as the pretraining
reference for this project. The upstream source is
https://github.com/nautsimon/SSL-equities.

The Python package and its setup files are included; the upstream `data/`
directory and its synthetic dataset are intentionally omitted. Provide this
project's own processed Zarr dataset and manifest before training.

The project makes a local adjustment to the WSD and EMA step indexing so the
configured initial values apply on the first update and final values on the
last update. Other training settings remain in the project-owned YAML configs.

Run from the root of `kode adaptasi penelitian`. The project runner wires the
upstream trainer to the project-owned Zarr adapter and validates the experiment
before training:

```powershell
python scripts\pretrain.py --config configs\pretrain\pretrain_us_100.yaml --preflight
python scripts\pretrain.py --config configs\pretrain\pretrain_us_100.yaml --smoke
```

For a full run, omit `--preflight` and `--smoke`; the runner requires CUDA.
Install project and upstream requirements in the active environment before
training. Avoid invoking `train_joint.py` directly because the upstream data
package is intentionally omitted.

The upstream MIT license is retained in `LICENSE`. Keep it and this source
attribution with any redistribution of this code.
