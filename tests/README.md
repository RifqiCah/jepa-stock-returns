# Tests

Run the complete test suite from the project root:

```powershell
python -m pytest -q
```

Tests cover data preparation and masks, downstream architecture/training/
evaluation, and the exact first/last learning-rate and EMA values used by
pretraining schedules.
