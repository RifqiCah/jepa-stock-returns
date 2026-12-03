# Downstream modules

The downstream package provides sliding-window datasets for ID-100, US-100, and
US-200 with context lengths 1 and 21, the
JEPA-CLS/latest-feature/ticker-embedding forecaster, frozen and fine-tuned
training, random-initialization and zero-return baselines, and
validation-selected checkpoints.

Evaluation reports masked MAE/RMSE for cumulative log returns and reconstructed
close prices at H1-H100. Price metrics use the dataset's native currency (IDR
for Indonesia, USD for the US). Each run includes total metrics pooled across
valid origins, assets, and horizons, per-horizon metrics, selected horizon
summaries, training-derived volatility groups, and saved test predictions. See
the root README for setup and commands. The runner prints train/validation
masked MSE after every epoch, then evaluates the selected best checkpoint on
train, validation, and test and prints a selected-horizon return-metrics matrix.
