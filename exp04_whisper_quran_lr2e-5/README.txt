Trial3C_WhisperTarteel_FullFT_lr2e-5

Same as 3B with the learning rate chosen on validation loss (best result of the project).

code/            the scripts used
plots/           training and validation loss curves, one per seed
results/         per-seed summary, per-clip predictions, results_table.csv
trainer_states/  the full training history of each seed
training_metrics.txt  hyperparameters and all error rates (WER = word error rate, CER = character error rate, lower is better)
Model weights are not here (see the weights zip files).
