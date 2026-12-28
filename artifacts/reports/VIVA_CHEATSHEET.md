# Viva cheat-sheet (generated from YOUR actual run)

## 1. One batch through the network
- Input batch: `[128, 8]`; target: `[128, 1]`; logits: `[128, 1]`; loss = 0.1429 (`BCEWithLogitsLoss(pos_weight=28.536)`)

| step | layer | input shape | output shape |
|---|---|---|---|
| 0 | Linear(8->128) | [128, 8] | [128, 128] |
| 1 | ReLU | [128, 128] | [128, 128] |
| 2 | Dropout | [128, 128] | [128, 128] |
| 3 | Linear(128->128) | [128, 128] | [128, 128] |
| 4 | ReLU | [128, 128] | [128, 128] |
| 5 | Dropout | [128, 128] | [128, 128] |
| 6 | Linear(128->1) | [128, 128] | [128, 1] |

## 4. Optuna
- Trials run: **40** (complete 14, pruned 26)
- Best trial: #28, validation PR-AUC 0.7709
- Best parameters: `{'learning_rate': 0.0034143903056089234, 'batch_size': 128, 'n_hidden_layers': 2, 'hidden_units': 128, 'dropout': 0.2, 'weight_decay': 2.8939569142117616e-06}`
- Search space: see `config.yaml` -> optuna.search_space (also `artifacts/reports/optuna_search_space.json`)

## 5-7. MLflow
- Experiment: `smart-industrial-predictive-maintenance`
- Final run id: `3bcc22cd2239474f8caa047329f7176e`
- Model URIs: `runs:/3bcc22cd2239474f8caa047329f7176e/model` and `runs:/3bcc22cd2239474f8caa047329f7176e/model_with_preprocessing`
- Backend store: `mlflow.db`; artifact store: `mlruns/`
- Open the UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## 8. Overfitting
- Validation loss is lowest at epoch 10 and then rises while training loss keeps falling, so overfitting begins after epoch 10. The saved checkpoint comes from epoch 99 (best validation pr_auc); early stopping ended training and restored it.
- Lowest validation loss at epoch 10; best checkpoint epoch 99; epochs run 100

## Results (held-out test)
- PyTorch MLP: precision 0.451, recall 0.902, F1 0.601, PR-AUC 0.821, ROC-AUC 0.982 (TP 46, FP 56, FN 5, TN 1393)
- Scikit-learn baseline: precision 0.592, recall 0.882, F1 0.709, PR-AUC 0.836, ROC-AUC 0.975 (TP 45, FP 31, FN 6, TN 1418)

Test PR-AUC: PyTorch MLP 0.821 vs Scikit-learn baseline 0.836. Test F1 at the frozen thresholds: 0.601 vs 0.709; recall 0.902 vs 0.882; precision 0.451 vs 0.592. The 95% bootstrap intervals of the two PR-AUC values overlap, so this test set does not show that either model is better. The test set contains only 51 failures, so differences of a few points are within sampling noise.

