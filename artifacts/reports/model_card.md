# Model card: Smart Industrial Predictive Maintenance System

> Generated automatically from the experiment files; no number in this file was typed by hand.

## Intended use
Educational benchmark: estimate whether a milling-machine record is a *machine failure* from six process measurements. The data are **synthetic** (AI4I 2020). This is not a production safety system.

## Data
- Source file: `ai4i2020.csv` (10000 rows, SHA-256 `dc6630cd9b1f0f85...`)
- Inputs: Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min], Type
- Excluded identifiers: ['UDI', 'Product ID']; excluded failure-cause columns (target leakage): ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
- Split (stratified, seed 42): sizes {'train': 7000, 'val': 1500, 'test': 1500}, failures {'train': 237, 'val': 51, 'test': 51}

## PyTorch model
- Architecture: input 8 -> hidden [128, 128] (ReLU, dropout 0.2) -> 1 logit; 17793 trainable parameters
- Loss: BCEWithLogitsLoss, pos_weight 28.54 (from training labels); optimizer AdamW
- Hyper-parameters (optuna_best_trial): `{'learning_rate': 0.0034143903056089234, 'batch_size': 128, 'n_hidden_layers': 2, 'hidden_units': 128, 'dropout': 0.2, 'weight_decay': 2.8939569142117616e-06}`
- Trained 100 epochs, best checkpoint epoch 99, early stopping not triggered
- Frozen threshold 0.7380 (highest recall with validation precision >= 0.5)
- Overfitting: Validation loss is lowest at epoch 10 and then rises while training loss keeps falling, so overfitting begins after epoch 10. The saved checkpoint comes from epoch 99 (best validation pr_auc); early stopping ended training and restored it.

## Optuna
- Trials run: 40 (complete 14, pruned 26); objective `val_pr_auc`; best trial #28 value 0.7709

## Scikit-learn baseline
- Selected `Random Forest (tuned)` by validation PR-AUC; threshold 0.1700

## Validation metrics (used for selection)
| model | precision | recall | f1 | pr_auc | roc_auc | support_failure |
|---|---|---|---|---|---|---|
| PyTorch MLP | 0.520 | 0.765 | 0.619 | 0.771 | 0.932 | 51 |
| Scikit-learn baseline | 0.565 | 0.765 | 0.650 | 0.733 | 0.942 | 51 |


## Held-out test metrics (evaluated once)
| model | precision | recall | f1 | pr_auc | roc_auc | accuracy | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch MLP | 0.451 | 0.902 | 0.601 | 0.821 | 0.982 | 0.959 | 46 | 56 | 5 | 1393 |
| Scikit-learn baseline | 0.592 | 0.882 | 0.709 | 0.836 | 0.975 | 0.975 | 45 | 31 | 6 | 1418 |

Bootstrap 95% intervals (test):

- PyTorch MLP: PR-AUC 0.728-0.909, F1 0.510-0.685, recall 0.821-0.978
- Scikit-learn baseline: PR-AUC 0.742-0.916, F1 0.613-0.797, recall 0.792-0.966

**Interpretation.** Test PR-AUC: PyTorch MLP 0.821 vs Scikit-learn baseline 0.836. Test F1 at the frozen thresholds: 0.601 vs 0.709; recall 0.902 vs 0.882; precision 0.451 vs 0.592. The 95% bootstrap intervals of the two PR-AUC values overlap, so this test set does not show that either model is better. The test set contains only 51 failures, so differences of a few points are within sampling noise.

## Limitations
- Simulated benchmark data, not live factory telemetry; real deployments face domain shift.
- Class imbalance: the number of failures in validation/test is small, so metrics are noisy.
- A single train/validation/test split; no claim of production readiness.
- No real-time sensor integration is implemented.
