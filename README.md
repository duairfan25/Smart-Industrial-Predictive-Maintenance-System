# Smart Industrial Predictive Maintenance System

Binary classification of milling machine failure using **PyTorch**, tuned with **Optuna**, tracked with **MLflow**, and shown in a **Streamlit** dashboard.

## 1. Problem and data

- **Goal:** predict `Machine failure` (0 = healthy, 1 = failure) from one machine reading.
- **Dataset:** AI4I 2020 (synthetic benchmark), 10,000 rows, 339 failures (3.39%). It is not live factory data.
- **Inputs (6 raw, 8 after encoding):** air temperature, process temperature, rotational speed, torque, tool wear, and product type (one-hot: H, L, M).
- **Excluded:** `UDI` and `Product ID` (identifiers); `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (failure causes, which would leak the answer).

## 2. Pipeline

`ETL → preprocessing → EDA → sklearn baseline → Optuna tuning → final PyTorch training → test evaluation → report`

| Split | Rows | Failures | Used for |
|---|---|---|---|
| Train | 7,000 | 237 | fitting weights and the scaler |
| Validation | 1,500 | 51 | early stopping, tuning, threshold |
| Test | 1,500 | 51 | final evaluation only |

The split is stratified (70/15/15). Numeric features are standardised using training data only.

## 3. Model (PyTorch MLP)

```
[batch, 8] → Linear(8,128) → ReLU → Dropout
           → Linear(128,128) → ReLU → Dropout
           → Linear(128,1) → logit
```

- **Parameters:** 17,793
- **Loss:** `BCEWithLogitsLoss` with `pos_weight ≈ 28.5` (6763 / 237), so missed failures cost more.
- **Optimizer:** AdamW
- **Training loop:** `zero_grad → forward → loss → backward → step`
- **Validation:** `model.eval()` and `torch.no_grad()`
- **Early stopping:** validation PR-AUC, patience 15, maximum 100 epochs; the best checkpoint is restored.
- **Device:** `auto` selects CUDA when `torch.cuda.is_available()` is true, otherwise CPU.

**Why PyTorch:** it gives direct control of the network and training loop, and computes gradients automatically.

## 4. Hyperparameter tuning (Optuna)

**Why Optuna:** the search space has continuous values, so trying every combination is not practical. The TPE sampler learns from earlier trials, and the median pruner stops weak trials early.

| Hyperparameter | Search space | Best (trial #28) |
|---|---|---|
| learning_rate | 1e-4 to 5e-2 (log) | 0.0034 |
| batch_size | 64, 128, 256, 512 | 128 |
| n_hidden_layers | 1 to 3 | 2 |
| hidden_units | 16, 32, 64, 128 | 128 |
| dropout | 0.0 to 0.5 | 0.2 |
| weight_decay | 1e-6 to 1e-2 (log) | 2.9e-6 |

40 trials: 14 completed, 26 pruned. Objective: validation PR-AUC (best 0.7709). The test set was not used for tuning.

## 5. Experiment tracking (MLflow)

**Why MLflow:** to compare runs, keep parameters, metrics, artifacts and models together, and reload a model later.

| Run | Content |
|---|---|
| `sklearn_baseline` | baseline models and tuned Random Forest |
| `optuna_study` | parent run with 40 nested trial runs |
| `pytorch_final` | final model, metrics, plots, config, preprocessor |

Data is stored in `mlflow.db` and `mlruns/`.

## 6. Results

**Why these metrics:** with 3.4% failures, always predicting "no failure" gives 96.6% accuracy, so PR-AUC, recall, precision and F1 are reported.

| Test set | PyTorch MLP | Random Forest baseline |
|---|---|---|
| PR-AUC | 0.821 | 0.836 |
| ROC-AUC | 0.982 | 0.975 |
| Precision | 0.451 | 0.592 |
| Recall | 0.902 | 0.882 |
| F1 | 0.601 | 0.709 |
| TP / FP / FN / TN | 46 / 56 / 5 / 1393 | 45 / 31 / 6 / 1418 |

- **Threshold:** 0.738, chosen on validation (highest recall with precision ≥ 0.5). Test precision fell below that target.
- **Comparison:** the Random Forest has higher F1 and precision; the MLP catches one more failure. The 95% PR-AUC intervals overlap, so neither is clearly better.
- **Overfitting:** validation loss is lowest around epoch 10 and then rises while training loss falls. Dropout, weight decay and best-checkpoint selection (epoch 99) were used, but the loss curve still shows overfitting.

*Figures come from one recorded run. Retraining, especially on another device, can change them slightly.*

## 7. How to run (Windows)

```powershell
py -3.12 -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py                 # full pipeline
python demo.py                         # batch shapes and live prediction from MLflow
streamlit run app.py                   # dashboard
mlflow ui --backend-store-uri sqlite:///mlflow.db    # http://127.0.0.1:5000
python -m pytest tests.py -q           # tests
python -c "import torch; print(torch.cuda.is_available())"   # GPU check
```

If MLflow reports an *out-of-date database schema*, back up `mlflow.db`, then run `python -m mlflow db upgrade sqlite:///mlflow.db`.

## 8. Project structure

| File | Contents |
|---|---|
| `config.yaml` | settings and search space |
| `core.py` | configuration, metrics, plots, MLflow helpers |
| `data.py` | validation, ETL, preprocessing, EDA |
| `model.py` | dataset, network, training loop, prediction, baseline |
| `experiment.py` | Optuna tuning, final training, MLflow logging |
| `evaluate.py` | test evaluation and reports |
| `run_pipeline.py` | runs all stages |
| `app.py` | Streamlit dashboard |
| `demo.py` | batch trace and live prediction |
| `tests.py` | automated tests |

## 9. Limitations and next steps

- Synthetic data; results do not show real factory performance.
- Only 51 failures in the test set, so scores have wide uncertainty.
- Probabilities are not calibrated.
- Next: real sensor data, more failure examples, calibration, and a wider search (for example 256 hidden units).
