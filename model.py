"""model.py"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch import nn
import copy
import random
import time
from functools import lru_cache
from dataclasses import dataclass, field
from sklearn.metrics import average_precision_score, roc_auc_score
from core import Config
import joblib
import pandas as pd
from data import transform
from data import ValidationReport
from data import validate_inference_frame
from core import score_frame
import json
import mlflow
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from core import load_config
from data import load_splits
from data import xy
from data import build_preprocessor
import core as M
import core as mlu


# ======================================================================
# PART: DATASET
# ======================================================================
class TabularDataset(Dataset):
    """One row = (features, label).

    features : float32 tensor, shape [n_features]
    label    : float32 tensor, shape [1]   <- same shape as the model output, as BCEWithLogitsLoss expects
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        self.X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.y = torch.as_tensor(np.asarray(y, dtype=np.float32)).reshape(-1, 1)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int):
        return self.X[index], self.y[index]


def make_loader(X, y, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    """Training loader shuffles (seeded); validation/test loaders never shuffle."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(TabularDataset(X, y), batch_size=batch_size, shuffle=shuffle,
                      generator=generator if shuffle else None, num_workers=0)


# ======================================================================
# PART: MODEL
# ======================================================================
class MLP(nn.Module):
    """input -> [Linear -> ReLU -> Dropout] x n_layers -> Linear(1)

    The last layer outputs ONE raw number per machine (a *logit*). We do not apply sigmoid here,
    because ``BCEWithLogitsLoss`` applies it internally in a numerically stable way.
    """

    def __init__(self, input_dim: int, hidden_units: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for units in hidden_units:
            layers += [nn.Linear(previous, units), nn.ReLU(), nn.Dropout(dropout)]
            previous = units
        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [batch, input_dim] -> [batch, 1]
        return self.net(x)


def hidden_units_from_params(params: dict) -> list[int]:
    return [int(params["hidden_units"])] * int(params["n_hidden_layers"])


def build_model(input_dim: int, params: dict) -> MLP:
    return MLP(input_dim, hidden_units_from_params(params), float(params["dropout"]))


def architecture(input_dim: int, params: dict) -> dict:
    return {"input_dim": int(input_dim), "hidden_units": hidden_units_from_params(params),
            "dropout": float(params["dropout"])}


def model_from_architecture(arch: dict) -> MLP:
    return MLP(arch["input_dim"], list(arch["hidden_units"]), arch["dropout"])


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def trace_shapes(model: nn.Module, batch_x: torch.Tensor) -> list[dict]:
    """Record the tensor shape after every layer for one batch (viva question 1)."""
    rows, hooks = [], []
    layers = list(model.net.children())
    for index, layer in enumerate(layers):
        def hook(module, inputs, output, index=index, layer=layer):
            rows.append({"step": index, "layer": layer.__class__.__name__ + (
                f"({layer.in_features}->{layer.out_features})" if isinstance(layer, nn.Linear) else ""),
                "input_shape": list(inputs[0].shape), "output_shape": list(output.shape)})
        hooks.append(layer.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    model(batch_x)
    model.train(was_training)
    for h in hooks:
        h.remove()
    return rows


# ======================================================================
# PART: TRAIN
# ======================================================================
@lru_cache(maxsize=None)                             # so the message is printed only once
def resolve_device(setting: str = "auto") -> torch.device:
    """auto -> GPU when torch.cuda.is_available(), otherwise CPU."""
    gpu = torch.cuda.is_available()
    if setting == "auto" or (setting.startswith("cuda") and not gpu):
        setting = "cuda" if gpu else "cpu"
    if setting.startswith("cuda"):
        print(f"GPU found: {torch.cuda.get_device_name(0)} -> using GPU (parallel processing)")
    else:
        print("Using CPU")
    return torch.device(setting)
    
def set_seed(seed: int) -> None:
    """Make runs repeatable (same seed -> same initial weights and batch order on the same machine)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_pos_weight(y_train: np.ndarray) -> float:
    """n_negative / n_positive from the TRAINING labels only.

    Failures are rare, so without this the loss is dominated by the easy 'no failure' rows.
    A weight of ~28 means one missed failure costs as much as ~28 wrongly flagged healthy machines.
    """
    positives = float((y_train == 1).sum())
    negatives = float((y_train == 0).sum())
    return negatives / max(positives, 1.0)


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()                                   # dropout ON
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()                       # 1. clear gradients left from the previous batch
        logits = model(x)                           # 2. forward pass            -> [batch, 1]
        loss = criterion(logits, y)                 # 3. compare with the truth  -> scalar
        loss.backward()                             # 4. back-propagation: fill .grad of every weight
        optimizer.step()                            # 5. update weights using the gradients
        total += loss.item() * x.shape[0]
        count += x.shape[0]
    return total / count


@torch.no_grad()                                    # no gradient bookkeeping: faster, less memory, no learning
def evaluate_epoch(model, loader, criterion, device):
    model.eval()                                    # dropout OFF -> deterministic predictions
    total, count, probs, targets = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item() * x.shape[0]
        count += x.shape[0]
        probs.append(torch.sigmoid(logits).cpu().numpy().ravel())   # sigmoid only to get probabilities
        targets.append(y.cpu().numpy().ravel())
    return total / count, np.concatenate(probs), np.concatenate(targets)


@dataclass
class FitResult:
    history: list = field(default_factory=list)
    best_epoch: int = 0
    best_score: float = float("-inf")
    best_state: dict | None = None
    stopped_early: bool = False
    seconds: float = 0.0
    monitor: str = "pr_auc"


def _safe(metric, y, p):
    try:
        return float(metric(y, p))
    except ValueError:
        return float("nan")


def fit(model, train_loader, val_loader, criterion, optimizer, max_epochs: int, patience: int,
        device, monitor: str = "pr_auc", on_epoch=None) -> FitResult:
    """Train for up to ``max_epochs``; stop when the validation monitor has not improved for ``patience`` epochs.

    The weights of the best epoch are kept in ``best_state`` (the model object itself is restored to them).
    """
    result = FitResult(monitor=monitor)
    waited, start = 0, time.time()
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_prob, val_true = evaluate_epoch(model, val_loader, criterion, device)
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                  "val_pr_auc": _safe(average_precision_score, val_true, val_prob),
                  "val_roc_auc": _safe(roc_auc_score, val_true, val_prob), "monitor_name": monitor}
        result.history.append(record)

        score = record["val_pr_auc"] if monitor == "pr_auc" else -val_loss
        if score != score:                             # NaN (validation has one class only)
            score = -val_loss
        if score > result.best_score:
            result.best_score, result.best_epoch, waited = score, epoch, 0
            result.best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
        if on_epoch is not None:
            on_epoch(epoch, record)                    # used by Optuna for pruning / by MLflow logging
        if waited >= patience:
            result.stopped_early = True
            break
    model.load_state_dict(result.best_state)           # restore the best epoch
    result.seconds = time.time() - start
    return result


def train_with_params(params: dict, arrays: dict, cfg: Config, on_epoch=None, seed: int | None = None):
    """Build a FRESH model + optimizer and train it with ``params``. Returns (model, FitResult, pos_weight)."""
    seed = cfg.seed if seed is None else seed
    set_seed(seed)
    device = resolve_device(cfg["pytorch"]["device"])
    input_dim = arrays["X_train"].shape[1]
    model = build_model(input_dim, params).to(device)

    pos_weight = compute_pos_weight(arrays["y_train"]) if cfg["pytorch"]["use_pos_weight"] else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                  weight_decay=float(params["weight_decay"]))

    train_loader = make_loader(arrays["X_train"], arrays["y_train"], int(params["batch_size"]), True, seed)
    val_loader = make_loader(arrays["X_val"], arrays["y_val"], 1024, False, seed)
    result = fit(model, train_loader, val_loader, criterion, optimizer, cfg["pytorch"]["max_epochs"],
                 cfg["pytorch"]["patience"], device, cfg["pytorch"]["monitor"], on_epoch)
    return model, result, pos_weight


@torch.no_grad()
def predict_proba_array(model, X: np.ndarray) -> np.ndarray:
    """Failure probability for every row of an already-preprocessed float32 array."""
    model.eval()
    device = next(model.parameters()).device          # same device as the model
    logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
    return torch.sigmoid(logits).cpu().numpy().ravel()


# ======================================================================
# PART: PREDICT
# ======================================================================
class TorchPredictor:
    """checkpoint (weights + architecture + threshold) + preprocessor -> predictions for raw rows."""

    def __init__(self, checkpoint: dict, preprocessor, cfg: Config):
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.preprocessor = preprocessor
        self.model = model_from_architecture(checkpoint["arch"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.device = resolve_device(cfg["pytorch"]["device"])
        self.model.to(self.device)
        self.model.eval()
        
        self.threshold = float(checkpoint["threshold"])
        expected = list(checkpoint["input_columns"])
        if expected != cfg.feature_columns:
            raise ValueError(f"Checkpoint was trained on {expected} but config lists {cfg.feature_columns}")

    @classmethod
    def from_files(cls, cfg: Config, checkpoint_path=None, preprocessor_path=None) -> "TorchPredictor":
        checkpoint_path = checkpoint_path or cfg.checkpoint_path
        preprocessor_path = preprocessor_path or cfg.preprocessor_path
        for path in (checkpoint_path, preprocessor_path):
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Train the model first: python run_pipeline.py")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        return cls(checkpoint, joblib.load(preprocessor_path), cfg)

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        clean, _ = validate_inference_frame(df, self.cfg)
        x = torch.as_tensor(transform(self.preprocessor, clean, self.cfg)).to(self.device)
        return torch.sigmoid(self.model(x)).cpu().numpy().ravel()

    @torch.no_grad()
    def predict_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
        """Returns (predictions aligned with df rows, validation report with warnings)."""
        clean, report = validate_inference_frame(df, self.cfg)
        x = torch.as_tensor(transform(self.preprocessor, clean, self.cfg)).to(self.device)
        proba = torch.sigmoid(self.model(x)).cpu().numpy().ravel()
        return score_frame(proba, self.threshold, self.cfg, df.index), report


# ======================================================================
# PART: SKLEARN_PIPELINE
# ======================================================================
SKL_LABEL = "Scikit-learn baseline"


def build_pipeline(model, cfg: Config) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(cfg)), ("model", model)])


def candidate_models(cfg: Config) -> dict:
    s = cfg.seed
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=s),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=8, random_state=s),
        "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=s, n_jobs=-1),
    }


def tune_random_forest(X_train, y_train, cfg: Config) -> GridSearchCV:
    """Grid search on the TRAINING split only (cross-validation); scoring = average precision (PR-AUC)."""
    grid = {k: v for k, v in cfg["sklearn"]["rf_grid"].items()}
    cv = StratifiedKFold(n_splits=cfg["sklearn"]["cv_folds"], shuffle=True, random_state=cfg.seed)
    pipe = build_pipeline(RandomForestClassifier(random_state=cfg.seed, n_jobs=1), cfg)
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    return search


class SklearnPredictor:
    def __init__(self, pipeline: Pipeline, threshold: float, cfg: Config):
        self.pipeline, self.threshold, self.cfg = pipeline, float(threshold), cfg

    @classmethod
    def from_files(cls, cfg: Config) -> "SklearnPredictor":
        if not cfg.sklearn_model_path.exists():
            raise FileNotFoundError(f"{cfg.sklearn_model_path} not found. Run: python run_pipeline.py --stage baseline")
        bundle = joblib.load(cfg.sklearn_model_path)
        return cls(bundle["pipeline"], bundle["threshold"], cfg)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        clean, _ = validate_inference_frame(df, self.cfg)
        return self.pipeline.predict_proba(clean)[:, 1]

    def predict_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
        clean, report = validate_inference_frame(df, self.cfg)
        proba = self.pipeline.predict_proba(clean)[:, 1]
        return score_frame(proba, self.threshold, self.cfg, df.index), report


def run_baseline(cfg: Config) -> dict:
    cfg.make_dirs()
    splits = load_splits(cfg)
    X_train, y_train = xy(splits["train"], cfg)
    X_val, y_val = xy(splits["val"], cfg)
    start = time.time()

    # ---- 1. compare candidate models on the validation split -----------------
    rows, fitted = [], {}
    for name, model in candidate_models(cfg).items():
        pipe = build_pipeline(model, cfg).fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        m = M.compute_metrics(y_val, proba, 0.5)
        rows.append({"model": name, **{k: m[k] for k in ("precision", "recall", "f1", "pr_auc", "roc_auc")}})
        fitted[name] = (pipe, proba)

    # ---- 2. tuned random forest (CV on train only) ---------------------------
    search = tune_random_forest(X_train, y_train, cfg)
    tuned_proba = search.predict_proba(X_val)[:, 1]
    m = M.compute_metrics(y_val, tuned_proba, 0.5)
    rows.append({"model": "Random Forest (tuned)", **{k: m[k] for k in ("precision", "recall", "f1", "pr_auc", "roc_auc")}})
    fitted["Random Forest (tuned)"] = (search.best_estimator_, tuned_proba)

    comparison = pd.DataFrame(rows).round(4)
    candidates = comparison[~comparison["model"].str.startswith("Dummy")]
    best_name = candidates.sort_values("pr_auc", ascending=False).iloc[0]["model"]   # selection by validation PR-AUC
    pipeline, proba_val = fitted[best_name]

    # ---- 3. threshold chosen on validation, then frozen ----------------------
    thr = M.select_threshold(y_val, proba_val, cfg)
    val_metrics = M.compute_metrics(y_val, proba_val, thr["threshold"])

    # ---- 4. save everything ---------------------------------------------------
    joblib.dump({"pipeline": pipeline, "threshold": thr["threshold"], "model_name": best_name,
                 "input_columns": cfg.feature_columns}, cfg.sklearn_model_path)
    comparison.to_csv(cfg.report_file("baseline_validation_comparison.csv"), index=False)
    pd.DataFrame({"row_id": splits["val"]["row_id"], "y_true": y_val.values, "proba": proba_val}) \
        .to_csv(cfg.report_file("baseline_val_predictions.csv"), index=False)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    summary = {"model_name": best_name, "label": SKL_LABEL, "selected_by": "validation PR-AUC",
               "tuned_rf_best_params": best_params, "tuned_rf_cv_pr_auc": float(search.best_score_),
               "threshold": thr, "validation_metrics": val_metrics, "seconds": round(time.time() - start, 1)}
    mlu.write_json(cfg.report_file("baseline_summary.json"), summary)

    fig_dir = cfg.figures_dir
    cm_path = M.plot_confusion_matrix(y_val, proba_val, thr["threshold"], fig_dir / "baseline_val_confusion_matrix.png",
                                      f"{SKL_LABEL}: validation")

    # ---- 5. MLflow -------------------------------------------------------------
    mlu.setup_mlflow(cfg)
    with mlflow.start_run(run_name="sklearn_baseline") as run:
        mlflow.set_tags({"stage": "baseline", "framework": "scikit-learn", "model_label": SKL_LABEL})
        mlflow.log_params({"selected_model": best_name, "seed": cfg.seed, "split": json.dumps(cfg["data"]["split"]),
                           "features": ",".join(cfg.feature_columns), "threshold_objective": thr["objective"],
                           **{f"rf_{k}": v for k, v in best_params.items()}})
        mlflow.log_metrics(mlu.metrics_for_mlflow(val_metrics, "val_"))
        mlflow.log_metric("val_threshold", thr["threshold"])
        mlflow.log_metric("cv_pr_auc_tuned_rf", float(search.best_score_))
        mlu.log_files([cfg.report_file("baseline_validation_comparison.csv"), cm_path, cfg.report_file("baseline_summary.json")])
        mlu.log_model_compat(mlflow.sklearn.log_model, pipeline, "model",
                             input_example=X_train.head(3), serialization_format="cloudpickle")
        summary["mlflow_run_id"] = run.info.run_id
    mlu.write_json(cfg.report_file("baseline_summary.json"), summary)
    return summary
