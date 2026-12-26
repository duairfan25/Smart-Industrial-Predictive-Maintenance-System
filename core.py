"""core.py"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import yaml
import numpy as np
import pandas as pd
import json
import mlflow
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve


# ======================================================================
# PART: CONFIG
# ======================================================================
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.yaml"


def _deep_update(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


@dataclass
class Config:
    raw: dict
    root: Path
    config_file: Path = DEFAULT_CONFIG_FILE   # the YAML this object was loaded from (logged to MLflow)

    # ---- dictionary-style access -------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    # ---- frequently used values --------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def target(self) -> str:
        return self.raw["data"]["target"]

    @property
    def numeric_features(self) -> list[str]:
        return list(self.raw["data"]["numeric_features"])

    @property
    def categorical_features(self) -> list[str]:
        return list(self.raw["data"]["categorical_features"])

    @property
    def feature_columns(self) -> list[str]:
        """The six permitted model inputs, in the order used everywhere."""
        return self.numeric_features + self.categorical_features

    # ---- paths ----------------------------------------------------------------
    def path(self, key: str) -> Path:
        return self.root / self.raw["paths"][key]

    @property
    def processed_dir(self) -> Path:
        return self.path("processed_dir")

    @property
    def artifacts_dir(self) -> Path:
        return self.path("artifacts_dir")

    @property
    def reports_dir(self) -> Path:
        return self.path("reports_dir")

    @property
    def figures_dir(self) -> Path:
        return self.path("figures_dir")

    @property
    def checkpoint_path(self) -> Path:
        return self.artifacts_dir / "checkpoints" / "best_model.pt"

    @property
    def sklearn_model_path(self) -> Path:
        return self.artifacts_dir / "checkpoints" / "sklearn_baseline.joblib"

    @property
    def preprocessor_path(self) -> Path:
        return self.artifacts_dir / "preprocessing" / "preprocessor.joblib"

    @property
    def feature_names_path(self) -> Path:
        return self.artifacts_dir / "preprocessing" / "feature_names.json"

    def report_file(self, name: str) -> Path:
        return self.reports_dir / name

    def make_dirs(self) -> None:
        for folder in (self.processed_dir, self.reports_dir, self.figures_dir,
                       self.checkpoint_path.parent, self.preprocessor_path.parent,
                       self.path("optuna_db").parent, self.path("mlflow_artifacts")):
            folder.mkdir(parents=True, exist_ok=True)


def load_config(config_file: str | Path | None = None, root: str | Path | None = None,
                overrides: dict | None = None) -> Config:
    """Read the YAML file. ``root`` changes where relative paths point (used by tests)."""
    config_file = Path(config_file) if config_file else DEFAULT_CONFIG_FILE
    with open(config_file, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if overrides:
        raw = _deep_update(copy.deepcopy(raw), overrides)
    return Config(raw=raw, root=Path(root) if root else PROJECT_ROOT, config_file=config_file)


# ======================================================================
# PART: THEME
# ======================================================================
BG = "#F9E9ED"            # page background (blush pink)
BG_GLOW = "#FFF8FA"       # soft highlight in the top-right corner of the page
SURFACE = "#FFFFFF"       # cards, figure background
SURFACE_2 = "#FBEFF2"     # raised / alternate surfaces
LINE = "#E6CBD3"          # borders and grid lines
TEXT = "#2A1420"          # main text (deep plum-black)
MUTED = "#7E6470"         # secondary text
ACCENT = "#B03A57"        # rose-burgundy highlight
BLUSH = "#E8B4C0"         # soft pink fills
ROSE_DUSTY = "#D18A97"
ROSE_LIGHT = "#F4C7D1"    # text/lines on dark burgundy surfaces
WINE = "#9B2A45"
WINE_DEEP = "#7B1E34"     # burgundy
WINE_DARK = "#3A0D18"
SAGE = "#4C8A64"
SAGE_SOFT = "#A9C7B2"
OLIVE = "#8A8F4A"
AMBER = "#C98A12"
DANGER = "#B3263F"
SIDE_TOP = "#1A0B10"      # sidebar stays dark burgundy
SIDE_BOTTOM = "#0E0709"
SIDE_TEXT = "#F3EDEB"
SIDE_MUTED = "#C9B4BA"
SIDE_LINE = "#3A2A30"

RISK_COLORS = {"Low": "#2F7D52", "Medium": "#E0A526", "High": "#B3263F"}
RISK_TEXT = {"Low": "#FFFFFF", "Medium": "#2A1420", "High": "#FFFFFF"}
MODEL_COLORS = {"PyTorch MLP": WINE_DEEP, "Scikit-learn baseline": SAGE}


def css_variables() -> str:
    """CSS custom properties for assets/style.css (single source of truth for the colours)."""
    pairs = {"bg": BG, "bg-glow": BG_GLOW, "surface": SURFACE, "surface-2": SURFACE_2, "line": LINE, "text": TEXT,
             "muted": MUTED, "accent": ACCENT, "blush": BLUSH, "rose-dusty": ROSE_DUSTY, "rose-light": ROSE_LIGHT,
             "wine": WINE, "wine-deep": WINE_DEEP, "wine-dark": WINE_DARK, "sage": SAGE, "amber": AMBER, "danger": DANGER,
             "side-top": SIDE_TOP, "side-bottom": SIDE_BOTTOM, "side-text": SIDE_TEXT, "side-muted": SIDE_MUTED,
             "side-line": SIDE_LINE}
    return ":root{" + ";".join(f"--{k}:{v}" for k, v in pairs.items()) + "}"


def apply_matplotlib_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": LINE, "axes.labelcolor": TEXT, "axes.titlecolor": WINE_DEEP,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "legend.labelcolor": TEXT, "legend.facecolor": SURFACE, "legend.edgecolor": LINE,
        "axes.prop_cycle": mpl.cycler(color=[WINE_DEEP, SAGE, ROSE_DUSTY, OLIVE, AMBER]),
        "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
        "axes.grid": True, "grid.color": LINE, "grid.alpha": 0.8, "grid.linewidth": 0.7,
    })


def dark_cmap(high_color: str = WINE_DEEP):
    """White-to-burgundy colour map (used for confusion matrices)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("pm_seq", [SURFACE_2, high_color])


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("pm_div", [DANGER, "#FFFFFF", SAGE])


# ======================================================================
# PART: RISK
# ======================================================================
def risk_level(probability: float, threshold: float, cfg: Config) -> str:
    """High: p >= threshold (the model predicts failure).  Medium: p >= fraction * threshold.  Low: below."""
    if probability >= threshold:
        return "High"
    if probability >= threshold * cfg["risk"]["medium_fraction_of_threshold"]:
        return "Medium"
    return "Low"


def score_frame(proba: np.ndarray, threshold: float, cfg: Config, index) -> pd.DataFrame:
    """Prediction table aligned with the input rows (same index, same order)."""
    levels = [risk_level(p, threshold, cfg) for p in proba]
    return pd.DataFrame({
        "failure_probability": np.round(proba.astype(float), 6),
        "predicted_failure": (proba >= threshold).astype(int),
        "risk_level": levels,
        "recommended_action": [cfg["risk"]["actions"][lvl] for lvl in levels],
    }, index=index)


# ======================================================================
# PART: MLFLOW_UTILS
# ======================================================================
def tracking_uri(cfg: Config) -> str:
    return "sqlite:///" + cfg.path("mlflow_db").resolve().as_posix()


def setup_mlflow(cfg: Config) -> str:
    """Point MLflow at the project store and make sure the named experiment exists."""
    cfg.make_dirs()
    mlflow.set_tracking_uri(tracking_uri(cfg))
    name = cfg["project"]["experiment_name"]
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        mlflow.create_experiment(name, artifact_location=cfg.path("mlflow_artifacts").resolve().as_uri())
    mlflow.set_experiment(name)
    return mlflow.get_experiment_by_name(name).experiment_id


def log_history(history: list[dict], keys: list[str], run_id: str | None = None, prefix: str = "") -> None:
    """Log one value per epoch (step = epoch) in a single batch call."""
    client = MlflowClient()
    run_id = run_id or mlflow.active_run().info.run_id
    metrics = [Metric(f"{prefix}{k}", float(h[k]), 0, int(h["epoch"])) for h in history for k in keys if k in h]
    for start in range(0, len(metrics), 900):
        client.log_batch(run_id, metrics=metrics[start:start + 900])


def log_files(paths, artifact_path: str | None = None) -> None:
    for path in paths:
        if path and Path(path).exists():
            mlflow.log_artifact(str(path), artifact_path=artifact_path)


def metrics_for_mlflow(metrics: dict, prefix: str) -> dict:
    """Keep only numeric, finite values (MLflow metrics must be numbers)."""
    return {f"{prefix}{k}": float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and v == v and k != "threshold"}


def runs_dataframe(cfg: Config, max_results: int = 500) -> pd.DataFrame:
    """All runs of the project experiment as a table (used by the Experiment Lab page)."""
    uri = tracking_uri(cfg)
    if not cfg.path("mlflow_db").exists():
        return pd.DataFrame()
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(cfg["project"]["experiment_name"])
    if experiment is None:
        return pd.DataFrame()
    return mlflow.search_runs([experiment.experiment_id], max_results=max_results, output_format="pandas")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def log_model_compat(log_fn, model, name: str, **kwargs):
    """MLflow 3 renamed ``artifact_path`` to ``name``; support both."""
    try:
        return log_fn(model, name=name, **kwargs)
    except TypeError:
        return log_fn(model, artifact_path=name, **kwargs)


# ======================================================================
# PART: METRICS
# ======================================================================
matplotlib.use("Agg")


apply_matplotlib_style()


# ------------------------------------------------------------------ metrics
def compute_metrics(y_true, proba, threshold: float) -> dict:
    """All headline metrics at one decision threshold (predict failure when proba >= threshold)."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)) if both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, proba)) if both_classes else float("nan"),
        "accuracy": float(accuracy_score(y_true, pred)),   # shown for completeness, not a headline metric
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "support_failure": int((y_true == 1).sum()), "support_no_failure": int((y_true == 0).sum()),
        "n": int(len(y_true)),
    }


def text_report(y_true, proba, threshold: float) -> str:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return classification_report(y_true, pred, target_names=["No failure", "Failure"], digits=3, zero_division=0)


def bootstrap_ci(y_true, proba, threshold: float, n_boot: int = 500, seed: int = 42) -> dict:
    """95% bootstrap interval for F1, recall and PR-AUC.

    With only a few dozen failures in the test set, one number is noisy; the interval shows how much.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    scores = {"f1": [], "recall": [], "pr_auc": []}
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, pp = y_true[idx], proba[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        pred = (pp >= threshold).astype(int)
        scores["f1"].append(f1_score(yt, pred, zero_division=0))
        scores["recall"].append(recall_score(yt, pred, zero_division=0))
        scores["pr_auc"].append(average_precision_score(yt, pp))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")] * 2
            for k, v in scores.items()}


# ---------------------------------------------------------------- threshold
def select_threshold(y_val, proba_val, cfg: Config) -> dict:
    """Pick the decision threshold on VALIDATION data only, then freeze it.

    objective = recall_at_min_precision : highest recall whose precision >= min_precision
                (falls back to best F1 when no threshold reaches that precision)
    objective = max_fbeta               : maximise F-beta (beta=2 weights recall more than precision)
    """
    t = cfg["threshold"]
    y_val = np.asarray(y_val).astype(int)
    precision, recall, thresholds = precision_recall_curve(y_val, proba_val)
    p, r = precision[:-1], recall[:-1]                       # align with `thresholds`
    note = ""
    if len(thresholds) == 0:
        return {"threshold": 0.5, "objective": t["objective"], "note": "no valid thresholds, used 0.5"}

    def fbeta(beta):
        return (1 + beta ** 2) * p * r / np.maximum(beta ** 2 * p + r, 1e-12)

    if t["objective"] == "recall_at_min_precision":
        ok = p >= t["min_precision"]
        if ok.any():
            candidates = np.where(ok)[0]
            best = candidates[np.lexsort((thresholds[candidates], p[candidates], r[candidates]))[-1]]
            note = f"highest recall with validation precision >= {t['min_precision']}"
        else:
            best = int(np.argmax(fbeta(1.0)))
            note = f"no threshold reached precision {t['min_precision']}; fell back to best F1"
    elif t["objective"] == "max_fbeta":
        best = int(np.argmax(fbeta(t["beta"])))
        note = f"maximum F{t['beta']:g} on validation"
    else:
        raise ValueError(f"unknown threshold objective: {t['objective']}")
    return {"threshold": float(thresholds[best]), "objective": t["objective"], "note": note,
            "val_precision": float(p[best]), "val_recall": float(r[best]), "min_precision": t["min_precision"]}


# --------------------------------------------------------------------- plots
def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion_matrix(y_true, proba, threshold, path, title):
    pred = (np.asarray(proba) >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap=dark_cmap())
    ax.grid(False)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() * 0.55 else TEXT, fontweight="bold")
    ax.set_xticks([0, 1], ["Pred: no failure", "Pred: failure"])
    ax.set_yticks([0, 1], ["Actual: no failure", "Actual: failure"])
    ax.set_title(f"{title}\n(threshold {threshold:.3f})")
    return _save(fig, path)


def plot_roc_pr(curves: dict, path_roc, path_pr, title_suffix=""):
    """curves = {model name: (y_true, proba)}"""
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})",
                color=MODEL_COLORS.get(name))
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"ROC curve {title_suffix}")
    ax.legend(loc="lower right", frameon=True)
    _save(fig, path_roc)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for name, (y, p) in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, lw=2, label=f"{name} (PR-AUC {average_precision_score(y, p):.3f})",
                color=MODEL_COLORS.get(name))
    base = float(np.mean(list(curves.values())[0][0]))
    ax.axhline(base, ls="--", color=MUTED, lw=1, label=f"No-skill ({base:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curve {title_suffix}", ylim=(0, 1.02))
    ax.legend(loc="lower left", frameon=True)
    _save(fig, path_pr)


def plot_loss_curves(history: list[dict], path, best_epoch: int | None = None, min_val_loss_epoch: int | None = None):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(epochs, [h["train_loss"] for h in history], lw=2, color=WINE_DEEP, label="Train loss")
    ax.plot(epochs, [h["val_loss"] for h in history], lw=2, color=SAGE, label="Validation loss")
    if min_val_loss_epoch:
        ax.axvline(min_val_loss_epoch, ls=":", color=DANGER, lw=1.6,
                   label=f"Lowest val. loss (epoch {min_val_loss_epoch})")
    if best_epoch:
        ax.axvline(best_epoch, ls="--", color=AMBER, lw=1.6,
                   label=f"Best checkpoint (epoch {best_epoch})")
    ax.set(xlabel="Epoch", ylabel="Loss (BCE with logits)", title="Training vs validation loss")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_threshold_tradeoff(y_val, proba_val, chosen: float, path):
    precision, recall, thresholds = precision_recall_curve(y_val, proba_val)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(thresholds, precision[:-1], lw=2, color=WINE_DEEP, label="Precision")
    ax.plot(thresholds, recall[:-1], lw=2, color=SAGE, label="Recall")
    ax.axvline(chosen, ls="--", color=AMBER, lw=2, label=f"Chosen threshold {chosen:.3f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Validation: precision / recall vs threshold",
           ylim=(0, 1.02))
    ax.legend(frameon=False)
    return _save(fig, path)


def analyse_overfitting(history: list[dict], best_epoch: int) -> dict:
    """Describe where validation loss stops improving while training loss keeps falling."""
    val = np.array([h["val_loss"] for h in history])
    train = np.array([h["train_loss"] for h in history])
    epochs = np.array([h["epoch"] for h in history])
    i_min = int(np.argmin(val))
    min_epoch = int(epochs[i_min])
    later = slice(i_min + 1, None)
    rising = bool(len(val[later]) >= 3 and val[later].mean() > val[i_min] * 1.02)
    train_falling = bool(len(train[later]) >= 3 and train[later].mean() < train[i_min])
    overfit = rising and train_falling
    if overfit:
        text = (f"Validation loss is lowest at epoch {min_epoch} and then rises while training loss keeps "
                f"falling, so overfitting begins after epoch {min_epoch}. The saved checkpoint comes from epoch "
                f"{best_epoch} (best validation {history[0].get('monitor_name', 'metric')}); early stopping "
                f"ended training and restored it.")
    else:
        text = (f"No clear overfitting: validation loss is lowest at epoch {min_epoch} and does not rise "
                f"meaningfully afterwards. The checkpoint comes from epoch {best_epoch}.")
    return {"min_val_loss_epoch": min_epoch, "best_checkpoint_epoch": int(best_epoch),
            "overfitting_detected": overfit, "epochs_run": int(len(history)), "summary": text}
