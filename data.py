"""data.py"""
from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd
from core import Config
import hashlib
import json
from sklearn.model_selection import train_test_split
from core import load_config
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib
import matplotlib.pyplot as plt
import core as theme


# ======================================================================
# PART: VALIDATION
# ======================================================================
class SchemaError(ValueError):
    """Raised when data cannot be used. ``report`` holds every problem found."""

    def __init__(self, report: "ValidationReport"):
        self.report = report
        super().__init__("; ".join(report.errors))


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise SchemaError(self)


def _first_rows(mask: pd.Series, limit: int = 5) -> str:
    rows = [str(i) for i in mask[mask].index[:limit]]
    more = "" if int(mask.sum()) <= limit else f" (+{int(mask.sum()) - limit} more)"
    return ", ".join(rows) + more


def validate_raw_dataset(df: pd.DataFrame, cfg: Config) -> ValidationReport:
    """Check the training CSV against the expected AI4I schema."""
    rep = ValidationReport()
    d = cfg["data"]
    expected = cfg.feature_columns + [cfg.target]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")
        return rep

    extra = [c for c in df.columns if c not in expected]
    leak_present = [c for c in d["leakage_columns"] if c in df.columns]
    id_present = [c for c in d["id_columns"] if c in df.columns]
    unknown = [c for c in extra if c not in leak_present + id_present]
    if unknown:
        rep.warnings.append(f"Unexpected extra columns (ignored, not renamed): {unknown}")
    rep.info.update(leakage_columns_found=leak_present, id_columns_found=id_present)

    if len(df) != d["expected_rows"]:
        rep.warnings.append(f"Row count is {len(df)}, the official AI4I 2020 file has {d['expected_rows']} rows.")

    for col in cfg.numeric_features:
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad = numeric.isna()
        if bad.any():
            rep.errors.append(f"Column '{col}' has {int(bad.sum())} missing / non-numeric values (rows {_first_rows(bad)}).")
            continue
        low, high = d["hard_limits"][col]
        out = (numeric < low) | (numeric > high)
        if out.any():
            rep.errors.append(f"Column '{col}' has {int(out.sum())} values outside [{low}, {high}].")

    for col in cfg.categorical_features:
        allowed = d["categories"][col]
        bad = ~df[col].astype(str).str.strip().str.upper().isin(allowed)
        if bad.any():
            rep.errors.append(f"Column '{col}' has {int(bad.sum())} values not in {allowed}.")

    target_values = set(pd.Series(df[cfg.target]).dropna().unique().tolist())
    if df[cfg.target].isna().any():
        rep.errors.append(f"Target '{cfg.target}' has missing values.")
    if not target_values <= {0, 1}:
        rep.errors.append(f"Target '{cfg.target}' must contain only 0/1, found {sorted(target_values)}.")
    elif len(target_values) < 2:
        rep.errors.append("Target has only one class; a classifier cannot be trained.")

    rep.info.update(rows=len(df), duplicated_rows=int(df.duplicated().sum()))
    return rep


def validate_inference_frame(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate rows to be scored and return a clean feature frame.

    The returned frame has exactly the six input columns, in training order, numeric
    columns as floats and ``Type`` upper-cased. The original index is preserved so the
    caller can put predictions back next to the original rows.
    Raises ``SchemaError`` when the data cannot be scored.
    """
    rep = ValidationReport()
    d = cfg["data"]
    cols = cfg.feature_columns

    if df is None or len(df) == 0:
        rep.errors.append("The file contains no rows.")
        raise SchemaError(rep)

    missing = [c for c in cols if c not in df.columns]
    if missing:
        rep.errors.append(f"Missing required columns: {missing}. Required: {cols}")
        raise SchemaError(rep)

    extra = [c for c in df.columns if c not in cols]
    leaks = [c for c in extra if c in d["leakage_columns"] or c == cfg.target]
    other = [c for c in extra if c not in leaks]
    if leaks:
        rep.warnings.append(f"Columns {leaks} are failure labels/causes; they are ignored and never used as inputs.")
    if other:
        rep.warnings.append(f"Extra columns ignored: {other}")

    clean = pd.DataFrame(index=df.index)
    for col in cfg.numeric_features:
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad = numeric.isna()
        if bad.any():
            rep.errors.append(f"'{col}' has {int(bad.sum())} empty or non-numeric values (rows {_first_rows(bad)}).")
            continue
        low, high = d["hard_limits"][col]
        out = (numeric < low) | (numeric > high)
        if out.any():
            rep.errors.append(f"'{col}' has {int(out.sum())} impossible values outside [{low}, {high}] (rows {_first_rows(out)}).")
        clean[col] = numeric.astype(float)

    for col in cfg.categorical_features:
        text = df[col].astype(str).str.strip().str.upper()
        allowed = d["categories"][col]
        bad = ~text.isin(allowed) | df[col].isna()
        if bad.any():
            rep.errors.append(f"'{col}' must be one of {allowed} (rows {_first_rows(bad)}).")
        clean[col] = text

    if rep.errors:
        raise SchemaError(rep)

    rep.info["rows"] = len(clean)
    return clean[cols], rep


def training_ranges_warnings(clean: pd.DataFrame, profile_ranges: dict | None) -> list[str]:
    """Warn (never block) when inputs fall outside the range seen during training."""
    warnings = []
    for col, (low, high) in (profile_ranges or {}).items():
        if col in clean.columns:
            out = int(((clean[col] < low) | (clean[col] > high)).sum())
            if out:
                warnings.append(f"{out} row(s) have '{col}' outside the training range [{low:g}, {high:g}]; "
                                "predictions there are extrapolations and less reliable.")
    return warnings


# ======================================================================
# PART: ETL
# ======================================================================
# ------------------------------------------------------------------ Extract
def load_raw(cfg: Config) -> pd.DataFrame:
    path = cfg.path("raw_csv")
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download ai4i2020.csv from the UCI repository "
            "(https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) "
            "and place it exactly there. See README.md, section 'Dataset'."
        )
    return pd.read_csv(path)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- Transform
def select_columns(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Keep the six inputs + target (+ UDI only as a traceability id, never as an input)."""
    keep = cfg.feature_columns + [cfg.target]
    out = df[keep].copy()
    out["Type"] = out["Type"].astype(str).str.strip().str.upper()
    id_col = "UDI" if "UDI" in df.columns else None
    out.insert(0, "row_id", df[id_col].values if id_col else df.index.values)
    out[cfg.target] = out[cfg.target].astype(int)
    return out


# --------------------------------------------------------------------- Load
def make_splits(table: pd.DataFrame, cfg: Config) -> dict[str, pd.DataFrame]:
    """Stratified train / validation / test split with a fixed seed."""
    s = cfg["data"]["split"]
    if abs(s["train"] + s["val"] + s["test"] - 1.0) > 1e-9:
        raise ValueError("split fractions must add up to 1.0")
    y = table[cfg.target]
    train_val, test = train_test_split(table, test_size=s["test"], stratify=y, random_state=cfg.seed)
    val_share = s["val"] / (s["train"] + s["val"])
    train, val = train_test_split(train_val, test_size=val_share, stratify=train_val[cfg.target],
                                  random_state=cfg.seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True)}


def profile_raw(df: pd.DataFrame, cfg: Config, report) -> dict:
    """Facts about the raw file (provenance + quality) shown in the Data Quality page."""
    numeric_ranges = {c: [float(df[c].min()), float(df[c].max())] for c in cfg.numeric_features}
    counts = df[cfg.target].value_counts().sort_index()
    return {
        "source_file": cfg.path("raw_csv").name,
        "sha256": file_sha256(cfg.path("raw_csv")),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicated_rows": int(df.duplicated().sum()),
        "target": cfg.target,
        "target_counts": {str(k): int(v) for k, v in counts.items()},
        "failure_rate": float(df[cfg.target].mean()),
        "categories": {c: {str(k): int(v) for k, v in df[c].value_counts().items()}
                       for c in cfg.categorical_features},
        "numeric_ranges": numeric_ranges,
        "numeric_summary": df[cfg.numeric_features].describe().round(3).to_dict(),
        "excluded_identifier_columns": report.info.get("id_columns_found", []),
        "excluded_leakage_columns": report.info.get("leakage_columns_found", []),
        "validation_warnings": report.warnings,
    }


def run_etl(cfg: Config) -> dict:
    cfg.make_dirs()
    raw = load_raw(cfg)
    report = validate_raw_dataset(raw, cfg)
    for message in report.warnings:
        print("WARNING:", message)
    report.raise_if_failed()

    table = select_columns(raw, cfg)
    splits = make_splits(table, cfg)
    for name, frame in splits.items():
        frame.to_csv(cfg.processed_dir / f"{name}.csv", index=False)

    ids = {n: set(f["row_id"]) for n, f in splits.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]), \
        "splits overlap"

    summary = {
        "seed": cfg.seed,
        "fractions": cfg["data"]["split"],
        "sizes": {n: int(len(f)) for n, f in splits.items()},
        "positives": {n: int(f[cfg.target].sum()) for n, f in splits.items()},
        "failure_rate": {n: float(f[cfg.target].mean()) for n, f in splits.items()},
        "features": cfg.feature_columns,
        "excluded": {"identifiers": cfg["data"]["id_columns"], "leakage": cfg["data"]["leakage_columns"]},
    }
    cfg.report_file("split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cfg.report_file("data_profile.json").write_text(
        json.dumps(profile_raw(raw, cfg, report), indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------- used by every later stage
def load_splits(cfg: Config) -> dict[str, pd.DataFrame]:
    """Read the saved splits so *every* stage uses exactly the same rows."""
    out = {}
    for name in ("train", "val", "test"):
        path = cfg.processed_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the ETL stage first: python run_pipeline.py --stage etl")
        out[name] = pd.read_csv(path)
    return out


def xy(frame: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    return frame[cfg.feature_columns], frame[cfg.target]


# ======================================================================
# PART: PREPROCESSING
# ======================================================================
def build_preprocessor(cfg: Config) -> ColumnTransformer:
    """An *unfitted* preprocessor (also used inside the scikit-learn baseline pipeline)."""
    categories = [cfg["data"]["categories"][c] for c in cfg.categorical_features]
    return ColumnTransformer([
        ("num", StandardScaler(), cfg.numeric_features),
        ("cat", OneHotEncoder(categories=categories, handle_unknown="error", sparse_output=False),
         cfg.categorical_features),
    ])


def fit_preprocessor(X_train: pd.DataFrame, cfg: Config) -> ColumnTransformer:
    pre = build_preprocessor(cfg)
    pre.fit(X_train[cfg.feature_columns])
    return pre


def transform(pre: ColumnTransformer, X: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Apply a fitted preprocessor; always float32 with the training column order."""
    return pre.transform(X[cfg.feature_columns]).astype(np.float32)


def save_preprocessor(pre: ColumnTransformer, cfg: Config) -> dict:
    cfg.preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, cfg.preprocessor_path)
    info = {
        "input_columns": cfg.feature_columns,
        "output_features": [str(n) for n in pre.get_feature_names_out()],
        "n_output_features": int(len(pre.get_feature_names_out())),
        "categories": cfg["data"]["categories"],
        "fitted_on": "training split only",
        "numeric_means": {c: float(m) for c, m in zip(cfg.numeric_features, pre.named_transformers_["num"].mean_)},
        "numeric_stds": {c: float(s) for c, s in zip(cfg.numeric_features, pre.named_transformers_["num"].scale_)},
    }
    cfg.feature_names_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def load_preprocessor(cfg: Config) -> ColumnTransformer:
    if not cfg.preprocessor_path.exists():
        raise FileNotFoundError(f"{cfg.preprocessor_path} not found. Run: python run_pipeline.py --stage preprocess")
    return joblib.load(cfg.preprocessor_path)


def load_arrays(cfg: Config) -> dict:
    """Everything the PyTorch code needs: transformed float32 arrays and 0/1 labels."""
    splits = load_splits(cfg)
    pre = load_preprocessor(cfg)
    out = {"preprocessor": pre}
    for name, frame in splits.items():
        X, y = xy(frame, cfg)
        out[f"X_{name}"] = transform(pre, X, cfg)
        out[f"y_{name}"] = y.to_numpy(dtype=np.float32)
        out[f"raw_{name}"] = frame
    return out


def run_preprocessing(cfg: Config) -> dict:
    splits = load_splits(cfg)
    X_train, _ = xy(splits["train"], cfg)
    pre = fit_preprocessor(X_train, cfg)
    return save_preprocessor(pre, cfg)


# ======================================================================
# PART: EDA
# ======================================================================
matplotlib.use("Agg")


theme.apply_matplotlib_style()


def run_eda(cfg: Config) -> dict:
    cfg.make_dirs()
    train = load_splits(cfg)["train"]
    target = cfg.target
    out = cfg.figures_dir
    saved = []

    # 1. class balance -> why accuracy alone is misleading
    counts = train[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    bars = ax.bar(["No failure (0)", "Failure (1)"], counts.values, color=[theme.SAGE, theme.WINE_DEEP])
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Machines (training split)", title="Target balance")
    fig.savefig(out / "eda_01_target_balance.png"); plt.close(fig); saved.append("eda_01_target_balance.png")

    # 2. numeric distributions by class
    cols = cfg.numeric_features
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, col in zip(axes.ravel(), cols):
        for label, colour, name in ((0, theme.SAGE, "No failure"), (1, theme.WINE_DEEP, "Failure")):
            ax.hist(train.loc[train[target] == label, col], bins=30, alpha=0.65, color=colour,
                    label=name, density=True)
        ax.set_title(col, fontsize=10)
    axes.ravel()[-1].axis("off")
    axes.ravel()[0].legend(frameon=False)
    fig.suptitle("Feature distributions by class (density)", color=theme.WINE_DEEP, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "eda_02_distributions.png"); plt.close(fig)
    saved.append("eda_02_distributions.png")

    # 3. correlation heat-map (numeric features + target)
    corr = train[cols + [target]].corr()
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(corr, cmap=theme.diverging_cmap(), vmin=-1, vmax=1)
    ax.grid(False)
    names = [c.split(" [")[0] for c in corr.columns]
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(corr.iloc[i, j]) > 0.7 else theme.TEXT)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation (training split)")
    fig.savefig(out / "eda_03_correlation.png"); plt.close(fig); saved.append("eda_03_correlation.png")

    # 4. failure rate per product type
    rate = train.groupby("Type")[target].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    bars = ax.bar(rate.index, rate["mean"] * 100, color=theme.ROSE_DUSTY)
    ax.bar_label(bars, labels=[f"{m * 100:.1f}%\n(n={n})" for m, n in zip(rate["mean"], rate["count"])], padding=3)
    ax.set(ylabel="Failure rate (%)", title="Failure rate by product type")
    ax.set_ylim(0, rate["mean"].max() * 100 * 1.35)
    fig.savefig(out / "eda_04_failure_by_type.png"); plt.close(fig); saved.append("eda_04_failure_by_type.png")

    # 5. torque vs speed coloured by failure (the physics of power failures shows up here)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ok = train[train[target] == 0]; bad = train[train[target] == 1]
    ax.scatter(ok["Rotational speed [rpm]"], ok["Torque [Nm]"], s=6, alpha=0.3, color=theme.SAGE, label="No failure")
    ax.scatter(bad["Rotational speed [rpm]"], bad["Torque [Nm]"], s=14, alpha=0.9, color=theme.WINE_DEEP,
               edgecolor="white", linewidth=0.4, label="Failure")
    ax.set(xlabel="Rotational speed [rpm]", ylabel="Torque [Nm]", title="Torque vs speed")
    ax.legend(frameon=False)
    fig.savefig(out / "eda_05_torque_vs_speed.png"); plt.close(fig); saved.append("eda_05_torque_vs_speed.png")

    pos = int(counts.get(1, 0)); neg = int(counts.get(0, 0))
    summary = {
        "figures": saved,
        "train_rows": int(len(train)),
        "failure_share_percent": round(100 * pos / max(pos + neg, 1), 2),
        "majority_class_accuracy": round(neg / max(pos + neg, 1), 4),
        "imbalance_note": (f"A model that always predicts 'no failure' would be {neg / max(pos + neg, 1):.1%} accurate "
                           "and catch zero failures, so accuracy alone is not a useful headline metric. "
                           "This project reports precision, recall, F1, PR-AUC and ROC-AUC instead."),
        "correlation_with_target": {c: round(float(corr.loc[c, target]), 3) for c in cols},
    }
    cfg.report_file("eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
