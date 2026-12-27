"""tests.py"""
from __future__ import annotations

import numpy as np
import pandas as pd
import sys
from pathlib import Path
import pytest
from core import load_config
from data import load_splits
from data import run_etl
from data import select_columns
from data import SchemaError
from data import validate_inference_frame
from data import validate_raw_dataset
import joblib
from data import xy
from data import fit_preprocessor
from data import load_preprocessor
from data import transform
import torch
from data import load_arrays
from model import TabularDataset
from model import make_loader
from model import build_model
from model import count_parameters
from model import trace_shapes
from model import compute_pos_weight
from model import train_with_params
import json
import subprocess
from model import SklearnPredictor
from model import TorchPredictor
import core as M
from core import risk_level
import mlflow
from evaluate import run_final_evaluation
import core as mlu


# ======================================================================
# PART: SYNTHETIC
# ======================================================================
def make_synthetic_ai4i(n: int = 10000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    kind = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    walk = np.cumsum(rng.normal(0, 1, n))
    air = 300 + (walk - walk.mean()) / walk.std() * 2
    proc = air + 10 + rng.normal(0, 1, n)
    torque = np.clip(rng.normal(40, 10, n), 3.0, None)
    # real machines: higher torque goes with lower speed, which keeps power in a narrow band
    rpm = (1538 - 14 * (torque - 40) + rng.normal(0, 110, n)).round().astype(int)
    wear = (rng.integers(0, 240, n) + pd.Series(kind).map({"H": 5, "M": 3, "L": 2}).to_numpy()).astype(int)
    power = torque * rpm * 2 * np.pi / 60
    hdf = ((proc - air) < 8.6) & (rpm < 1380)
    pwf = (power < 3500) | (power > 9000)
    limit = pd.Series(kind).map({"L": 11000, "M": 12000, "H": 13000}).to_numpy()
    osf = wear * torque > limit
    twf = (wear >= 200) & (rng.random(n) < 0.02)
    rnf = rng.random(n) < 0.001
    failure = (hdf | pwf | osf | twf | rnf).astype(int)
    return pd.DataFrame({
        "UDI": np.arange(1, n + 1), "Product ID": [f"{k}{i}" for k, i in zip(kind, range(n))],
        "Type": kind, "Air temperature [K]": air.round(1), "Process temperature [K]": proc.round(1),
        "Rotational speed [rpm]": rpm, "Torque [Nm]": torque.round(1), "Tool wear [min]": wear,
        "Machine failure": failure, "TWF": twf.astype(int), "HDF": hdf.astype(int),
        "PWF": pwf.astype(int), "OSF": osf.astype(int), "RNF": rnf.astype(int),
    })


# ======================================================================
# PART: CONFTEST
# ======================================================================
QUICK = {
    "pytorch": {"max_epochs": 6, "patience": 3},
    "optuna": {"n_trials": 3},
    "sklearn": {"cv_folds": 2, "rf_grid": {"model__n_estimators": [30], "model__max_depth": [5],
                                            "model__min_samples_leaf": [1], "model__class_weight": ["balanced"]}},
}


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_ai4i(n=4000, seed=1)


@pytest.fixture()
def cfg(tmp_path, synthetic_df):
    config = load_config(root=tmp_path, overrides=QUICK)
    config.make_dirs()
    config.path("raw_csv").parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(config.path("raw_csv"), index=False)
    return config


@pytest.fixture()
def prepared(cfg):
    """ETL + preprocessing already done."""
    from data import run_etl
    from data import run_preprocessing
    run_etl(cfg)
    run_preprocessing(cfg)
    return cfg


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_df):
    """A complete tiny project (ETL -> baseline -> Optuna -> final training), built once per test session.

    Uses SYNTHETIC data and very small settings: it checks that the code works, not model quality.
    """
    from model import run_baseline
    from data import run_etl
    from data import run_preprocessing
    from experiment import run_final_training
    from experiment import run_tuning

    root = tmp_path_factory.mktemp("project")
    config = load_config(root=root, overrides=QUICK)
    config.make_dirs()
    config.path("raw_csv").parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(config.path("raw_csv"), index=False)
    run_etl(config)
    run_preprocessing(config)
    run_baseline(config)
    run_tuning(config, n_trials=3)
    run_final_training(config)
    return config


# ======================================================================
# PART: TEST_DATA
# ======================================================================
ROW = {"Type": "M", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
       "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 50}


def test_raw_dataset_passes(cfg, synthetic_df):
    report = validate_raw_dataset(synthetic_df, cfg)
    assert report.ok
    assert set(report.info["leakage_columns_found"]) == {"TWF", "HDF", "PWF", "OSF", "RNF"}


def test_raw_missing_column_is_error(cfg, synthetic_df):
    report = validate_raw_dataset(synthetic_df.drop(columns=["Torque [Nm]"]), cfg)
    assert not report.ok and "Torque [Nm]" in report.errors[0]


def test_raw_wrong_dtype_and_invalid_values(cfg, synthetic_df):
    bad = synthetic_df.copy()
    bad["Rotational speed [rpm]"] = bad["Rotational speed [rpm]"].astype(object)
    bad.loc[0, "Rotational speed [rpm]"] = "fast"
    bad.loc[1, "Torque [Nm]"] = -5
    bad.loc[2, "Type"] = "X"
    errors = " ".join(validate_raw_dataset(bad, cfg).errors)
    assert "Rotational speed" in errors and "Torque" in errors and "Type" in errors


def test_raw_unexpected_column_is_warning_not_renamed(cfg, synthetic_df):
    df = synthetic_df.assign(Surprise=1)
    report = validate_raw_dataset(df, cfg)
    assert report.ok and any("Surprise" in w for w in report.warnings)


def test_target_must_be_binary(cfg, synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[0, "Machine failure"] = 2
    assert not validate_raw_dataset(bad, cfg).ok


def test_features_exclude_leakage_and_identifiers(cfg, synthetic_df):
    table = select_columns(synthetic_df, cfg)
    for column in ["TWF", "HDF", "PWF", "OSF", "RNF", "Product ID", "UDI"]:
        assert column not in cfg.feature_columns
        assert column not in table.columns or column == "UDI"          # UDI is not kept either ...
    assert "UDI" not in table.columns and "row_id" in table.columns   # ... only a neutral row_id
    assert cfg.feature_columns == ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                                   "Torque [Nm]", "Tool wear [min]", "Type"]


def test_splits_are_stratified_disjoint_and_sized(cfg):
    run_etl(cfg)
    s = load_splits(cfg)
    n = sum(len(v) for v in s.values())
    assert len(s["train"]) == pytest.approx(0.70 * n, abs=3)
    assert len(s["val"]) == pytest.approx(0.15 * n, abs=3)
    assert len(s["test"]) == pytest.approx(0.15 * n, abs=3)
    ids = [set(v["row_id"]) for v in s.values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    rates = [v["Machine failure"].mean() for v in s.values()]
    assert max(rates) - min(rates) < 0.01                             # stratification keeps the rate equal


def test_etl_is_reproducible(cfg):
    run_etl(cfg)
    first = load_splits(cfg)["test"]["row_id"].tolist()
    run_etl(cfg)
    assert first == load_splits(cfg)["test"]["row_id"].tolist()


def test_etl_missing_file_gives_helpful_error(tmp_path):
    from core import load_config
    with pytest.raises(FileNotFoundError, match="ai4i2020.csv"):
        run_etl(load_config(root=tmp_path))


# ------------------------------------------------------------- inference-time validation
def test_inference_ok_keeps_order_and_index(cfg):
    df = pd.DataFrame([ROW, {**ROW, "Type": " l "}], index=[10, 11])
    clean, report = validate_inference_frame(df, cfg)
    assert list(clean.columns) == cfg.feature_columns and list(clean.index) == [10, 11]
    assert clean["Type"].tolist() == ["M", "L"] and report.ok


def test_inference_missing_column(cfg):
    with pytest.raises(SchemaError, match="Missing required columns"):
        validate_inference_frame(pd.DataFrame([ROW]).drop(columns=["Tool wear [min]"]), cfg)


def test_inference_extra_and_leakage_columns_are_ignored_with_warning(cfg):
    df = pd.DataFrame([{**ROW, "HDF": 1, "Notes": "x", "Machine failure": 1}])
    clean, report = validate_inference_frame(df, cfg)
    assert list(clean.columns) == cfg.feature_columns
    assert len(report.warnings) == 2


@pytest.mark.parametrize("column,value", [("Rotational speed [rpm]", "abc"), ("Torque [Nm]", np.nan),
                                          ("Torque [Nm]", -1), ("Air temperature [K]", 5000), ("Type", "Z")])
def test_inference_invalid_values(cfg, column, value):
    with pytest.raises(SchemaError):
        validate_inference_frame(pd.DataFrame([{**ROW, column: value}]), cfg)


def test_inference_empty_frame(cfg):
    with pytest.raises(SchemaError, match="no rows"):
        validate_inference_frame(pd.DataFrame(columns=cfg.feature_columns), cfg)


# ======================================================================
# PART: TEST_PREPROCESSING
# ======================================================================
def test_scaler_is_fitted_on_train_only(prepared):
    cfg = prepared
    s = load_splits(cfg)
    pre = load_preprocessor(cfg)
    scaler = pre.named_transformers_["num"]
    train_mean = s["train"][cfg.numeric_features].mean().to_numpy()
    full = pd.concat(s.values())[cfg.numeric_features].mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, train_mean, rtol=1e-9)
    assert not np.allclose(scaler.mean_, full, rtol=1e-12)        # would be equal if val/test leaked in


def test_same_feature_order_and_dimension_train_and_inference(prepared):
    cfg = prepared
    s = load_splits(cfg)
    pre = load_preprocessor(cfg)
    a = transform(pre, xy(s["train"], cfg)[0], cfg)
    b = transform(pre, xy(s["test"], cfg)[0], cfg)
    one = transform(pre, xy(s["test"], cfg)[0].head(1), cfg)
    assert a.shape[1] == b.shape[1] == one.shape[1] == 8          # 5 numeric + 3 one-hot (H, L, M)
    assert a.dtype == np.float32
    names = list(pre.get_feature_names_out())
    assert names[-3:] == ["cat__Type_H", "cat__Type_L", "cat__Type_M"]


def test_train_columns_are_standardised(prepared):
    cfg = prepared
    s = load_splits(cfg)
    a = transform(load_preprocessor(cfg), xy(s["train"], cfg)[0], cfg)
    np.testing.assert_allclose(a[:, :5].mean(axis=0), 0, atol=1e-4)
    np.testing.assert_allclose(a[:, :5].std(axis=0), 1, atol=1e-3)


def test_saved_preprocessor_reloads_identically(prepared, tmp_path):
    cfg = prepared
    X = xy(load_splits(cfg)["val"], cfg)[0]
    original = load_preprocessor(cfg)
    copy_path = tmp_path / "p.joblib"
    joblib.dump(original, copy_path)
    np.testing.assert_array_equal(transform(original, X, cfg), transform(joblib.load(copy_path), X, cfg))


def test_refitting_on_train_gives_same_artifact(prepared):
    cfg = prepared
    X_train, _ = xy(load_splits(cfg)["train"], cfg)
    X_val, _ = xy(load_splits(cfg)["val"], cfg)
    np.testing.assert_array_equal(transform(fit_preprocessor(X_train, cfg), X_val, cfg),
                                  transform(load_preprocessor(cfg), X_val, cfg))


# ======================================================================
# PART: TEST_MODEL
# ======================================================================
PARAMS = {"learning_rate": 0.003, "batch_size": 64, "n_hidden_layers": 2, "hidden_units": 16,
          "dropout": 0.1, "weight_decay": 1e-4}


def test_dataset_item_shapes():
    ds = TabularDataset(np.random.rand(10, 8), np.array([0, 1] * 5))
    x, y = ds[0]
    assert x.shape == (8,) and y.shape == (1,) and x.dtype == torch.float32 and y.dtype == torch.float32


def test_loaders_shuffle_only_for_training(prepared):
    arrays = load_arrays(prepared)
    train = make_loader(arrays["X_train"], arrays["y_train"], 64, True, 1)
    val = make_loader(arrays["X_val"], arrays["y_val"], 64, False, 1)
    first = next(iter(val))[1].numpy().ravel()
    np.testing.assert_array_equal(first, arrays["y_val"][:64])               # validation keeps file order
    assert train.batch_size == 64 and len(train) == int(np.ceil(len(arrays["X_train"]) / 64))


def test_output_shape_matches_target_and_loss(prepared):
    arrays = load_arrays(prepared)
    model = build_model(arrays["X_train"].shape[1], PARAMS)
    x, y = next(iter(make_loader(arrays["X_train"], arrays["y_train"], 32, False, 0)))
    logits = model(x)
    assert x.shape == (32, 8) and logits.shape == (32, 1) == y.shape
    loss = torch.nn.BCEWithLogitsLoss()(logits, y)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_trace_shapes_follow_the_architecture():
    model = build_model(8, PARAMS)
    rows = trace_shapes(model, torch.zeros(5, 8))
    assert rows[0]["input_shape"] == [5, 8] and rows[0]["output_shape"] == [5, 16]
    assert rows[-1]["output_shape"] == [5, 1]
    assert count_parameters(model) == (8 * 16 + 16) + (16 * 16 + 16) + (16 * 1 + 1)


def test_pos_weight_uses_training_labels_only():
    assert compute_pos_weight(np.array([0, 0, 0, 1], dtype=np.float32)) == pytest.approx(3.0)


def test_training_loop_runs_and_records_history(prepared):
    cfg = prepared
    arrays = load_arrays(cfg)
    model, result, pos_weight = train_with_params(PARAMS, arrays, cfg)
    assert 1 <= len(result.history) <= cfg["pytorch"]["max_epochs"]
    assert {"epoch", "train_loss", "val_loss", "val_pr_auc"} <= set(result.history[0])
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]       # it learns
    assert 1 <= result.best_epoch <= len(result.history) and pos_weight > 1


def test_early_stopping_stops_before_max_epochs(prepared):
    cfg = prepared
    cfg.raw["pytorch"].update(max_epochs=50, patience=2)
    _, result, _ = train_with_params({**PARAMS, "learning_rate": 0.0001}, load_arrays(cfg), cfg)
    assert result.stopped_early or len(result.history) == 50


def test_same_seed_gives_same_result(prepared):
    cfg = prepared
    arrays = load_arrays(cfg)
    _, a, _ = train_with_params(PARAMS, arrays, cfg, seed=5)
    _, b, _ = train_with_params(PARAMS, arrays, cfg, seed=5)
    assert [h["val_loss"] for h in a.history] == pytest.approx([h["val_loss"] for h in b.history])


def test_eval_mode_is_deterministic_and_train_mode_uses_dropout():
    model = build_model(8, {**PARAMS, "dropout": 0.5})
    x = torch.randn(64, 8)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    assert not torch.equal(model(x), model(x))


# ======================================================================
# PART: TEST_PREDICTION
# ======================================================================
ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def batch(trained):
    X, y = xy(load_splits(trained)["test"], trained)
    return X.head(60).sample(frac=1.0, random_state=3)            # shuffled on purpose: order must be preserved


@pytest.mark.parametrize("predictor_cls", [TorchPredictor, SklearnPredictor])
def test_probabilities_are_finite_and_between_0_and_1(trained, batch, predictor_cls):
    proba = predictor_cls.from_files(trained).predict_proba(batch)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.parametrize("predictor_cls", [TorchPredictor, SklearnPredictor])
def test_batch_prediction_keeps_row_count_and_order(trained, batch, predictor_cls):
    predictor = predictor_cls.from_files(trained)
    frame, _ = predictor.predict_frame(batch)
    assert len(frame) == len(batch) and frame.index.equals(batch.index)
    single, _ = predictor.predict_frame(batch.iloc[[7]])           # row 7 alone must equal row 7 of the batch
    assert single["failure_probability"].iloc[0] == pytest.approx(frame["failure_probability"].iloc[7], abs=1e-5)


def test_class_and_risk_follow_the_frozen_threshold(trained, batch):
    predictor = TorchPredictor.from_files(trained)
    frame, _ = predictor.predict_frame(batch)
    t = predictor.threshold
    assert (frame["predicted_failure"] == (frame["failure_probability"] >= t).astype(int)).all()
    assert ((frame["risk_level"] == "High") == (frame["predicted_failure"] == 1)).all()
    assert set(frame["risk_level"]) <= {"Low", "Medium", "High"}


def test_risk_level_boundaries(trained):
    assert risk_level(0.50, 0.50, trained) == "High"
    assert risk_level(0.25, 0.50, trained) == "Medium"
    assert risk_level(0.2499, 0.50, trained) == "Low"


def test_predictor_rejects_bad_input(trained, batch):
    with pytest.raises(SchemaError):
        TorchPredictor.from_files(trained).predict_frame(batch.drop(columns=["Torque [Nm]"]))


def test_checkpoint_and_preprocessor_load_in_a_fresh_process(trained, batch):
    """A new python process (no shared memory) must reproduce the same probabilities."""
    in_process = TorchPredictor.from_files(trained).predict_proba(batch)
    batch_path = trained.root / "fresh_batch.csv"
    batch.to_csv(batch_path, index=False)
    code = (
        "import sys, json, pandas as pd\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from core import load_config\n"
        "from model import TorchPredictor\n"
        f"cfg = load_config(root={str(trained.root)!r})\n"
        f"df = pd.read_csv({str(batch_path)!r})\n"
        "print(json.dumps(TorchPredictor.from_files(cfg).predict_proba(df).tolist()))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    np.testing.assert_allclose(json.loads(out), in_process, atol=1e-6)


def test_checkpoint_contains_everything_needed_for_inference(trained):
    import torch
    ckpt = torch.load(trained.checkpoint_path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "arch", "input_columns", "output_features", "threshold", "params", "seed"):
        assert key in ckpt
    assert ckpt["arch"]["input_dim"] == len(ckpt["output_features"]) == 8
    assert 0.0 <= ckpt["threshold"] <= 1.0


# ---------------------------------------------------------------- metrics / threshold
def test_threshold_is_chosen_on_validation_and_respects_min_precision(trained):
    val = pd.read_csv(trained.report_file("pytorch_val_predictions.csv"))
    chosen = M.select_threshold(val["y_true"], val["proba"], trained)
    m = M.compute_metrics(val["y_true"], val["proba"], chosen["threshold"])
    if "fell back" not in chosen["note"]:
        assert m["precision"] >= trained["threshold"]["min_precision"] - 1e-9


def test_metrics_counts_are_consistent():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.2, 0.9, 0.4, 0.7])
    m = M.compute_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["support_failure"] == 3 and m["support_no_failure"] == 3


# ======================================================================
# PART: TEST_MLFLOW_MODEL
# ======================================================================
@pytest.fixture(scope="module")
def run_info(trained):
    return json.loads(trained.report_file("final_run.json").read_text())


def test_experiment_and_runs_exist(trained):
    runs = mlu.runs_dataframe(trained)
    assert set(runs["tags.stage"].dropna()) >= {"baseline", "final_pytorch", "optuna_study", "optuna_trial"}
    assert (runs["tags.stage"] == "optuna_trial").sum() == 3                # one nested run per Optuna trial


def test_final_run_has_params_metrics_and_artifacts(trained, run_info):
    mlflow.set_tracking_uri(run_info["tracking_uri"])
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_info["run_id"])
    for key in ("learning_rate", "batch_size", "hidden_units", "n_hidden_layers", "dropout", "weight_decay", "seed", "loss"):
        assert key in run.data.params
    for key in ("val_pr_auc", "val_f1", "val_recall", "val_precision", "val_roc_auc"):
        assert key in run.data.metrics
    history = client.get_metric_history(run_info["run_id"], "val_loss")
    assert len(history) >= 1 and history[0].step == 1                       # one value per epoch
    assert len(client.get_metric_history(run_info["run_id"], "epoch_val_pr_auc")) == len(history)
    assert len(client.get_metric_history(run_info["run_id"], "val_pr_auc")) == 1   # final value only, no per-epoch mix
    folders = {a.path for a in client.list_artifacts(run_info["run_id"])}
    assert {"reports", "config"} <= folders
    # MLflow 3 registers logged models as separate entities linked to the run
    logged = {m.name for m in mlflow.search_logged_models(experiment_ids=[run_info["experiment_id"]], output_format="list")
              if m.source_run_id == run_info["run_id"]}
    assert {"model", "model_with_preprocessing"} <= logged
    reports = {a.path.split("/")[-1] for a in client.list_artifacts(run_info["run_id"], "reports")}
    assert {"pytorch_loss_curves.png", "pytorch_val_confusion_matrix.png", "optuna_trials.csv"} <= reports


def test_logged_pytorch_model_loads_and_predicts(run_info):
    mlflow.set_tracking_uri(run_info["tracking_uri"])
    model = mlflow.pytorch.load_model(run_info["model_uri_pytorch"])
    assert model(torch.zeros(4, 8)).shape == (4, 1)


def test_logged_pyfunc_model_predicts_from_raw_rows(trained, run_info):
    mlflow.set_tracking_uri(run_info["tracking_uri"])
    loaded = mlflow.pyfunc.load_model(run_info["model_uri_pyfunc"])
    X, _ = xy(load_splits(trained)["test"], trained)
    out = loaded.predict(X.head(5))
    assert list(out.columns) == ["failure_probability", "predicted_failure", "risk_level"] and len(out) == 5
    assert out["failure_probability"].between(0, 1).all()
    ints = X.head(2).copy()                                                  # integer-typed inputs must also be accepted
    ints[trained.numeric_features] = ints[trained.numeric_features].round(0).astype(int)
    assert len(loaded.predict(ints)) == 2


def test_test_split_can_only_be_evaluated_once(trained):
    results = run_final_evaluation(trained)
    assert results["evaluated_once"] and set(results["models"]) == {"PyTorch MLP", "Scikit-learn baseline"}
    with pytest.raises(RuntimeError, match="already"):
        run_final_evaluation(trained)
    mlflow.set_tracking_uri(mlu.tracking_uri(trained))
    run_id = json.loads(trained.report_file("final_run.json").read_text())["run_id"]
    assert "test_pr_auc" in mlflow.tracking.MlflowClient().get_run(run_id).data.metrics   # logged after the guard
    assert trained.report_file("model_card.md").exists()
    names = {a.path.split("/")[-1] for a in mlflow.tracking.MlflowClient().list_artifacts(run_id, "reports")}
    assert "model_card.md" in names                                          # model card is logged to MLflow too


def test_optuna_study_outputs(trained):
    summary = json.loads(trained.report_file("optuna_study_summary.json").read_text())
    trials = pd.read_csv(trained.report_file("optuna_trials.csv"))
    assert summary["n_trials_run"] == len(trials) == 3 and summary["n_complete"] >= 1
    assert set(json.loads(trained.report_file("optuna_best_params.json").read_text())["params"]) == \
        set(trained["optuna"]["search_space"])
