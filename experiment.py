"""experiment.py"""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema
import argparse
import json
import time
import mlflow
import optuna
from core import Config
from core import load_config
from data import load_arrays
from model import train_with_params
import core as mlu
import platform
from datetime import datetime, timezone
import numpy as np
import torch
from core import PROJECT_ROOT
from model import make_loader
from model import architecture
from model import build_model
from model import count_parameters
from model import trace_shapes
from model import predict_proba_array
from model import set_seed
import core as M


# ======================================================================
# PART: PYFUNC_WRAPPER
# ======================================================================
# Only the OUTPUT is declared. MLflow's strict input check refuses int64 -> float64 (CSV files give integer
# rpm / tool-wear columns), so input types are validated by src.data.validation inside the model instead,
# which also gives clearer error messages. The input_example logged with the model documents the columns.
OUTPUT_SIGNATURE = ModelSignature(outputs=Schema([ColSpec("double", "failure_probability"),
                                                  ColSpec("long", "predicted_failure"), ColSpec("string", "risk_level")]))


class FailureRiskModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import joblib
        import torch

        from core import load_config
        from model import TorchPredictor

        cfg = load_config(config_file=context.artifacts["config"])
        checkpoint = torch.load(context.artifacts["checkpoint"], map_location="cpu", weights_only=True)
        self.predictor = TorchPredictor(checkpoint, joblib.load(context.artifacts["preprocessor"]), cfg)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        frame, _ = self.predictor.predict_frame(model_input)
        return frame[["failure_probability", "predicted_failure", "risk_level"]].reset_index(drop=True)


# ======================================================================
# PART: OPTUNA_TUNE
# ======================================================================
STUDY_NAME = "pytorch_failure_model"


def suggest_params(trial: optuna.Trial, space: dict) -> dict:
    """Translate the YAML search space into Optuna ``suggest_*`` calls."""
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False),
                                               step=spec.get("step"))
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"unknown search-space type {kind} for {name}")
    return params


def make_objective(cfg: Config, arrays: dict):
    space = cfg["optuna"]["search_space"]

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, space)
        pruned = False
        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True) as run:
            mlflow.set_tag("stage", "optuna_trial")
            mlflow.log_params(params)
            mlflow.log_param("trial_number", trial.number)

            def on_epoch(epoch, record):
                trial.report(record["val_pr_auc"] if record["val_pr_auc"] == record["val_pr_auc"] else 0.0, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            try:
                _, result, _ = train_with_params(params, arrays, cfg, on_epoch=on_epoch)
            except optuna.TrialPruned:
                pruned = True
                mlflow.set_tag("optuna_state", "PRUNED")
            else:
                mlu.log_history(result.history, ["train_loss", "val_loss", "val_pr_auc"], run.info.run_id)
                mlflow.log_metrics({"best_val_pr_auc": result.best_score, "best_epoch": result.best_epoch,
                                    "epochs_run": len(result.history)})
                mlflow.set_tag("optuna_state", "COMPLETE")
        if pruned:
            raise optuna.TrialPruned()
        return float(result.best_score)

    return objective


def run_tuning(cfg: Config, n_trials: int | None = None) -> dict:
    cfg.make_dirs()
    n_trials = n_trials or cfg["optuna"]["n_trials"]
    arrays = load_arrays(cfg)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{cfg.path('optuna_db').resolve().as_posix()}"
    try:                                               # a fresh study every run => reproducible and no mixed trials
        optuna.delete_study(study_name=STUDY_NAME, storage=storage)
    except KeyError:
        pass
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=8)
    study = optuna.create_study(study_name=STUDY_NAME, storage=storage, direction="maximize",
                                sampler=sampler, pruner=pruner)

    mlu.setup_mlflow(cfg)
    start = time.time()
    with mlflow.start_run(run_name="optuna_study") as parent:
        mlflow.set_tags({"stage": "optuna_study", "framework": "pytorch+optuna"})
        mlflow.log_params({"n_trials_requested": n_trials, "objective": cfg["optuna"]["objective"],
                           "sampler": "TPE", "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=8)",
                           "seed": cfg.seed, "max_epochs": cfg["pytorch"]["max_epochs"],
                           "patience": cfg["pytorch"]["patience"]})
        mlflow.log_dict(cfg["optuna"]["search_space"], "search_space.json")
        study.optimize(make_objective(cfg, arrays), n_trials=n_trials, show_progress_bar=False)

        trials = study.trials_dataframe()
        trials.to_csv(cfg.report_file("optuna_trials.csv"), index=False)
        states = trials["state"].value_counts().to_dict()
        n_complete = int(states.get("COMPLETE", 0))
        if n_complete == 0:
            raise RuntimeError("Every Optuna trial was pruned or failed; check the data and search space.")
        best = study.best_trial
        try:
            importance = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception:                                  # needs several completed trials
            importance = {}
        summary = {"study_name": STUDY_NAME, "n_trials_requested": n_trials, "n_trials_run": len(study.trials),
                   "n_complete": n_complete, "n_pruned": int(states.get("PRUNED", 0)),
                   "n_failed": int(states.get("FAIL", 0)), "objective": cfg["optuna"]["objective"],
                   "best_trial_number": best.number, "best_value": float(best.value),
                   "best_params": best.params, "param_importance": importance,
                   "sampler": "TPE (seed %d)" % cfg.seed, "pruner": "MedianPruner",
                   "seconds": round(time.time() - start, 1)}
        mlu.write_json(cfg.report_file("optuna_study_summary.json"), summary)
        mlu.write_json(cfg.report_file("optuna_best_params.json"), {"params": best.params, "val_pr_auc": float(best.value),
                                                                     "trial_number": best.number})
        mlu.write_json(cfg.report_file("optuna_search_space.json"), cfg["optuna"]["search_space"])
        mlflow.log_metrics({"best_val_pr_auc": float(best.value), "n_complete": n_complete,
                            "n_pruned": summary["n_pruned"], "n_trials_run": len(study.trials)})
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlu.log_files([cfg.report_file("optuna_trials.csv"), cfg.report_file("optuna_study_summary.json"),
                       cfg.report_file("optuna_best_params.json")])
        summary["mlflow_run_id"] = parent.info.run_id
    return summary


# ======================================================================
# PART: FINAL_TRAINING
# ======================================================================
MODEL_LABEL = "PyTorch MLP"


def load_params(cfg: Config) -> tuple[dict, str]:
    best = cfg.report_file("optuna_best_params.json")
    if best.exists():
        return json.loads(best.read_text())["params"], "optuna_best_trial"
    return dict(cfg["pytorch"]["default_params"]), "config_defaults (Optuna stage not run)"


def batch_trace(model, arrays, params, cfg, pos_weight) -> dict:
    """One real training batch: shapes through every layer + the loss value (viva question 1)."""
    loader = make_loader(arrays["X_train"], arrays["y_train"], int(params["batch_size"]), True, cfg.seed)
    x, y = next(iter(loader))
    model.eval()
    device = next(model.parameters()).device
    x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))(logits, y)
    return {"batch_size": int(x.shape[0]), "input_shape": list(x.shape), "target_shape": list(y.shape),
            "logits_shape": list(logits.shape), "loss_value": float(loss.item()),
            "loss_function": f"BCEWithLogitsLoss(pos_weight={pos_weight:.3f})",
            "layers": trace_shapes(model, x), "n_parameters": count_parameters(model),
            "note": "Shapes are [batch, features]. Dropout is inactive in eval mode so the trace is deterministic."}


def run_final_training(cfg: Config) -> dict:
    cfg.make_dirs()
    arrays = load_arrays(cfg)
    params, params_source = load_params(cfg)
    model, fit_result, pos_weight = train_with_params(params, arrays, cfg)

    # ---- validation predictions + frozen threshold ------------------------------
    proba_val = predict_proba_array(model, arrays["X_val"])
    thr = M.select_threshold(arrays["y_val"], proba_val, cfg)
    val_metrics = M.compute_metrics(arrays["y_val"], proba_val, thr["threshold"])
    overfit = M.analyse_overfitting(fit_result.history, fit_result.best_epoch)

    # ---- checkpoint (portable: weights + architecture + threshold + feature order) ------
    input_dim = arrays["X_train"].shape[1]
    checkpoint = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "arch": architecture(input_dim, params),
        "params": {k: (float(v) if isinstance(v, float) else int(v)) for k, v in params.items()},
        "input_columns": cfg.feature_columns,
        "output_features": [str(n) for n in arrays["preprocessor"].get_feature_names_out()],
        "threshold": float(thr["threshold"]),
        "threshold_info": {k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in thr.items()},
        "seed": cfg.seed, "best_epoch": int(fit_result.best_epoch),
        "pos_weight": float(pos_weight),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": str(torch.__version__),
    }
    torch.save(checkpoint, cfg.checkpoint_path)

    # ---- reports + figures -----------------------------------------------------------
    history_df = pd.DataFrame(fit_result.history).drop(columns=["monitor_name"])
    history_df.to_csv(cfg.report_file("pytorch_history.csv"), index=False)
    pd.DataFrame({"row_id": arrays["raw_val"]["row_id"], "y_true": arrays["y_val"].astype(int), "proba": proba_val}) \
        .to_csv(cfg.report_file("pytorch_val_predictions.csv"), index=False)
    trace = batch_trace(model, arrays, params, cfg, pos_weight)
    mlu.write_json(cfg.report_file("batch_trace.json"), trace)

    fig = cfg.figures_dir
    loss_png = M.plot_loss_curves(fit_result.history, fig / "pytorch_loss_curves.png",
                                  fit_result.best_epoch, overfit["min_val_loss_epoch"])
    cm_png = M.plot_confusion_matrix(arrays["y_val"], proba_val, thr["threshold"],
                                     fig / "pytorch_val_confusion_matrix.png", f"{MODEL_LABEL}: validation")
    thr_png = M.plot_threshold_tradeoff(arrays["y_val"], proba_val, thr["threshold"], fig / "pytorch_threshold_tradeoff.png")
    M.plot_roc_pr({MODEL_LABEL: (arrays["y_val"], proba_val)}, fig / "pytorch_val_roc.png",
                  fig / "pytorch_val_pr.png", "(validation)")
    report_txt = M.text_report(arrays["y_val"], proba_val, thr["threshold"])
    cfg.report_file("pytorch_val_classification_report.txt").write_text(report_txt, encoding="utf-8")

    summary = {
        "label": MODEL_LABEL, "params_source": params_source, "params": checkpoint["params"],
        "architecture": checkpoint["arch"], "n_parameters": trace["n_parameters"], "pos_weight": pos_weight,
        "best_epoch": fit_result.best_epoch, "epochs_run": len(fit_result.history),
        "stopped_early": fit_result.stopped_early, "training_seconds": round(fit_result.seconds, 1),
        "threshold": thr, "validation_metrics": val_metrics, "overfitting": overfit,
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
    }

    # ---- MLflow --------------------------------------------------------------------------
    mlu.setup_mlflow(cfg)
    with mlflow.start_run(run_name="pytorch_final") as run:
        mlflow.set_tags({"stage": "final_pytorch", "framework": "pytorch", "model_label": MODEL_LABEL,
                         "params_source": params_source})
        mlflow.log_params({**params, "optimizer": "AdamW", "loss": "BCEWithLogitsLoss", "pos_weight": round(pos_weight, 4),
                           "max_epochs": cfg["pytorch"]["max_epochs"], "patience": cfg["pytorch"]["patience"],
                           "monitor": cfg["pytorch"]["monitor"], "seed": cfg.seed, "input_dim": input_dim,
                           "hidden_units_list": str(checkpoint["arch"]["hidden_units"]),
                           "n_parameters": trace["n_parameters"], "split": json.dumps(cfg["data"]["split"]),
                           "features": ",".join(cfg.feature_columns), "threshold_objective": thr["objective"]})
        # per-epoch curves: loss keeps its name, the per-epoch PR-AUC/ROC-AUC get an "epoch_" prefix so that
        # "val_pr_auc" means ONE thing: the value of the best checkpoint at the end of training
        mlu.log_history(fit_result.history, ["train_loss", "val_loss"])
        mlu.log_history(fit_result.history, ["val_pr_auc", "val_roc_auc"], prefix="epoch_")
        mlflow.log_metrics(mlu.metrics_for_mlflow(val_metrics, "val_"))
        mlflow.log_metrics({"val_threshold": thr["threshold"], "best_epoch": fit_result.best_epoch,
                            "epochs_run": len(fit_result.history), "val_loss_min": min(h["val_loss"] for h in fit_result.history),
                            "val_loss_min_epoch": overfit["min_val_loss_epoch"]})
        mlu.log_files([loss_png, cm_png, thr_png, fig / "pytorch_val_roc.png", fig / "pytorch_val_pr.png",
                       cfg.report_file("pytorch_val_classification_report.txt"), cfg.report_file("pytorch_history.csv"),
                       cfg.report_file("batch_trace.json"), cfg.report_file("optuna_trials.csv"),
                       cfg.report_file("optuna_study_summary.json"), cfg.report_file("optuna_search_space.json"),
                       cfg.report_file("optuna_best_params.json")], artifact_path="reports")
        mlu.log_files([cfg.config_file, cfg.feature_names_path], artifact_path="config")
        mlflow.log_dict(overfit, "reports/overfitting_analysis.json")

        # (a) the plain PyTorch model (expects preprocessed tensors) ...
        example = arrays["X_train"][:3]
        mlu.log_model_compat(mlflow.pytorch.log_model, model.cpu().eval(), "model", input_example=example)
        # (b) ... and a pyfunc bundle that accepts RAW rows (preprocessing + network + threshold)
        raw_example = arrays["raw_train"][cfg.feature_columns].head(3).copy()
        # all numeric inputs declared as float (double) so callers may pass 1500 or 1500.0 without a schema error
        raw_example[cfg.numeric_features] = raw_example[cfg.numeric_features].astype(float)
        mlu.log_model_compat(
            mlflow.pyfunc.log_model, None, "model_with_preprocessing",
            python_model=FailureRiskModel(),
            artifacts={"checkpoint": str(cfg.checkpoint_path), "preprocessor": str(cfg.preprocessor_path),
                       "config": str(cfg.config_file)},
            code_paths=[str(PROJECT_ROOT / f) for f in ("core.py", "data.py", "model.py", "experiment.py")], input_example=raw_example, signature=OUTPUT_SIGNATURE,
            pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", "scikit-learn", "pandas", "numpy",
                              "joblib", "pyyaml", f"mlflow=={mlflow.__version__}"])
        run_info = {"run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
                    "tracking_uri": mlu.tracking_uri(cfg),
                    "model_uri_pytorch": f"runs:/{run.info.run_id}/model",
                    "model_uri_pyfunc": f"runs:/{run.info.run_id}/model_with_preprocessing",
                    "created_utc": checkpoint["created_utc"]}
    summary["mlflow"] = run_info
    mlu.write_json(cfg.report_file("pytorch_summary.json"), summary)
    mlu.write_json(cfg.report_file("final_run.json"), run_info)
    return summary
