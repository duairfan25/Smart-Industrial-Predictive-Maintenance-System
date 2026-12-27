"""evaluate.py"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
import mlflow
import pandas as pd
from model import SklearnPredictor
from core import Config
from core import load_config
from data import load_splits
from data import xy
from model import TorchPredictor
import core as M
import core as mlu
from core import read_json


# ======================================================================
# PART: FINAL_EVALUATION
# ======================================================================
TORCH, SKL = "PyTorch MLP", "Scikit-learn baseline"


def interpret(torch_m: dict, skl_m: dict, torch_ci: dict, skl_ci: dict) -> str:
    """Neutral, number-driven sentence: it never claims superiority unless the intervals separate."""
    def overlap(a, b):
        return not (a[1] < b[0] or b[1] < a[0])

    lines = [f"Test PR-AUC: {TORCH} {torch_m['pr_auc']:.3f} vs {SKL} {skl_m['pr_auc']:.3f}.",
             f"Test F1 at the frozen thresholds: {torch_m['f1']:.3f} vs {skl_m['f1']:.3f}; "
             f"recall {torch_m['recall']:.3f} vs {skl_m['recall']:.3f}; precision {torch_m['precision']:.3f} vs {skl_m['precision']:.3f}."]
    if overlap(torch_ci["pr_auc"], skl_ci["pr_auc"]):
        lines.append("The 95% bootstrap intervals of the two PR-AUC values overlap, so this test set does not show "
                     "that either model is better. The test set contains only "
                     f"{torch_m['support_failure']} failures, so differences of a few points are within sampling noise.")
    else:
        better = TORCH if torch_m["pr_auc"] > skl_m["pr_auc"] else SKL
        lines.append(f"The PR-AUC intervals do not overlap; {better} ranks failures better on this single split. "
                     "This is one split of a simulated dataset, not proof of general superiority.")
    return " ".join(lines)


def run_final_evaluation(cfg: Config, force: bool = False) -> dict:
    results_file = cfg.report_file("test_results.json")
    if results_file.exists() and not force:
        raise RuntimeError(f"{results_file.name} already exists: the test set was already evaluated. "
                           "Evaluating it again would turn it into a tuning set. Use --force-test (run_pipeline.py) or --force (this module) only after retraining "
                           "everything from scratch.")
    splits = load_splits(cfg)
    X_test, y_test = xy(splits["test"], cfg)
    torch_pred, skl_pred = TorchPredictor.from_files(cfg), SklearnPredictor.from_files(cfg)

    p_torch, p_skl = torch_pred.predict_proba(X_test), skl_pred.predict_proba(X_test)
    t_torch, t_skl = torch_pred.threshold, skl_pred.threshold
    m_torch, m_skl = M.compute_metrics(y_test, p_torch, t_torch), M.compute_metrics(y_test, p_skl, t_skl)
    ci_torch = M.bootstrap_ci(y_test, p_torch, t_torch, seed=cfg.seed)
    ci_skl = M.bootstrap_ci(y_test, p_skl, t_skl, seed=cfg.seed)

    fig = cfg.figures_dir
    cm_t = M.plot_confusion_matrix(y_test, p_torch, t_torch, fig / "test_pytorch_confusion_matrix.png", f"{TORCH}: test")
    cm_s = M.plot_confusion_matrix(y_test, p_skl, t_skl, fig / "test_sklearn_confusion_matrix.png", f"{SKL}: test")
    M.plot_roc_pr({TORCH: (y_test, p_torch), SKL: (y_test, p_skl)}, fig / "test_roc_comparison.png",
                  fig / "test_pr_comparison.png", "(test)")
    pd.DataFrame({"row_id": splits["test"]["row_id"], "y_true": y_test.values,
                  "proba_pytorch": p_torch, "proba_sklearn": p_skl}).to_csv(cfg.report_file("test_predictions.csv"), index=False)
    reports = {TORCH: M.text_report(y_test, p_torch, t_torch), SKL: M.text_report(y_test, p_skl, t_skl)}
    report_txt = "\n\n".join(f"=== {name} (test) ===\n{text}" for name, text in reports.items())
    cfg.report_file("test_classification_reports.txt").write_text(report_txt, encoding="utf-8")

    comparison = pd.DataFrame([{"model": TORCH, **{k: m_torch[k] for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "threshold")}},
                               {"model": SKL, **{k: m_skl[k] for k in ("precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "threshold")}}]).round(4)
    comparison.to_csv(cfg.report_file("test_comparison.csv"), index=False)

    results = {"evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "split_sizes": {k: int(len(v)) for k, v in splits.items()}, "evaluated_once": True,
               "thresholds_frozen_on": "validation split",
               "models": {TORCH: {"metrics": m_torch, "bootstrap_95ci": ci_torch}, SKL: {"metrics": m_skl, "bootstrap_95ci": ci_skl}},
               "interpretation": interpret(m_torch, m_skl, ci_torch, ci_skl)}
    mlu.write_json(results_file, results)

    # ---- log the test numbers to the SAME MLflow runs that produced the models ----------
    mlu.setup_mlflow(cfg)
    for run_file, metrics, ci, files in (
            ("final_run.json", m_torch, ci_torch, [cm_t, fig / "test_roc_comparison.png", fig / "test_pr_comparison.png"]),
            (None, m_skl, ci_skl, [cm_s])):
        run_id = (mlu.read_json(cfg.report_file(run_file)) or {}).get("run_id") if run_file else \
            (mlu.read_json(cfg.report_file("baseline_summary.json")) or {}).get("mlflow_run_id")
        if not run_id:
            continue
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(mlu.metrics_for_mlflow(metrics, "test_"))
            mlflow.log_dict(ci, "reports/test_bootstrap_95ci.json")
            mlflow.log_text(report_txt, "reports/test_classification_reports.txt")
            mlu.log_files(files + [cfg.report_file("test_comparison.csv")], artifact_path="reports/test")

    pass
    write_model_card(cfg)
    run_id = (mlu.read_json(cfg.report_file("final_run.json")) or {}).get("run_id")
    if run_id:                                         # the model card is also kept next to the logged model
        with mlflow.start_run(run_id=run_id):
            mlflow.log_artifact(str(cfg.report_file("model_card.md")), artifact_path="reports")
    return results


# ======================================================================
# PART: REPORT
# ======================================================================
def _table(rows: list[dict], cols: list[str], digits: int = 3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(f"{r[c]:.{digits}f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    return head + body


def write_model_card(cfg: Config) -> str:
    rj = lambda n: read_json(cfg.report_file(n)) or {}
    profile, split, torch_s = rj("data_profile.json"), rj("split_summary.json"), rj("pytorch_summary.json")
    base, study, test = rj("baseline_summary.json"), rj("optuna_study_summary.json"), rj("test_results.json")

    lines = [f"# Model card: {cfg['project']['name']}", "",
             "> Generated automatically from the experiment files; no number in this file was typed by hand.", "",
             "## Intended use",
             "Educational benchmark: estimate whether a milling-machine record is a *machine failure* from six "
             "process measurements. The data are **synthetic** (AI4I 2020). This is not a production safety system.", "",
             "## Data",
             f"- Source file: `{profile.get('source_file', '?')}` ({profile.get('rows', '?')} rows, SHA-256 `{str(profile.get('sha256', '?'))[:16]}...`)",
             f"- Inputs: {', '.join(cfg.feature_columns)}",
             f"- Excluded identifiers: {profile.get('excluded_identifier_columns')}; excluded failure-cause columns "
             f"(target leakage): {profile.get('excluded_leakage_columns')}",
             f"- Split (stratified, seed {split.get('seed')}): sizes {split.get('sizes')}, failures {split.get('positives')}", ""]
    if torch_s:
        arch = torch_s["architecture"]
        lines += ["## PyTorch model", f"- Architecture: input {arch['input_dim']} -> hidden {arch['hidden_units']} (ReLU, dropout {arch['dropout']}) -> 1 logit; "
                  f"{torch_s['n_parameters']} trainable parameters",
                  f"- Loss: BCEWithLogitsLoss, pos_weight {torch_s['pos_weight']:.2f} (from training labels); optimizer AdamW",
                  f"- Hyper-parameters ({torch_s['params_source']}): `{torch_s['params']}`",
                  f"- Trained {torch_s['epochs_run']} epochs, best checkpoint epoch {torch_s['best_epoch']}, "
                  f"early stopping {'triggered' if torch_s['stopped_early'] else 'not triggered'}",
                  f"- Frozen threshold {torch_s['threshold']['threshold']:.4f} ({torch_s['threshold']['note']})",
                  f"- Overfitting: {torch_s['overfitting']['summary']}", ""]
    if study:
        lines += ["## Optuna", f"- Trials run: {study['n_trials_run']} (complete {study['n_complete']}, pruned {study['n_pruned']}); "
                  f"objective `{study['objective']}`; best trial #{study['best_trial_number']} value {study['best_value']:.4f}", ""]
    if base:
        lines += ["## Scikit-learn baseline", f"- Selected `{base['model_name']}` by validation PR-AUC; threshold {base['threshold']['threshold']:.4f}", ""]
    for title, key in (("Validation metrics (used for selection)", "validation_metrics"),):
        rows = []
        if torch_s:
            rows.append({"model": "PyTorch MLP", **torch_s[key]})
        if base:
            rows.append({"model": "Scikit-learn baseline", **base[key]})
        if rows:
            lines += [f"## {title}", _table(rows, ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "support_failure"]), ""]
    if test:
        rows = [{"model": n, **v["metrics"]} for n, v in test["models"].items()]
        lines += ["## Held-out test metrics (evaluated once)",
                  _table(rows, ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "tp", "fp", "fn", "tn"]),
                  "Bootstrap 95% intervals (test):", ""]
        for n, v in test["models"].items():
            ci = v["bootstrap_95ci"]
            lines.append(f"- {n}: PR-AUC {ci['pr_auc'][0]:.3f}-{ci['pr_auc'][1]:.3f}, F1 {ci['f1'][0]:.3f}-{ci['f1'][1]:.3f}, "
                         f"recall {ci['recall'][0]:.3f}-{ci['recall'][1]:.3f}")
        lines += ["", f"**Interpretation.** {test['interpretation']}", ""]
    lines += ["## Limitations",
              "- Simulated benchmark data, not live factory telemetry; real deployments face domain shift.",
              "- Class imbalance: the number of failures in validation/test is small, so metrics are noisy.",
              "- A single train/validation/test split; no claim of production readiness.",
              "- No real-time sensor integration is implemented."]
    text = "\n".join(lines) + "\n"
    cfg.report_file("model_card.md").write_text(text, encoding="utf-8")
    return text


def write_viva_sheet(cfg: Config) -> str:
    rj = lambda n: read_json(cfg.report_file(n)) or {}
    trace, torch_s, study = rj("batch_trace.json"), rj("pytorch_summary.json"), rj("optuna_study_summary.json")
    test, run = rj("test_results.json"), rj("final_run.json")
    out = ["# Viva cheat-sheet (generated from YOUR actual run)", ""]
    if trace:
        out += ["## 1. One batch through the network", f"- Input batch: `{trace['input_shape']}`; target: `{trace['target_shape']}`; "
                f"logits: `{trace['logits_shape']}`; loss = {trace['loss_value']:.4f} (`{trace['loss_function']}`)", ""]
        out += ["| step | layer | input shape | output shape |", "|---|---|---|---|"]
        out += [f"| {r['step']} | {r['layer']} | {r['input_shape']} | {r['output_shape']} |" for r in trace["layers"]]
        out.append("")
    if study:
        out += ["## 4. Optuna", f"- Trials run: **{study['n_trials_run']}** (complete {study['n_complete']}, pruned {study['n_pruned']})",
                f"- Best trial: #{study['best_trial_number']}, validation PR-AUC {study['best_value']:.4f}", f"- Best parameters: `{study['best_params']}`",
                "- Search space: see `config.yaml` -> optuna.search_space (also `artifacts/reports/optuna_search_space.json`)", ""]
    if run:
        out += ["## 5-7. MLflow", f"- Experiment: `{cfg['project']['experiment_name']}`", f"- Final run id: `{run['run_id']}`",
                f"- Model URIs: `{run['model_uri_pytorch']}` and `{run['model_uri_pyfunc']}`",
                f"- Backend store: `{cfg['paths']['mlflow_db']}`; artifact store: `{cfg['paths']['mlflow_artifacts']}/`",
                "- Open the UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`", ""]
    if torch_s:
        o = torch_s["overfitting"]
        out += ["## 8. Overfitting", f"- {o['summary']}", f"- Lowest validation loss at epoch {o['min_val_loss_epoch']}; best checkpoint epoch {o['best_checkpoint_epoch']}; epochs run {o['epochs_run']}", ""]
    if test:
        out += ["## Results (held-out test)"]
        for n, v in test["models"].items():
            m = v["metrics"]
            out.append(f"- {n}: precision {m['precision']:.3f}, recall {m['recall']:.3f}, F1 {m['f1']:.3f}, PR-AUC {m['pr_auc']:.3f}, "
                       f"ROC-AUC {m['roc_auc']:.3f} (TP {m['tp']}, FP {m['fp']}, FN {m['fn']}, TN {m['tn']})")
        out += ["", test["interpretation"], ""]
    text = "\n".join(out) + "\n"
    cfg.report_file("VIVA_CHEATSHEET.md").write_text(text, encoding="utf-8")
    return text


def redraw_figures(cfg: Config) -> list[str]:
    """Re-draw every figure from the saved result files (no retraining, the test split is not evaluated again)."""
    import pandas as pd

    from data import run_eda
    import core as M

    TORCH, SKL = "PyTorch MLP", "Scikit-learn baseline"
    done = []
    fig = cfg.figures_dir
    if cfg.processed_dir.joinpath("train.csv").exists():
        run_eda(cfg)
        done.append("EDA figures")
    torch_s, base_s = read_json(cfg.report_file("pytorch_summary.json")), read_json(cfg.report_file("baseline_summary.json"))
    if torch_s:
        hist = pd.read_csv(cfg.report_file("pytorch_history.csv")).to_dict("records")
        o, thr = torch_s["overfitting"], torch_s["threshold"]["threshold"]
        M.plot_loss_curves(hist, fig / "pytorch_loss_curves.png", torch_s["best_epoch"], o["min_val_loss_epoch"])
        val = pd.read_csv(cfg.report_file("pytorch_val_predictions.csv"))
        M.plot_confusion_matrix(val["y_true"], val["proba"], thr, fig / "pytorch_val_confusion_matrix.png", f"{TORCH}: validation")
        M.plot_threshold_tradeoff(val["y_true"], val["proba"], thr, fig / "pytorch_threshold_tradeoff.png")
        M.plot_roc_pr({TORCH: (val["y_true"], val["proba"])}, fig / "pytorch_val_roc.png", fig / "pytorch_val_pr.png", "(validation)")
        done.append("PyTorch validation figures")
    if base_s:
        val = pd.read_csv(cfg.report_file("baseline_val_predictions.csv"))
        M.plot_confusion_matrix(val["y_true"], val["proba"], base_s["threshold"]["threshold"],
                                fig / "baseline_val_confusion_matrix.png", f"{SKL}: validation")
        done.append("baseline validation figure")
    test = cfg.report_file("test_predictions.csv")
    if test.exists() and torch_s and base_s:           # figures only; nothing is re-evaluated or logged
        t = pd.read_csv(test)
        tt, ts = torch_s["threshold"]["threshold"], base_s["threshold"]["threshold"]
        M.plot_confusion_matrix(t["y_true"], t["proba_pytorch"], tt, fig / "test_pytorch_confusion_matrix.png", f"{TORCH}: test")
        M.plot_confusion_matrix(t["y_true"], t["proba_sklearn"], ts, fig / "test_sklearn_confusion_matrix.png", f"{SKL}: test")
        M.plot_roc_pr({TORCH: (t["y_true"], t["proba_pytorch"]), SKL: (t["y_true"], t["proba_sklearn"])},
                      fig / "test_roc_comparison.png", fig / "test_pr_comparison.png", "(test)")
        done.append("test figures (from saved predictions)")
    return done
