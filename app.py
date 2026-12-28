"""app.py"""
from __future__ import annotations

import textwrap
from pathlib import Path
import mlflow
import pandas as pd
import streamlit as st
import core as T
from model import SklearnPredictor
from core import load_config
from data import SchemaError
from data import training_ranges_warnings
from model import TorchPredictor
import core as mlu


# ======================================================================
# PART: APP
# ======================================================================
NAME = "Smart Industrial Predictive Maintenance System"
TAGLINE = "Using PyTorch, Neural Networks, Optuna and MLflow"
QUOTE = ("An ounce of prevention is worth a pound of cure.", "Benjamin Franklin")
ASSETS = Path(__file__).resolve().parent / "assets"

st.set_page_config(page_title=NAME, page_icon="⚙️", layout="wide")
CFG = load_config()
TORCH, SKL = "PyTorch MLP", "Scikit-learn baseline"
PAGES = ["Executive Overview", "Machine Risk Assessment", "Batch CSV Scoring", "Model Performance",
         "Experiment Lab", "Data Quality"]          # order matches the icons in assets/style.css

ICONS = {
    "db": "<ellipse cx='12' cy='6' rx='8' ry='3'/><path d='M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3'/>",
    "alert": "<path d='M12 3l9 16H3z'/><path d='M12 10v4M12 17v.5'/>",
    "split": "<path d='M4 6h16M4 12h10M4 18h6'/>",
    "sliders": "<path d='M4 7h10M18 7h2M4 17h2M10 17h10'/><circle cx='16' cy='7' r='2'/><circle cx='8' cy='17' r='2'/>",
    "chip": "<rect x='6' y='6' width='12' height='12' rx='2'/><path d='M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4'/>",
    "tree": "<path d='M12 3v6M12 9l-6 6M12 9l6 6M6 15v5M18 15v5'/>",
    "flask": "<path d='M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3'/>",
    "gear": "<circle cx='12' cy='12' r='3'/><path d='M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1'/>",
    "check": "<path d='M5 12l5 5 9-10'/>",
}


def svg(name: str) -> str:
    return f"<svg viewBox='0 0 24 24'>{ICONS[name]}</svg>"


def html(markup: str) -> None:
    st.markdown("\n".join(line.strip() for line in textwrap.dedent(markup).splitlines()), unsafe_allow_html=True)


html(f"<style>{T.css_variables()}</style>")
st.markdown(f"<style>{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", icon: str = "db") -> str:
    return (f'<div class="kpi" title="{label}"><div class="ic">{svg(icon)}</div>'
            f'<div><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div></div>')


def hero(title: str, subtitle: str, chips: list[str] | None = None, small: bool = False) -> None:
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in (chips or []))
    html(f'<div class="hero{" small" if small else ""}"><h1>{title}</h1><p class="desc">{subtitle}</p>'
         f'{f"<div class=chips>{chip_html}</div>" if chips else ""}</div>')


def footer() -> None:
    html(f'<div class="footer">{NAME} · {TAGLINE} · Benchmark data (AI4I 2020), not live sensors.</div>')


# ------------------------------------------------------------------------- data access
def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def read_json(path: str, mtime: float):
    return mlu.read_json(Path(path))


@st.cache_data(show_spinner=False)
def read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def rj(name: str):
    path = CFG.report_file(name)
    return read_json(str(path), _mtime(path))


def rcsv(name: str):
    path = CFG.report_file(name)
    return read_csv(str(path), _mtime(path)) if path.exists() else None


@st.cache_resource(show_spinner=False)
def torch_predictor(mtime: float):
    return TorchPredictor.from_files(CFG)


@st.cache_resource(show_spinner=False)
def sklearn_predictor(mtime: float):
    return SklearnPredictor.from_files(CFG)


def predictors() -> dict:
    out = {}
    if CFG.checkpoint_path.exists() and CFG.preprocessor_path.exists():
        out[TORCH] = torch_predictor(_mtime(CFG.checkpoint_path))
    if CFG.sklearn_model_path.exists():
        out[SKL] = sklearn_predictor(_mtime(CFG.sklearn_model_path))
    return out


def need_pipeline(what: str) -> None:
    st.warning(f"{what} not available yet: the pipeline has not produced it. Run the project first:")
    st.code("python run_pipeline.py", language="bash")


def show_image(name: str, caption: str = "") -> None:
    path = CFG.figures_dir / name
    if path.exists():
        st.image(str(path), caption=caption or None, width="stretch")
    else:
        st.caption(f"({name} not generated yet)")


def metric_table(rows: list[dict]) -> pd.DataFrame:
    cols = ["model", "precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "tp", "fp", "fn", "tn", "support_failure"]
    return pd.DataFrame(rows)[cols].round(3)


# ----------------------------------------------------------------------------- sidebar
final_run = rj("final_run.json")
with st.sidebar:
    html(f'<div class="brand"><div class="logo">{svg("gear")}</div><div><b>{NAME}</b><span>{TAGLINE}</span></div></div>'
         '<div class="side-label">Navigation</div>')
    page = st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    if final_run:
        html(f'<div class="side-card"><span class="dot"></span>Model ready<br>Latest run <b>{final_run["run_id"][:10]}</b><br>'
             f'<span style="font-size:11.5px">{final_run["created_utc"].replace("T", " ")[:16]} UTC</span></div>')
    else:
        html('<div class="side-card">No trained model yet.<br>Run <b>python run_pipeline.py</b></div>')
    html('<div class="side-card">Benchmark data (AI4I 2020).<br>Not connected to live sensors.</div>')


# ====================================================================== 1. OVERVIEW
def pipeline_steps() -> None:
    checks = [("Data split", CFG.processed_dir / "train.csv"), ("Preprocessing", CFG.preprocessor_path),
              ("EDA", CFG.report_file("eda_summary.json")), ("Baseline model", CFG.sklearn_model_path),
              ("Optuna search", CFG.report_file("optuna_study_summary.json")), ("PyTorch model", CFG.checkpoint_path),
              ("MLflow tracking", CFG.path("mlflow_db")), ("Test evaluation", CFG.report_file("test_results.json"))]
    cells = "".join(f'<div class="step {"done" if p.exists() else "todo"}"><i>{"✓" if p.exists() else n}</i>{label}</div>'
                    for n, (label, p) in enumerate(checks, 1))
    html(f'<div class="steps">{cells}</div>')


def page_overview() -> None:
    hero(NAME, TAGLINE, ["PyTorch", "Neural Networks", "Optuna", "MLflow", "AI4I 2020"])
    html(f'<div class="quote"><p>{QUOTE[0]}</p><cite>{QUOTE[1]}</cite></div>')
    profile, split = rj("data_profile.json"), rj("split_summary.json")
    torch_s, base_s, test = rj("pytorch_summary.json"), rj("baseline_summary.json"), rj("test_results.json")
    st.markdown("#### Pipeline progress")
    pipeline_steps()
    if not profile:
        need_pipeline("Dataset summary")
        st.markdown("**Expected dataset location:** `" + CFG["paths"]["raw_csv"] + "` (see README, section *Dataset*).")
        footer()
        return

    c = st.columns(4)
    c[0].markdown(kpi("Machines", f"{profile['rows']:,}", profile["source_file"], "db"), unsafe_allow_html=True)
    c[1].markdown(kpi("Failure rate", f"{profile['failure_rate']:.2%}", f"{profile['target_counts'].get('1', 0)} failures", "alert"), unsafe_allow_html=True)
    if split:
        frac = split["fractions"]
        c[2].markdown(kpi("Train / val / test", f"{frac['train'] * 100:.0f}/{frac['val'] * 100:.0f}/{frac['test'] * 100:.0f} %",
                          " · ".join(f"{split['sizes'][k]:,}" for k in ("train", "val", "test")) + " rows", "split"), unsafe_allow_html=True)
    if torch_s:
        c[3].markdown(kpi("Frozen threshold", f"{torch_s['threshold']['threshold']:.3f}", "chosen on validation data", "sliders"), unsafe_allow_html=True)

    st.markdown("#### Model status")
    c = st.columns(3)
    study = rj("optuna_study_summary.json")
    c[0].markdown(kpi("PyTorch MLP", "ready" if torch_s else "not trained",
                      f"{torch_s['n_parameters']} parameters · best epoch {torch_s['best_epoch']}" if torch_s else "", "chip"), unsafe_allow_html=True)
    c[1].markdown(kpi("Scikit-learn baseline", "ready" if base_s else "not trained", base_s["model_name"] if base_s else "", "tree"), unsafe_allow_html=True)
    c[2].markdown(kpi("Optuna trials", str(study["n_trials_run"]) if study else "-",
                      f"{study['n_complete']} complete · {study['n_pruned']} pruned" if study else "tuning not run", "flask"), unsafe_allow_html=True)

    st.markdown('#### Validation metrics <span class="badge b-val">validation split · used to choose models and threshold</span>', unsafe_allow_html=True)
    rows = []
    if torch_s: rows.append({"model": TORCH, **torch_s["validation_metrics"]})
    if base_s: rows.append({"model": SKL, **base_s["validation_metrics"]})
    if rows: st.dataframe(metric_table(rows), hide_index=True, width="stretch")

    st.markdown('#### Held-out test metrics <span class="badge b-test">test split · evaluated once</span>', unsafe_allow_html=True)
    if test:
        st.dataframe(metric_table([{"model": n, **v["metrics"]} for n, v in test["models"].items()]), hide_index=True, width="stretch")
        st.info(test["interpretation"])
    else:
        st.caption("The test split has not been evaluated yet (`python run_pipeline.py --stage evaluate`).")
    if final_run:
        st.markdown("#### Latest MLflow run")
        st.write(f"Experiment **{CFG['project']['experiment_name']}** · run `{final_run['run_id']}` · model URI `{final_run['model_uri_pyfunc']}`")
    footer()


# ============================================================ 2. SINGLE MACHINE ASSESSMENT
def input_defaults() -> dict:
    summary = (rj("data_profile.json") or {}).get("numeric_summary", {})
    lims = CFG["data"]["hard_limits"]
    out = {}
    for col in CFG.numeric_features:
        median = summary.get(col, {}).get("50%")
        out[col] = float(median) if median is not None else float(sum(lims[col]) / 2)
    return out


MACHINE_SVG = """<svg viewBox="0 0 300 230" role="img" aria-label="Industrial machine illustration">
<defs><linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#B03A57"/><stop offset="1" stop-color="#7B1E34"/></linearGradient>
<linearGradient id="g2" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#D18A97"/><stop offset="1" stop-color="#9B2A45"/></linearGradient></defs>
<rect x="30" y="190" width="240" height="14" rx="7" fill="#7B1E34" stroke="#D9B3BD"/>
<g class="gear"><circle cx="110" cy="115" r="60" fill="none" stroke="url(#g1)" stroke-width="16" stroke-dasharray="15.7 15.7"/><circle cx="110" cy="115" r="50" fill="url(#g1)"/><circle cx="110" cy="115" r="18" fill="#F9E9ED"/></g>
<g class="gear" style="animation-direction:reverse"><circle cx="206" cy="78" r="36" fill="none" stroke="url(#g2)" stroke-width="12" stroke-dasharray="11.3 11.3"/><circle cx="206" cy="78" r="29" fill="url(#g2)"/><circle cx="206" cy="78" r="11" fill="#F9E9ED"/></g>
<path d="M190 170 a42 42 0 0 1 84 0" fill="none" stroke="#E2C3CB" stroke-width="9" stroke-linecap="round"/><path d="M190 170 a42 42 0 0 1 60 -38" fill="none" stroke="#B03A57" stroke-width="9" stroke-linecap="round"/>
</svg>"""


def machine_visual() -> None:
    photos = [p for ext in ("jpg", "jpeg", "png", "webp") for p in ASSETS.glob(f"machine.{ext}")]
    if photos:
        st.image(str(photos[0]), width="stretch")
    else:
        html(f'<div class="machine">{MACHINE_SVG}</div>')
        st.caption("Optional: save an industrial machine photo as assets/machine.jpg to show it here.")


def gauge(prob: float, threshold: float) -> str:
    return (f'<div class="gauge"><div class="fill" style="width:{min(prob, 1) * 100:.1f}%;background:linear-gradient(90deg,#E98AA1,{T.ROSE_LIGHT})"></div>'
            f'<div class="mark" style="left:{min(threshold, 1) * 100:.1f}%"></div></div>'
            f'<div class="note">White marker = decision threshold ({threshold:.3f}). Bar = predicted failure probability.</div>')


def page_single() -> None:
    hero("Machine Risk Assessment", "Enter one machine's six measurements (manual input, not a live sensor feed).", small=True)
    models = predictors()
    if not models:
        need_pipeline("A trained model")
        return
    defaults, lims = input_defaults(), CFG["data"]["hard_limits"]
    left, mid, right = st.columns([1.05, 0.9, 1.05], gap="large")
    with left:
        st.markdown("#### Inputs")
        values = {"Type": st.selectbox("Product quality type (L / M / H)", CFG["data"]["categories"]["Type"], index=1, key="a_type")}
        steps = {"Air temperature [K]": 0.1, "Process temperature [K]": 0.1, "Rotational speed [rpm]": 1.0,
                 "Torque [Nm]": 0.1, "Tool wear [min]": 1.0}
        for col in CFG.numeric_features:
            low, high = lims[col]
            step = steps[col]
            values[col] = st.number_input(col, min_value=float(low), max_value=float(high), value=float(round(defaults[col], 1)),
                                          step=step, format="%.1f" if step < 1 else "%.0f", key=f"a_{col}")
        st.caption("Defaults are the training-data medians. Physically impossible values are rejected.")
    frame = pd.DataFrame([values])
    primary = TORCH if TORCH in models else SKL
    pred, _ = models[primary].predict_frame(frame)
    row = pred.iloc[0]
    level, prob, thr = row["risk_level"], float(row["failure_probability"]), models[primary].threshold
    with mid:
        st.markdown("#### Machine view")
        machine_visual()
    with right:
        st.markdown("#### AI prediction")
        html(f'<div class="predict"><div class="top"><span class="lab">{primary}</span><span class="lab">probability</span></div>'
             f'<div class="big">{prob:.1%}</div><span class="badge" style="background:{T.RISK_COLORS[level]};color:{T.RISK_TEXT[level]}">{level.upper()} RISK</span>'
             f'{gauge(prob, thr)}</div>')
        st.markdown(f"**Predicted class:** {'⚠️ Failure' if row['predicted_failure'] else '✅ No failure'} "
                    f"(probability ≥ {thr:.3f} ⇒ failure)")
        st.markdown(f"**Recommended action:** {row['recommended_action']}")
        for w in training_ranges_warnings(frame, (rj('data_profile.json') or {}).get("numeric_ranges")):
            st.warning(w)
        if SKL in models and primary != SKL:
            other, _ = models[SKL].predict_frame(frame)
            o = other.iloc[0]
            st.markdown(f"**Second opinion ({SKL}):** {o['failure_probability']:.1%} → {o['risk_level']} risk "
                        f"({'failure' if o['predicted_failure'] else 'no failure'}, threshold {models[SKL].threshold:.3f}).")
        st.caption(f"Risk bands: High = probability ≥ threshold; Medium = ≥ {CFG['risk']['medium_fraction_of_threshold']:.0%} "
                   "of the threshold; Low = below. Probabilities are uncalibrated scores.")
    footer()


# ========================================================================= 3. BATCH
def page_batch() -> None:
    hero("Batch CSV Scoring", "Upload a CSV with the six input columns; get probabilities, classes and risk bands.", small=True)
    models = predictors()
    if not models:
        need_pipeline("A trained model")
        return
    cols = CFG.feature_columns
    st.markdown("**Required columns:** " + ", ".join(f"`{c}`" for c in cols))
    st.download_button("Download empty template (header only)", ",".join(cols) + "\n", "batch_template.csv", "text/csv")
    choice = st.radio("Model", list(models), horizontal=True, key="b_model")
    upload = st.file_uploader("CSV file", type=["csv"], key="b_file")
    if upload is None:
        footer()
        return
    try:
        raw = pd.read_csv(upload)
    except Exception as error:
        st.error(f"The file could not be read as CSV: {error}")
        return
    st.markdown(f"**Preview** ({len(raw):,} rows × {raw.shape[1]} columns)")
    st.dataframe(raw.head(20), width="stretch")
    try:
        predictions, report = models[choice].predict_frame(raw)
    except SchemaError as error:
        st.error("Schema validation failed, nothing was scored:")
        for message in error.report.errors:
            st.markdown(f"- {message}")
        return
    for w in report.warnings:
        st.warning(w)
    if all(c in raw for c in CFG.numeric_features):
        numeric = raw[cols].apply(pd.to_numeric, errors="coerce")
        for w in training_ranges_warnings(numeric, (rj("data_profile.json") or {}).get("numeric_ranges")):
            st.warning(w)
    result = pd.concat([raw, predictions], axis=1)
    counts = predictions["risk_level"].value_counts()
    c = st.columns(4)
    c[0].markdown(kpi("Rows scored", f"{len(result):,}", "same order as the file", "db"), unsafe_allow_html=True)
    for i, (level, icon) in enumerate((("High", "alert"), ("Medium", "sliders"), ("Low", "check")), start=1):
        c[i].markdown(kpi(f"{level} risk", str(int(counts.get(level, 0))), "machines", icon), unsafe_allow_html=True)
    st.dataframe(result, width="stretch")
    st.download_button("Download predictions (CSV)", result.to_csv(index=False), "predictions.csv", "text/csv")
    footer()


# ================================================================ 4. MODEL PERFORMANCE
def page_performance() -> None:
    hero("Model Performance", "Metrics are labelled by the split they come from. Selection used validation; the test split was evaluated once.", small=True)
    torch_s, base_s, test = rj("pytorch_summary.json"), rj("baseline_summary.json"), rj("test_results.json")
    if not (torch_s or base_s):
        need_pipeline("Model metrics")
        return
    tabs = st.tabs(["Test results", "Loss curves & overfitting", "Threshold trade-off", "Validation results"])
    with tabs[0]:
        if not test:
            st.info("The test split has not been evaluated yet: `python run_pipeline.py --stage evaluate`.")
        else:
            st.markdown('<span class="badge b-test">held-out test split</span>', unsafe_allow_html=True)
            st.dataframe(metric_table([{"model": n, **v["metrics"]} for n, v in test["models"].items()]), hide_index=True, width="stretch")
            ci_rows = [{"model": n, **{f"{k} 95% CI": f"{v['bootstrap_95ci'][k][0]:.3f} – {v['bootstrap_95ci'][k][1]:.3f}"
                                      for k in ("pr_auc", "f1", "recall")}} for n, v in test["models"].items()]
            st.caption("Bootstrap intervals show how much each number could move with a different sample of machines.")
            st.dataframe(pd.DataFrame(ci_rows), hide_index=True, width="stretch")
            st.info(test["interpretation"])
            c = st.columns(2)
            with c[0]: show_image("test_pytorch_confusion_matrix.png")
            with c[1]: show_image("test_sklearn_confusion_matrix.png")
            c = st.columns(2)
            with c[0]: show_image("test_roc_comparison.png")
            with c[1]: show_image("test_pr_comparison.png")
            st.markdown("**False negatives** (missed failures) are usually costlier than **false positives** (unneeded inspections); "
                        "that is why the threshold prioritises recall subject to a minimum precision.")
    with tabs[1]:
        if torch_s:
            c = st.columns([1.2, 1])
            with c[0]: show_image("pytorch_loss_curves.png")
            with c[1]:
                o = torch_s["overfitting"]
                st.markdown("##### Overfitting analysis")
                st.write(o["summary"])
                st.write(f"Epochs run: **{o['epochs_run']}** · lowest validation loss: epoch **{o['min_val_loss_epoch']}** · "
                         f"best checkpoint: epoch **{o['best_checkpoint_epoch']}**")
                st.caption(f"Controls used: early stopping on validation PR-AUC (patience {CFG['pytorch']['patience']}), "
                           "dropout, weight decay, best-checkpoint restore.")
            hist = rcsv("pytorch_history.csv")
            if hist is not None:
                st.dataframe(hist.round(4), hide_index=True, width="stretch")
        else:
            need_pipeline("PyTorch training history")
    with tabs[2]:
        if torch_s:
            thr = torch_s["threshold"]
            st.write(f"Objective: **{thr['objective']}** · {thr['note']}. Frozen threshold: **{thr['threshold']:.4f}** "
                     f"(validation precision {thr.get('val_precision', float('nan')):.3f}, recall {thr.get('val_recall', float('nan')):.3f}).")
            show_image("pytorch_threshold_tradeoff.png")
    with tabs[3]:
        st.markdown('<span class="badge b-val">validation split</span>', unsafe_allow_html=True)
        rows = []
        if torch_s: rows.append({"model": TORCH, **torch_s["validation_metrics"]})
        if base_s: rows.append({"model": SKL, **base_s["validation_metrics"]})
        st.dataframe(metric_table(rows), hide_index=True, width="stretch")
        comp = rcsv("baseline_validation_comparison.csv")
        if comp is not None:
            st.markdown("##### Scikit-learn candidates (validation, threshold 0.5)")
            st.dataframe(comp, hide_index=True, width="stretch")
        c = st.columns(2)
        with c[0]: show_image("pytorch_val_confusion_matrix.png")
        with c[1]: show_image("baseline_val_confusion_matrix.png")
    footer()


# =================================================================== 5. EXPERIMENT LAB
def page_lab() -> None:
    hero("Experiment Lab", "MLflow runs, Optuna trials and the logged model.", small=True)
    runs = mlu.runs_dataframe(CFG)
    if runs.empty:
        need_pipeline("MLflow experiments")
        return
    runs = runs.copy()
    runs["run"] = runs["tags.mlflow.runName"]
    for col in ("metrics.val_pr_auc", "metrics.test_pr_auc", "metrics.val_f1", "metrics.test_f1"):
        if col not in runs:
            runs[col] = pd.NA
    top = runs[runs["tags.stage"].isin(["baseline", "final_pytorch", "optuna_study"])]
    st.markdown("#### Runs")
    show = top[["run", "tags.stage", "status", "metrics.val_pr_auc", "metrics.val_f1", "metrics.test_pr_auc", "metrics.test_f1", "start_time"]]
    st.dataframe(show.rename(columns=lambda c: c.replace("metrics.", "").replace("tags.", "")), hide_index=True, width="stretch")
    st.caption(f"Tracking store: `{CFG['paths']['mlflow_db']}` · artifacts: `{CFG['paths']['mlflow_artifacts']}/` · "
               "open the full MLflow UI with `mlflow ui --backend-store-uri sqlite:///mlflow.db`")

    st.markdown("#### Best PyTorch run")
    final = rj("final_run.json")
    if final:
        mlflow.set_tracking_uri(mlu.tracking_uri(CFG))
        client = mlflow.tracking.MlflowClient()
        run = client.get_run(final["run_id"])
        c = st.columns(2)
        c[0].markdown("**Parameters**")
        c[0].dataframe(pd.DataFrame(sorted(run.data.params.items()), columns=["parameter", "value"]), hide_index=True, width="stretch")
        c[1].markdown("**Metrics**")
        c[1].dataframe(pd.DataFrame(sorted(run.data.metrics.items()), columns=["metric", "value"]).round(4), hide_index=True, width="stretch")
        arts = [a.path for a in client.list_artifacts(final["run_id"])]
        logged = [m.name for m in mlflow.search_logged_models(experiment_ids=[final["experiment_id"]], output_format="list")
                  if m.source_run_id == final["run_id"]]
        st.write("Artifact folders:", ", ".join(f"`{a}`" for a in arts), "· logged models:",
                 ", ".join(f"`{m}`" for m in logged), f"· run id `{final['run_id']}`")

        st.markdown("##### Load the logged model from MLflow and predict")
        if st.button("Load model from MLflow and predict the example row", key="lab_predict"):
            d = input_defaults()
            example = pd.DataFrame([{"Type": "M", **{k: round(v, 1) for k, v in d.items()}}])
            try:
                with st.spinner("Loading the logged model..."):
                    loaded = mlflow.pyfunc.load_model(final["model_uri_pyfunc"])
                    out = loaded.predict(example)
            except Exception:
                st.info("The MLflow model files are stored on the training computer only, so this button works there.")
            else:
                st.write("Input (training medians):")
                st.dataframe(example, hide_index=True)
                st.write("Prediction from the model loaded via MLflow:")
                st.dataframe(out, hide_index=True)

    st.markdown("#### Optuna study")
    study, trials = rj("optuna_study_summary.json"), rcsv("optuna_trials.csv")
    if not study:
        st.info("Optuna has not been run: `python run_pipeline.py --stage tune`.")
        return
    c = st.columns(4)
    c[0].markdown(kpi("Trials run", str(study["n_trials_run"]), f"{study['n_complete']} complete · {study['n_pruned']} pruned", "flask"), unsafe_allow_html=True)
    c[1].markdown(kpi("Best trial", f"#{study['best_trial_number']}", "highest validation PR-AUC", "check"), unsafe_allow_html=True)
    c[2].markdown(kpi("Best validation PR-AUC", f"{study['best_value']:.4f}", "objective value", "chip"), unsafe_allow_html=True)
    c[3].markdown(kpi("Sampler", "TPE", study["pruner"], "sliders"), unsafe_allow_html=True)
    st.markdown("**Search space** (from `config.yaml`)")
    space = rj("optuna_search_space.json")
    st.dataframe(pd.DataFrame([{"parameter": k, **{a: str(b) for a, b in v.items()}} for k, v in space.items()]).fillna(""), hide_index=True, width="stretch")
    st.markdown("**Best parameters:** " + ", ".join(f"`{k}={v}`" for k, v in study["best_params"].items()))
    if trials is not None:
        done = trials[trials["state"] == "COMPLETE"].copy()
        done["best so far"] = done["value"].cummax()
        st.line_chart(done.set_index("number")[["value", "best so far"]], color=[T.ROSE_DUSTY, T.WINE_DEEP])
        st.caption("Validation PR-AUC by trial (dusty rose) and the best value reached so far (burgundy).")
    if study.get("param_importance"):
        st.bar_chart(pd.Series(study["param_importance"], name="importance"), color=T.WINE_DEEP)
    if trials is not None:
        keep = [c for c in trials.columns if c in ("number", "value", "state") or c.startswith("params_")]
        st.dataframe(trials[keep].round(5), hide_index=True, width="stretch")
    footer()


# ===================================================================== 6. DATA QUALITY
def page_quality() -> None:
    hero("Data Quality", "Schema checks, missing values, duplicates, class balance and feature ranges of the raw dataset.", small=True)
    profile, split, eda = rj("data_profile.json"), rj("split_summary.json"), rj("eda_summary.json")
    if not profile:
        need_pipeline("The data profile")
        return
    c = st.columns(4)
    c[0].markdown(kpi("Rows", f"{profile['rows']:,}", "in the raw file", "db"), unsafe_allow_html=True)
    c[1].markdown(kpi("Missing cells", str(sum(profile['missing_values'].values())), "all columns", "check"), unsafe_allow_html=True)
    c[2].markdown(kpi("Duplicate rows", str(profile["duplicated_rows"]), "exact copies", "split"), unsafe_allow_html=True)
    c[3].markdown(kpi("Failure rate", f"{profile['failure_rate']:.2%}", "target = 1", "alert"), unsafe_allow_html=True)
    st.markdown(f"**Source:** `{profile['source_file']}` · SHA-256 `{profile['sha256'][:20]}...`")
    for w in profile.get("validation_warnings", []):
        st.warning(w)
    st.markdown("**Excluded from the model:** identifiers " + ", ".join(f"`{c}`" for c in profile["excluded_identifier_columns"]) +
                " · failure-cause columns (target leakage) " + ", ".join(f"`{c}`" for c in profile["excluded_leakage_columns"]))
    left, right = st.columns(2)
    with left:
        st.markdown("##### Missing values per column")
        st.dataframe(pd.Series(profile["missing_values"], name="missing").to_frame(), width="stretch")
        st.markdown("##### Product types")
        st.bar_chart(pd.Series(profile["categories"]["Type"], name="machines"), color=T.WINE_DEEP)
    with right:
        st.markdown("##### Feature ranges")
        st.dataframe(pd.DataFrame(profile["numeric_ranges"], index=["min", "max"]).T, width="stretch")
        st.markdown("##### Target balance")
        st.bar_chart(pd.Series({"No failure": profile["target_counts"].get("0", 0), "Failure": profile["target_counts"].get("1", 0)}, name="machines"), color=T.SAGE)
    if split:
        st.markdown("##### Stratified split")
        st.dataframe(pd.DataFrame({"rows": split["sizes"], "failures": split["positives"],
                                   "failure rate": {k: f"{v:.2%}" for k, v in split["failure_rate"].items()}}), width="stretch")
    if eda:
        st.info(eda["imbalance_note"])
        st.markdown("##### EDA figures (training split)")
        cols = st.columns(2)
        for i, name in enumerate(eda["figures"]):
            with cols[i % 2]:
                show_image(name)
    footer()


{"Executive Overview": page_overview, "Machine Risk Assessment": page_single, "Batch CSV Scoring": page_batch,
 "Model Performance": page_performance, "Experiment Lab": page_lab, "Data Quality": page_quality}[page]()
