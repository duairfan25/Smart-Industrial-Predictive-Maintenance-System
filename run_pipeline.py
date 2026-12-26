"""run_pipeline.py"""
from __future__ import annotations

import argparse
import time
from core import load_config


# ======================================================================
# PART: RUN_PIPELINE
# ======================================================================
STAGES = ["etl", "preprocess", "eda", "baseline", "tune", "final", "evaluate", "report"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", default="all", choices=["all"] + STAGES)
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials (default from config)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override pytorch.max_epochs")
    parser.add_argument("--config", default=None)
    parser.add_argument("--force-test", action="store_true", help="allow re-evaluating the test split")
    args = parser.parse_args()

    overrides = {"pytorch": {"max_epochs": args.max_epochs}} if args.max_epochs else None
    cfg = load_config(args.config, overrides=overrides)
    chosen = STAGES if args.stage == "all" else [args.stage]

    try:
        run_stages(cfg, chosen, args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(f"\nStopped: {error}")
    print("\nAll requested stages completed.")


def run_stages(cfg, chosen, args) -> None:
    for stage in chosen:
        print(f"\n{'=' * 70}\nSTAGE: {stage}\n{'=' * 70}")
        started = time.time()
        if stage == "etl":
            from data import run_etl
            result = run_etl(cfg)
        elif stage == "preprocess":
            from data import run_preprocessing
            result = run_preprocessing(cfg)
        elif stage == "eda":
            from data import run_eda
            result = run_eda(cfg)
        elif stage == "baseline":
            from model import run_baseline
            result = run_baseline(cfg)
        elif stage == "tune":
            from experiment import run_tuning
            result = run_tuning(cfg, args.trials)
        elif stage == "final":
            from experiment import run_final_training
            result = run_final_training(cfg)
        elif stage == "evaluate":
            from evaluate import run_final_evaluation
            result = run_final_evaluation(cfg, args.force_test)
        else:
            from evaluate import redraw_figures; from evaluate import write_model_card; from evaluate import write_viva_sheet
            write_model_card(cfg); write_viva_sheet(cfg); redraw_figures(cfg)
            result = {"written": ["model_card.md", "VIVA_CHEATSHEET.md", "figures"]}
        print(f"stage '{stage}' finished in {time.time() - started:.1f}s")
        if stage in ("etl", "tune", "evaluate"):
            keys = ("sizes", "positives", "n_trials_run", "n_complete", "n_pruned", "best_value", "interpretation")
            print({k: result[k] for k in keys if k in result})

if __name__ == "__main__":
    main()
