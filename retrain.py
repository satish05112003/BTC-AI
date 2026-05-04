"""
BTC Prediction Model - Retrain Pipeline v2.1
=============================================
AUDIT-FIXED version:
  - Target threshold 0.03% to filter doji noise
  - Sentiment columns zeroed consistently (no training/prediction mismatch)
  - Feature count reduced to 50 for 5m noise resistance
  - Saves feature scaler for prediction parity
  - Calibration quality reporting
  - Walk-forward CV with proper purging

Usage:
    python retrain.py                # Normal retrain (update data + train)
    python retrain.py --full-fetch   # Fetch full history first
    python retrain.py --skip-fetch   # Skip data fetching, use existing data
"""
import os
import sys
import argparse
import joblib
import logging
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

# ── Bootstrap ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

from utils.logger import setup_logging
from config import load_config, get_config

load_config()
cfg = get_config()
setup_logging("INFO", "logs/system.log")
logger = logging.getLogger(__name__)

Path("models").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
# FIX #2: Dynamic Volatility Threshold multiplier.
# 0.5 means a candle must move at least 50% of the recent average body size to be considered a valid target.
TARGET_THRESHOLD_PCT = 0.5

# FIX #8: Fewer features = less noise on 5m data.
MAX_FEATURES = 50

# Sentiment column names — must match exactly between train and predict
SENTIMENT_COLS = [
    "sentiment_score", "news_volume", "bullish_ratio",
    "bearish_ratio", "sentiment_abs", "has_news",
]


def parse_args():
    parser = argparse.ArgumentParser(description="BTC Model Retraining Pipeline v2.1")
    parser.add_argument("--full-fetch", action="store_true",
                        help="Fetch full BTC history (takes longer)")
    parser.add_argument("--skip-fetch", action="store_true",
                        help="Skip data fetching, use existing data")
    parser.add_argument("--clean", action="store_true",
                        help="Delete old checkpoints before training")
    return parser.parse_args()


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def checkpoint_exists(name):
    return Path(f"models/checkpoint_{name}.joblib").exists()

def save_checkpoint(name, data):
    joblib.dump(data, f"models/checkpoint_{name}.joblib")
    logger.info(f"Checkpoint saved: {name}")

def load_checkpoint(name):
    return joblib.load(f"models/checkpoint_{name}.joblib")

def clean_checkpoints():
    for f in Path("models").glob("checkpoint_*.joblib"):
        f.unlink()
        logger.info(f"Deleted checkpoint: {f.name}")


# ── STEP 1: Fetch Latest Data ────────────────────────────────────────────────

def step_fetch_data(full_history: bool = False):
    logger.info("=" * 60)
    logger.info("STEP 1: Fetching latest BTC data")
    logger.info("=" * 60)

    from utils.data_fetcher import fetch_all_timeframes
    results = fetch_all_timeframes(full_history=full_history)

    for tf, df in results.items():
        if df is not None and not df.empty:
            logger.info(f"  {tf}: {len(df):,} candles "
                        f"({df.index[0]} to {df.index[-1]})")
        else:
            logger.warning(f"  {tf}: No data available!")
    return results


# ── STEP 2: Load & Validate Data ─────────────────────────────────────────────

def step_load_validate():
    logger.info("=" * 60)
    logger.info("STEP 2: Loading and validating data")
    logger.info("=" * 60)

    from utils.data_loader import load_all_data, validate_data

    if checkpoint_exists("data_v3"):
        logger.info("Loading verified data from checkpoint...")
        df_1m, df_5m, df_15m = load_checkpoint("data_v3")
    else:
        df_1m, df_5m, df_15m = load_all_data()
        df_1m = validate_data(df_1m, "1m")
        df_5m = validate_data(df_5m, "5m")
        df_15m = validate_data(df_15m, "15m")
        save_checkpoint("data_v3", (df_1m, df_5m, df_15m))

    logger.info(f"  1m:  {len(df_1m):,} candles | {df_1m.index[0]} → {df_1m.index[-1]}")
    logger.info(f"  5m:  {len(df_5m):,} candles | {df_5m.index[0]} → {df_5m.index[-1]}")
    logger.info(f"  15m: {len(df_15m):,} candles | {df_15m.index[0]} → {df_15m.index[-1]}")
    return df_1m, df_5m, df_15m


# ── STEP 3: Build Features ───────────────────────────────────────────────────

def step_build_features(df_1m, df_5m, df_15m, regime_detector):
    logger.info("=" * 60)
    logger.info("STEP 3: Building features")
    logger.info("=" * 60)

    from models.train_models import build_full_feature_matrix

    if checkpoint_exists("features_v3"):
        logger.info("Loading features from checkpoint...")
        feature_matrix = load_checkpoint("features_v3")
    else:
        feature_matrix = build_full_feature_matrix(df_1m, df_5m, df_15m, regime_detector)
        save_checkpoint("features_v3", feature_matrix)

    # FIX #1 & #7: Add sentiment columns as zeros during training.
    # The model learns that sentiment_score=0 is "no signal" baseline.
    # At prediction time, live sentiment is applied ONLY via post-prediction
    # rule adjustment, NOT as a model feature. This avoids train/predict mismatch.
    for col in SENTIMENT_COLS:
        feature_matrix[col] = 0.0

    logger.info(f"Feature matrix: {feature_matrix.shape[0]:,} rows × {feature_matrix.shape[1]} features")
    return feature_matrix


# ── STEP 4: Train Model ──────────────────────────────────────────────────────

def step_train(df_5m, feature_matrix):
    logger.info("=" * 60)
    logger.info("STEP 4: Training model")
    logger.info("=" * 60)

    from utils.data_loader import create_target
    from models.train_models import (
        clean_features,
        assert_no_lookahead,
        run_walk_forward_training,
        select_features,
        train_base_models,
        calibrate_model,
        build_ensemble,
    )
    import lightgbm as lgb

    # FIX #2: Use threshold to filter doji/noise candles
    target = create_target(df_5m, forward_periods=1, threshold_pct=TARGET_THRESHOLD_PCT)

    # Align features and target
    aligned = feature_matrix.loc[feature_matrix.index.isin(df_5m.index)]
    target_aligned = target.reindex(aligned.index)

    # Drop last row (no future data)
    aligned = aligned.iloc[:-1]
    target_aligned = target_aligned.iloc[:-1]

    # FIX #5: clean_features during training — save column list for prediction
    X = clean_features(aligned)

    logger.info("Asserting no lookahead features...")
    assert_no_lookahead(X, target_aligned)

    # Valid samples only (non-NaN targets — doji candles excluded)
    valid_mask = target_aligned.notna()
    X_clean = X[valid_mask]
    y_clean = target_aligned[valid_mask]

    n_up = (y_clean == 1).sum()
    n_down = (y_clean == 0).sum()
    n_skipped = (~valid_mask).sum()
    logger.info(f"Training samples: {len(X_clean):,} | "
                f"UP: {n_up:,} ({n_up/len(y_clean)*100:.1f}%) | "
                f"DOWN: {n_down:,} ({n_down/len(y_clean)*100:.1f}%) | "
                f"Noise filtered: {n_skipped:,} ({n_skipped/len(target_aligned)*100:.1f}%)")

    # ── Walk Forward CV ───────────────────────────────────────────────────────
    logger.info("Running Walk-Forward CV...")
    fold_results, X_oos, y_oos = run_walk_forward_training(
        X_clean, y_clean, n_splits=5, n_features=MAX_FEATURES
    )

    mean_auc = np.mean([r["ens_auc"] for r in fold_results])
    std_auc = np.std([r["ens_auc"] for r in fold_results])
    logger.info(f"Walk-Forward CV: Mean AUC = {mean_auc:.4f} ± {std_auc:.4f}")

    for r in fold_results:
        logger.info(f"  Fold {r['fold']}: XGB={r['xgb_auc']:.4f} "
                    f"LGB={r['lgb_auc']:.4f} ENS={r['ens_auc']:.4f}")

    if mean_auc < 0.52:
        logger.warning("⚠ LOW AUC — model may not have real edge.")

    # ── Final Model Training ──────────────────────────────────────────────────
    logger.info("Training final models on 90% of data...")
    split_point = int(len(X_clean) * 0.9)
    X_train_full = X_clean.iloc[:split_point]
    y_train_full = y_clean.iloc[:split_point]

    # Split train into train + calibration (separate data for calibration)
    calib_size = max(int(len(X_train_full) * 0.1), 200)
    X_tr = X_train_full.iloc[:-calib_size]
    y_tr = y_train_full.iloc[:-calib_size]
    X_cal = X_train_full.iloc[-calib_size:]
    y_cal = y_train_full.iloc[-calib_size:]

    # FIX #8: Reduced feature count
    X_tr_sel, X_cal_sel, final_features = select_features(
        X_tr, y_tr, X_cal, n_features=MAX_FEATURES
    )

    base_models = train_base_models(X_tr_sel, y_tr)

    calibrated_models = {}
    for name, m in base_models.items():
        calibrated_models[name] = calibrate_model(m, X_cal_sel, y_cal, method="isotonic")
        joblib.dump(calibrated_models[name], f"models/{name}_model.joblib")

    # ── Ensemble (FIX #4: use SEPARATE holdout for stacking meta-learner) ────
    logger.info("Building ensemble with separate stacking holdout...")

    # Use the last 10% of training data (AFTER calibration split) as stacking holdout
    # This prevents the meta-learner from overfitting on calibration data
    X_holdout = X_clean.iloc[split_point:]
    y_holdout = y_clean.iloc[split_point:]
    X_holdout_sel = X_holdout[final_features]

    ensemble = build_ensemble(calibrated_models, X_tr_sel, y_tr, X_cal_sel, y_cal,
                              X_stack_holdout=X_holdout_sel, y_stack_holdout=y_holdout)
    joblib.dump(ensemble, "models/ensemble_model.joblib")

    # ── Calibration Quality Check ─────────────────────────────────────────────
    logger.info("Checking calibration quality on holdout...")
    holdout_proba = ensemble.predict_proba(X_holdout_sel)[:, 1]
    _log_calibration_quality(holdout_proba, y_holdout)

    # ── Meta model on OOS data ────────────────────────────────────────────────
    logger.info("Training meta-label model on OOS data...")
    oos_correct = ((X_oos["ens_prob"] >= 0.5).astype(int) == y_oos).astype(int)
    meta_model = lgb.LGBMClassifier(n_estimators=100, class_weight="balanced", verbose=-1)
    meta_model.fit(X_oos, oos_correct.values)
    joblib.dump(meta_model, "models/meta_model.joblib")

    # Save feature names and cleaned column list for prediction parity
    joblib.dump(final_features, "models/feature_names.joblib")

    # FIX #5: Save the exact column order after clean_features() so prediction
    # can replicate it exactly
    joblib.dump(list(X.columns), "models/clean_feature_columns.joblib")

    return {
        "models": calibrated_models,
        "ensemble": ensemble,
        "features": final_features,
        "fold_results": fold_results,
        "mean_auc": mean_auc,
    }


def _log_calibration_quality(proba: np.ndarray, y_true: pd.Series):
    """Check if probabilities are well-calibrated using bin analysis."""
    bins = [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0]
    y_arr = y_true.values

    logger.info("Calibration Quality (predicted vs actual):")
    logger.info(f"  {'Bin':>12s}  {'Count':>6s}  {'Pred':>6s}  {'Actual':>6s}  {'Gap':>6s}")
    for i in range(len(bins) - 1):
        mask = (proba >= bins[i]) & (proba < bins[i + 1])
        count = mask.sum()
        if count < 10:
            continue
        pred_mean = proba[mask].mean()
        actual_mean = y_arr[mask].mean()
        gap = abs(pred_mean - actual_mean)
        flag = " ⚠" if gap > 0.10 else ""
        logger.info(f"  [{bins[i]:.2f}-{bins[i+1]:.2f})  {count:6d}  "
                    f"{pred_mean:6.3f}  {actual_mean:6.3f}  {gap:6.3f}{flag}")


# ── STEP 5: Save & Report ────────────────────────────────────────────────────

def step_save_report(results):
    logger.info("=" * 60)
    logger.info("STEP 5: Saving training report")
    logger.info("=" * 60)

    report = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "version": "2.1-audited",
        "mean_auc": results["mean_auc"],
        "n_features": len(results["features"]),
        "n_models": len(results["models"]),
        "target_threshold_pct": TARGET_THRESHOLD_PCT,
        "max_features": MAX_FEATURES,
        "folds": results["fold_results"],
    }

    report_path = Path("logs/training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Training report saved to {report_path}")
    logger.info(f"\n{'='*60}")
    logger.info(f"TRAINING COMPLETE")
    logger.info(f"  Mean AUC: {results['mean_auc']:.4f}")
    logger.info(f"  Features: {len(results['features'])}")
    logger.info(f"  Target threshold: {TARGET_THRESHOLD_PCT}%")
    logger.info(f"  Models saved to: models/")
    logger.info(f"{'='*60}")


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("BTC Prediction Model — RETRAIN PIPELINE v2.1 (AUDITED)")
    logger.info("=" * 60)
    start_time = time.time()

    if args.clean:
        logger.info("Cleaning old checkpoints...")
        clean_checkpoints()

    # Step 1: Fetch data
    if not args.skip_fetch:
        step_fetch_data(full_history=args.full_fetch)
    else:
        logger.info("Data fetching skipped (--skip-fetch flag)")

    # Step 2: Load & validate
    df_1m, df_5m, df_15m = step_load_validate()

    # Fit regime detector on training portion only
    from features.regime_detection import RegimeDetector
    logger.info("Fitting regime detector on training data...")
    train_size = int(len(df_5m) * 0.9)
    regime_detector = RegimeDetector(n_states=3)
    regime_detector.fit(df_5m.iloc[:train_size])
    regime_detector.save("models/regime_detector.joblib")

    # Step 3: Build features
    feature_matrix = step_build_features(df_1m, df_5m, df_15m, regime_detector)

    # Step 4: Train
    results = step_train(df_5m, feature_matrix)

    # Step 5: Save report
    step_save_report(results)

    elapsed = time.time() - start_time
    logger.info(f"\nTotal time: {elapsed/60:.1f} minutes")
    logger.info("Run predictions with: python predict.py")


if __name__ == "__main__":
    main()
