"""
BTC Prediction Model - FULL DATA Retrain (Memory-Optimized)
============================================================
- NO .tail() truncation, NO align_timeframes() data loss
- Chunked clean_features() to prevent ArrayMemoryError
- float32 everywhere, gc.collect() after every step
- psutil RAM logging at each stage
- Saves to models_v2/ — does NOT touch models/

Usage:  python train_full.py
"""
import os, sys, gc, joblib, logging, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import psutil

# ── CRITICAL: Disable multiprocessing BEFORE any sklearn/xgb/lgb imports ──────
# Prevents joblib BrokenProcessPool and Windows paging file exhaustion
os.environ["LOKY_MAX_CPU_COUNT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import multiprocessing
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    pass  # Already set

from sklearn import set_config
set_config(working_memory=512)

from joblib import parallel_backend

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

from utils.logger import setup_logging
from config import load_config, get_config
load_config()
cfg = get_config()
setup_logging("INFO", "logs/system.log")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("models_v2")
OUTPUT_DIR.mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

TARGET_THRESHOLD_PCT = 0.5
MAX_FEATURES = 50
SENTIMENT_COLS = [
    "sentiment_score", "news_volume", "bullish_ratio",
    "bearish_ratio", "sentiment_abs", "has_news",
]

# ── Checkpoint paths ──────────────────────────────────────────────────────────
FEATURE_CACHE = Path("data/feature_matrix.parquet")
CV_CHECKPOINT = OUTPUT_DIR / "cv_checkpoint.json"
CV_FOLDS_DIR = OUTPUT_DIR / "cv_folds"
CV_FOLDS_DIR.mkdir(exist_ok=True, parents=True)

# ══════════════════════════════════════════════════════════════════════════════
# MEMORY HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def log_mem(tag: str = ""):
    """Log current RAM usage."""
    mem = psutil.virtual_memory()
    logger.info(f"RAM [{tag}]: {mem.percent}% used | "
                f"{mem.used/1e9:.1f}/{mem.total/1e9:.1f} GB | "
                f"Available: {mem.available/1e9:.1f} GB")

def force_gc(tag: str = ""):
    """Force garbage collection and log memory."""
    gc.collect()
    log_mem(tag)

# ══════════════════════════════════════════════════════════════════════════════
# MEMORY-SAFE clean_features (replaces the original)
# ══════════════════════════════════════════════════════════════════════════════

def clean_features_safe(X: pd.DataFrame) -> pd.DataFrame:
    """
    Memory-optimized version of clean_features().
    - Processes columns in-place chunks instead of building a full dict copy
    - Uses np.isfinite mask instead of .replace([inf, -inf])
    - Forces float32 throughout
    - Drops duplicate and constant columns
    """
    import warnings
    warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

    logger.info(f"clean_features_safe: input {X.shape[0]:,} rows × {X.shape[1]} cols")
    log_mem("clean_features START")

    # 1. Drop duplicate columns first (reduces width before heavy ops)
    dup_mask = X.columns.duplicated()
    if dup_mask.any():
        logger.info(f"  Dropping {dup_mask.sum()} duplicate columns")
        X = X.loc[:, ~dup_mask]

    # 2. Coerce to numeric + float32 in chunks (avoid full-DataFrame copy)
    CHUNK = 50  # columns per chunk
    col_list = list(X.columns)
    for start in range(0, len(col_list), CHUNK):
        batch_cols = col_list[start:start + CHUNK]
        for col in batch_cols:
            s = X[col]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            X[col] = pd.to_numeric(s, errors="coerce").astype(np.float32)

    # 3. Replace inf with NaN using mask (no copy — in-place)
    arr = X.values
    inf_mask = ~np.isfinite(arr)
    if inf_mask.any():
        arr[inf_mask] = np.nan
        logger.info(f"  Replaced {inf_mask.sum():,} inf/nan cells")

    # 4. Forward-fill, back-fill, then zero-fill (in-place)
    X.ffill(inplace=True)
    X.bfill(inplace=True)
    X.fillna(0, inplace=True)

    # 5. Drop constant columns (only for training data)
    if len(X) > 10:
        # Use a fast variance check instead of nunique (much cheaper on large data)
        stds = X.std()
        constant_cols = stds[stds == 0].index
        if len(constant_cols) > 0:
            logger.info(f"  Dropping {len(constant_cols)} constant columns")
            X.drop(columns=constant_cols, inplace=True)

    # 6. Ensure float32
    X = X.astype(np.float32, copy=False)

    logger.info(f"  Output: {X.shape[0]:,} × {X.shape[1]} | "
                f"Memory: {X.memory_usage(deep=True).sum()/1e6:.0f} MB")
    log_mem("clean_features END")
    return X

# ══════════════════════════════════════════════════════════════════════════════
# MONKEY-PATCHES (no truncation, redirect outputs to models_v2/)
# ══════════════════════════════════════════════════════════════════════════════

import models.train_models as _tm

# Patch clean_features globally so walk-forward CV also uses the safe version
_tm.clean_features = clean_features_safe

# Patch build_full_feature_matrix to remove 500k truncation
def _patched_build(df_1m, df_5m, df_15m, regime_detector=None):
    """Same feature pipeline, NO 500k row truncation, with gc between steps."""
    from features.feature_engineering import build_features, merge_multi_timeframe
    from features.microstructure_features import build_microstructure_features
    from features.regime_detection import build_regime_features
    from features.volatility_models import build_volatility_features
    from features.liquidity_shock_features import build_liquidity_features

    logger.info("Building feature matrices (FULL — memory-optimized)...")
    log_mem("features START")

    # 5m features
    logger.info("  -> 5m features...")
    df_5m_all = build_features(df_5m, "5m").astype("float32")
    for builder, prefix in [
        (build_microstructure_features, "ms_"),
        (build_volatility_features, "vol_"),
        (build_liquidity_features, "liq_"),
    ]:
        feat = builder(df_5m, "5m").astype("float32").add_prefix(prefix)
        df_5m_all = df_5m_all.join(feat, how="left")
        del feat; gc.collect()

    feat_reg = build_regime_features(df_5m, regime_detector, "5m").astype("float32").add_prefix("reg_")
    df_5m_all = df_5m_all.join(feat_reg, how="left")
    del feat_reg; gc.collect()
    df_5m_all = df_5m_all.loc[:, ~df_5m_all.columns.duplicated()]
    log_mem("5m done")

    # 1m features
    logger.info("  -> 1m features...")
    df_1m_all = build_features(df_1m, "1m").astype("float32")
    feat_1m_ms = build_microstructure_features(df_1m, "1m").astype("float32").add_prefix("ms_")
    df_1m_all = df_1m_all.join(feat_1m_ms, how="left")
    del feat_1m_ms; gc.collect()
    df_1m_all = df_1m_all.loc[:, ~df_1m_all.columns.duplicated()]
    log_mem("1m done")

    # 15m features
    logger.info("  -> 15m features...")
    df_15m_all = build_features(df_15m, "15m").astype("float32")
    feat_15m_vol = build_volatility_features(df_15m, "15m").astype("float32").add_prefix("vol_")
    df_15m_all = df_15m_all.join(feat_15m_vol, how="left")
    del feat_15m_vol
    feat_15m_reg = build_regime_features(df_15m, regime_detector, "15m").astype("float32").add_prefix("reg_")
    df_15m_all = df_15m_all.join(feat_15m_reg, how="left")
    del feat_15m_reg; gc.collect()
    df_15m_all = df_15m_all.loc[:, ~df_15m_all.columns.duplicated()]
    log_mem("15m done")

    # Merge
    logger.info("  -> Merging multi-timeframe...")
    combined = merge_multi_timeframe(df_1m_all, df_5m_all, df_15m_all, df_5m)
    del df_1m_all, df_5m_all, df_15m_all; gc.collect()
    combined = combined.loc[:, ~combined.columns.duplicated()]

    # NO truncation
    logger.info(f"  -> FULL: {len(combined):,} rows × {combined.shape[1]} cols | "
                f"{combined.memory_usage(deep=True).sum()/1e6:.0f} MB")
    log_mem("features END")
    return combined

_tm.build_full_feature_matrix = _patched_build

# Redirect select_features output to models_v2/
_orig_select = _tm.select_features
def _patched_select(X_train, y_train, X_val, n_features=80):
    X_f, V_f, feats = _orig_select(X_train, y_train, X_val, n_features=n_features)
    joblib.dump(feats, OUTPUT_DIR / "feature_names.joblib")
    return X_f, V_f, feats
_tm.select_features = _patched_select

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Load FULL Data
# ══════════════════════════════════════════════════════════════════════════════

def load_full_ohlcv(timeframe: str) -> pd.DataFrame:
    from utils.data_loader import _normalize_columns, _parse_timestamps, _validate_ohlcv
    path = Path("data") / f"btc_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    logger.info(f"Loading FULL {timeframe} from {path}")
    df = pd.read_parquet(path)
    df = _normalize_columns(df)
    df = _parse_timestamps(df)
    df = _validate_ohlcv(df, name=timeframe)
    # Downcast OHLCV to float32 immediately
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = df[c].astype(np.float32)
    logger.info(f"  {len(df):,} rows | {df.index[0]} → {df.index[-1]}")
    return df

def load_all_full_data():
    from utils.data_loader import resample_to_15m
    df_1m = load_full_ohlcv("1m"); force_gc("1m loaded")
    df_5m = load_full_ohlcv("5m"); force_gc("5m loaded")
    try:
        df_15m = load_full_ohlcv("15m")
    except (FileNotFoundError, ValueError):
        logger.info("15m not found — resampling from 1m...")
        df_15m = resample_to_15m(df_1m)
    force_gc("15m loaded")

    logger.info("Forward-filling 1m/15m onto 5m index...")
    df_1m_a = df_1m.reindex(df_5m.index, method="ffill").ffill().bfill()
    del df_1m; gc.collect()
    df_15m_a = df_15m.reindex(df_5m.index, method="ffill").ffill().bfill()
    del df_15m; gc.collect()

    logger.info(f"  5m base: {len(df_5m):,} | 1m→5m: {len(df_1m_a):,} | 15m→5m: {len(df_15m_a):,}")
    force_gc("alignment done")
    return df_1m_a, df_5m, df_15m_a

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2–4: Build, Clean, Train
# ══════════════════════════════════════════════════════════════════════════════

def step_build_features(df_1m, df_5m, df_15m, regime_detector):
    logger.info("=" * 60)
    logger.info("STEP 2: Building features (FULL)")
    logger.info("=" * 60)

    # ── RESUME: load cached feature matrix if available ────────────────────
    if FEATURE_CACHE.exists():
        logger.info(f"✅ Loading CACHED feature matrix from {FEATURE_CACHE}")
        fm = pd.read_parquet(FEATURE_CACHE)
        # Ensure sentiment cols exist
        for col in SENTIMENT_COLS:
            if col not in fm.columns:
                fm[col] = np.float32(0.0)
        fm = fm.astype(np.float32, copy=False)
        logger.info(f"  Loaded: {fm.shape[0]:,} × {fm.shape[1]} | "
                    f"{fm.memory_usage(deep=True).sum()/1e6:.0f} MB")
        log_mem("features CACHED")
        return fm

    # ── First run: build from scratch ─────────────────────────────────────
    logger.info("Building features from scratch (will cache for resume)...")
    from models.train_models import build_full_feature_matrix
    fm = build_full_feature_matrix(df_1m, df_5m, df_15m, regime_detector)
    for col in SENTIMENT_COLS:
        fm[col] = np.float32(0.0)

    # Save cache for future resume
    logger.info(f"💾 Saving feature cache to {FEATURE_CACHE}...")
    fm.to_parquet(FEATURE_CACHE)
    logger.info(f"Feature matrix: {fm.shape[0]:,} × {fm.shape[1]}")
    force_gc("features built + cached")
    return fm

def _run_resumable_cv(X_clean, y_clean, n_splits=5, n_features=50):
    """
    Walk-Forward CV with per-fold checkpointing.
    If a previous run crashed, resumes from the last completed fold.
    """
    from models.train_models import (
        WalkForwardCV, select_features, train_base_models,
        calibrate_model, build_ensemble,
    )
    from sklearn.metrics import roc_auc_score

    # ── Load checkpoint ───────────────────────────────────────────────────
    start_fold = 0
    fold_results = []
    all_oos_preds = []
    all_oos_labels = []

    if CV_CHECKPOINT.exists():
        with open(CV_CHECKPOINT, "r") as f:
            ckpt = json.load(f)
        start_fold = ckpt.get("last_completed_fold", -1) + 1
        logger.info(f"✅ RESUMING from fold {start_fold} (folds 0-{start_fold-1} cached)")

        # Load cached fold results
        for i in range(start_fold):
            fr_path = CV_FOLDS_DIR / f"fold_{i}_result.json"
            oos_path = CV_FOLDS_DIR / f"fold_{i}_oos.parquet"
            lbl_path = CV_FOLDS_DIR / f"fold_{i}_labels.parquet"
            if fr_path.exists() and oos_path.exists() and lbl_path.exists():
                with open(fr_path) as f:
                    fold_results.append(json.load(f))
                all_oos_preds.append(pd.read_parquet(oos_path))
                all_oos_labels.append(pd.read_parquet(lbl_path).squeeze())
                logger.info(f"  Loaded cached fold {i}")
            else:
                logger.warning(f"  ⚠ Missing cache for fold {i}, restarting from 0")
                start_fold = 0
                fold_results = []
                all_oos_preds = []
                all_oos_labels = []
                break
    else:
        logger.info("No checkpoint found — starting from fold 0")

    # ── Run remaining folds ───────────────────────────────────────────────
    cv = WalkForwardCV(n_splits=n_splits)
    all_splits = list(cv.split(X_clean))

    for fold_idx, (train_idx, test_idx) in enumerate(all_splits):
        if fold_idx < start_fold:
            continue  # Already completed

        fold_start = time.time()
        logger.info(f"\n{'─'*40}")
        logger.info(f"FOLD {fold_idx + 1}/{len(all_splits)} "
                    f"(train: {len(train_idx):,}, test: {len(test_idx):,})")
        logger.info(f"{'─'*40}")
        log_mem(f"fold {fold_idx} start")

        X_tr_full = X_clean.iloc[train_idx]
        y_tr_full = y_clean.iloc[train_idx]
        X_test = X_clean.iloc[test_idx]
        y_test = y_clean.iloc[test_idx]

        calib_size = max(int(len(X_tr_full) * 0.1), 100)
        X_tr = X_tr_full.iloc[:-calib_size]
        y_tr = y_tr_full.iloc[:-calib_size]
        X_cal = X_tr_full.iloc[-calib_size:]
        y_cal = y_tr_full.iloc[-calib_size:]

        X_tr_sel, X_cal_sel, sel_features = select_features(
            X_tr, y_tr, X_cal, n_features=n_features
        )
        X_test_sel = X_test[sel_features]

        base_models = train_base_models(X_tr_sel, y_tr)

        calibrated_models = {}
        for name, m in base_models.items():
            calibrated_models[name] = calibrate_model(m, X_cal_sel, y_cal, method="isotonic")
        del base_models

        ensemble = build_ensemble(calibrated_models, X_tr_sel, y_tr, X_cal_sel, y_cal)

        xgb_proba = calibrated_models["xgboost"].predict_proba(X_test_sel)[:, 1]
        lgb_proba = calibrated_models["lightgbm"].predict_proba(X_test_sel)[:, 1]
        ens_proba = ensemble.predict_proba(X_test_sel)[:, 1]

        xgb_auc = roc_auc_score(y_test, xgb_proba)
        lgb_auc = roc_auc_score(y_test, lgb_proba)
        ens_auc = roc_auc_score(y_test, ens_proba)

        fold_oos = X_test_sel.copy()
        fold_oos["ens_prob"] = ens_proba
        all_oos_preds.append(fold_oos)
        all_oos_labels.append(y_test)

        result = {
            "fold": fold_idx + 1,
            "train_start": int(train_idx[0]),
            "train_end": int(train_idx[-1]),
            "test_start": int(test_idx[0]),
            "test_end": int(test_idx[-1]),
            "xgb_auc": float(xgb_auc),
            "lgb_auc": float(lgb_auc),
            "ens_auc": float(ens_auc),
        }
        fold_results.append(result)

        elapsed = time.time() - fold_start
        logger.info(f"  Fold {fold_idx+1}: XGB={xgb_auc:.4f} LGB={lgb_auc:.4f} "
                    f"ENS={ens_auc:.4f} | {elapsed:.0f}s")

        # ── CHECKPOINT: save fold results ──────────────────────────────────
        with open(CV_FOLDS_DIR / f"fold_{fold_idx}_result.json", "w") as f:
            json.dump(result, f, indent=2)
        fold_oos.to_parquet(CV_FOLDS_DIR / f"fold_{fold_idx}_oos.parquet")
        pd.DataFrame(y_test).to_parquet(CV_FOLDS_DIR / f"fold_{fold_idx}_labels.parquet")

        with open(CV_CHECKPOINT, "w") as f:
            json.dump({"last_completed_fold": fold_idx, "total_folds": len(all_splits)}, f)
        logger.info(f"  💾 Checkpoint saved: fold {fold_idx}")

        # Memory cleanup
        del X_tr_full, y_tr_full, X_test, y_test, X_tr, y_tr, X_cal, y_cal
        del X_tr_sel, X_cal_sel, X_test_sel, calibrated_models, ensemble, fold_oos
        gc.collect()
        log_mem(f"fold {fold_idx} end")

    return fold_results, pd.concat(all_oos_preds), pd.concat(all_oos_labels)


def step_train(df_5m, feature_matrix):
    logger.info("=" * 60)
    logger.info("STEP 3: Training (FULL data, resumable)")
    logger.info("=" * 60)
    log_mem("train START")

    from utils.data_loader import create_target
    from models.train_models import (
        assert_no_lookahead, select_features,
        train_base_models, calibrate_model, build_ensemble,
    )
    import lightgbm as lgb

    # Target
    target = create_target(df_5m, forward_periods=1, threshold_pct=TARGET_THRESHOLD_PCT)

    # Align
    aligned = feature_matrix.loc[feature_matrix.index.isin(df_5m.index)]
    target_aligned = target.reindex(aligned.index)
    aligned = aligned.iloc[:-1]
    target_aligned = target_aligned.iloc[:-1]

    # Clean
    X = clean_features_safe(aligned)
    del aligned; force_gc("after clean_features")

    assert_no_lookahead(X, target_aligned)

    valid_mask = target_aligned.notna()
    X_clean = X[valid_mask]
    y_clean = target_aligned[valid_mask]

    n_up = (y_clean == 1).sum()
    n_down = (y_clean == 0).sum()
    n_skip = (~valid_mask).sum()
    logger.info(f"Samples: {len(X_clean):,} | UP: {n_up:,} ({n_up/len(y_clean)*100:.1f}%) | "
                f"DOWN: {n_down:,} ({n_down/len(y_clean)*100:.1f}%) | Skip: {n_skip:,}")
    log_mem("pre-CV")

    # ── RESUMABLE Walk-Forward CV ─────────────────────────────────────────
    fold_results, X_oos, y_oos = _run_resumable_cv(
        X_clean, y_clean, n_splits=5, n_features=MAX_FEATURES
    )
    mean_auc = np.mean([r["ens_auc"] for r in fold_results])
    std_auc = np.std([r["ens_auc"] for r in fold_results])
    logger.info(f"CV: AUC = {mean_auc:.4f} ± {std_auc:.4f}")
    for r in fold_results:
        logger.info(f"  Fold {r['fold']}: XGB={r['xgb_auc']:.4f} LGB={r['lgb_auc']:.4f} ENS={r['ens_auc']:.4f}")
    if mean_auc < 0.52:
        logger.warning("⚠ LOW AUC")
    force_gc("post-CV")

    # Final training
    logger.info("Final model training on 90% data...")
    sp = int(len(X_clean) * 0.9)
    X_train_full = X_clean.iloc[:sp]
    y_train_full = y_clean.iloc[:sp]

    cs = max(int(len(X_train_full) * 0.1), 200)
    X_tr = X_train_full.iloc[:-cs]; y_tr = y_train_full.iloc[:-cs]
    X_cal = X_train_full.iloc[-cs:]; y_cal = y_train_full.iloc[-cs:]

    X_tr_sel, X_cal_sel, final_features = select_features(X_tr, y_tr, X_cal, n_features=MAX_FEATURES)
    force_gc("post-select")

    with parallel_backend("threading"):
        base_models = train_base_models(X_tr_sel, y_tr)
    force_gc("post-base-train")

    calibrated = {}
    for name, m in base_models.items():
        calibrated[name] = calibrate_model(m, X_cal_sel, y_cal, method="isotonic")
        joblib.dump(calibrated[name], OUTPUT_DIR / f"{name}_model.joblib")
    del base_models; force_gc("post-calibrate")

    # Ensemble
    logger.info("Building ensemble...")
    X_ho = X_clean.iloc[sp:]
    y_ho = y_clean.iloc[sp:]
    X_ho_sel = X_ho[final_features]
    ensemble = build_ensemble(calibrated, X_tr_sel, y_tr, X_cal_sel, y_cal,
                              X_stack_holdout=X_ho_sel, y_stack_holdout=y_ho)

    # Save
    joblib.dump(ensemble, OUTPUT_DIR / "ensemble_model.joblib")
    joblib.dump(ensemble, OUTPUT_DIR / "model.pkl")
    force_gc("post-ensemble")

    # Calibration check
    ho_proba = ensemble.predict_proba(X_ho_sel)[:, 1]
    _log_cal(ho_proba, y_ho)

    # Meta model
    oos_correct = ((X_oos["ens_prob"] >= 0.5).astype(int) == y_oos).astype(int)
    meta = lgb.LGBMClassifier(n_estimators=100, class_weight="balanced", verbose=-1)
    meta.fit(X_oos, oos_correct.values)
    joblib.dump(meta, OUTPUT_DIR / "meta_model.joblib")

    joblib.dump(final_features, OUTPUT_DIR / "feature_names.joblib")
    joblib.dump(list(X.columns), OUTPUT_DIR / "clean_feature_columns.joblib")

    # Scaler
    lr = calibrated.get("logistic_regression")
    saved = False
    if lr and hasattr(lr, "base") and hasattr(lr.base, "scaler"):
        joblib.dump(lr.base.scaler, OUTPUT_DIR / "scaler.pkl"); saved = True
    if not saved:
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler(); sc.fit(X_tr_sel)
        joblib.dump(sc, OUTPUT_DIR / "scaler.pkl")

    force_gc("train DONE")
    return {"models": calibrated, "ensemble": ensemble, "features": final_features,
            "fold_results": fold_results, "mean_auc": mean_auc}

def _log_cal(proba, y_true):
    bins = [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0]
    y = y_true.values
    logger.info("Calibration Quality:")
    for i in range(len(bins)-1):
        m = (proba >= bins[i]) & (proba < bins[i+1])
        c = m.sum()
        if c < 10: continue
        pm, am = proba[m].mean(), y[m].mean()
        logger.info(f"  [{bins[i]:.2f}-{bins[i+1]:.2f}) n={c:6d} pred={pm:.3f} actual={am:.3f} gap={abs(pm-am):.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("=" * 60)
    logger.info("BTC FULL DATA RETRAIN (Resumable + Memory-Optimized)")
    logger.info(f"System RAM: {psutil.virtual_memory().total/1e9:.1f} GB")
    logger.info("Output: models_v2/ (models/ untouched)")
    logger.info("=" * 60)
    t0 = time.time()

    # ══════════════════════════════════════════════════════════════════════
    # RESUME STATE DETECTION
    # ══════════════════════════════════════════════════════════════════════
    SKIP_FEATURES = FEATURE_CACHE.exists()
    rd_path = OUTPUT_DIR / "regime_detector.joblib"
    SKIP_REGIME = rd_path.exists() and SKIP_FEATURES
    SKIP_DATA_1m_15m = SKIP_FEATURES  # Only need 5m when features cached
    resume_fold = -1
    if CV_CHECKPOINT.exists():
        with open(CV_CHECKPOINT) as f:
            resume_fold = json.load(f).get("last_completed_fold", -1)

    # ── Print status table ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  PIPELINE STATUS")
    print(f"{'─'*60}")
    print(f"  Load 1m/15m data:   {'⏭ SKIP' if SKIP_DATA_1m_15m else '▶ RUN'}")
    print(f"  Load 5m data:       ▶ RUN (always needed)")
    print(f"  Regime detector:    {'⏭ SKIP (cached)' if SKIP_REGIME else '▶ RUN'}")
    print(f"  Feature building:   {'⏭ SKIP (cached)' if SKIP_FEATURES else '▶ RUN'}")
    print(f"  Walk-Forward CV:    {'⏭ Resume from fold ' + str(resume_fold + 1) if resume_fold >= 0 else '▶ RUN (all folds)'}")
    print(f"  Final training:     ▶ RUN")
    print(f"{'='*60}\n")

    log_mem("STARTUP")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Load data (skip 1m/15m if features cached)
    # ══════════════════════════════════════════════════════════════════════
    if SKIP_DATA_1m_15m:
        logger.info("⏭ SKIP 1m/15m loading (features cached)")
        logger.info("Loading only 5m data (needed for target creation)...")
        df_5m = load_full_ohlcv("5m")
        df_1m = None
        df_15m = None
        force_gc("5m loaded (cache mode)")
    else:
        logger.info("▶ Loading ALL data (1m + 5m + 15m)...")
        df_1m, df_5m, df_15m = load_all_full_data()
        force_gc("data loaded")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2a: Regime detector (skip if cached)
    # ══════════════════════════════════════════════════════════════════════
    if SKIP_REGIME:
        logger.info("⏭ SKIP regime fitting (loading cached model)")
        rd = joblib.load(rd_path)
    else:
        from features.regime_detection import RegimeDetector
        logger.info("▶ Fitting regime detector...")
        rd = RegimeDetector(n_states=3)
        rd.fit(df_5m.iloc[:int(len(df_5m) * 0.9)])
        rd.save(str(rd_path))
        logger.info("💾 Saved regime detector")
    force_gc("regime done")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2b: Features (skip if cached)
    # ══════════════════════════════════════════════════════════════════════
    if SKIP_FEATURES:
        logger.info("⏭ SKIP feature building (loading cached matrix)")
        fm = pd.read_parquet(FEATURE_CACHE)
        for col in SENTIMENT_COLS:
            if col not in fm.columns:
                fm[col] = np.float32(0.0)
        fm = fm.astype(np.float32, copy=False)
        logger.info(f"  Loaded: {fm.shape[0]:,} × {fm.shape[1]} | "
                    f"{fm.memory_usage(deep=True).sum()/1e6:.0f} MB")
    else:
        logger.info("▶ Building features from scratch...")
        fm = step_build_features(df_1m, df_5m, df_15m, rd)

    # Free everything we no longer need
    del df_1m, df_15m, rd
    force_gc("features ready → jumping to STEP 3")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Train (with CV fold resume)
    # ══════════════════════════════════════════════════════════════════════
    results = step_train(df_5m, fm)
    del fm; force_gc("training complete")

    # ── Clear checkpoints on success ──────────────────────────────────────
    if CV_CHECKPOINT.exists():
        os.remove(CV_CHECKPOINT)
        logger.info("🗑️ Cleared CV checkpoint (training complete)")

    # Report
    report = {
        "timestamp": pd.Timestamp.now().isoformat(), "version": "v2-full-memopt",
        "mean_auc": results["mean_auc"], "n_features": len(results["features"]),
        "n_models": len(results["models"]), "output_dir": str(OUTPUT_DIR),
        "train_range": f"{df_5m.index[0]} → {df_5m.index[-1]}",
        "total_rows": len(df_5m), "folds": results["fold_results"],
    }
    with open("logs/training_report_v2.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ✅ TRAINING COMPLETE — FULL DATA")
    print(f"{'='*60}")
    print(f"  TRAIN RANGE: {df_5m.index[0]} → {df_5m.index[-1]}")
    print(f"  TOTAL ROWS:  {len(df_5m):,}")
    print(f"  Mean AUC:    {results['mean_auc']:.4f}")
    print(f"  Features:    {len(results['features'])}")
    print(f"  Time:        {elapsed/60:.1f} minutes")
    print(f"  RAM peak:    {psutil.virtual_memory().percent}%")
    print(f"{'─'*60}")
    print(f"  models_v2/model.pkl")
    print(f"  models_v2/ensemble_model.joblib")
    print(f"  models_v2/feature_names.joblib")
    print(f"  models_v2/scaler.pkl")
    print(f"{'─'*60}")
    print(f"  Compare: python compare_models.py")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
