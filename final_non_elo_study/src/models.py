"""Matched 3-regime x 2-family walk-forward modeling, inner time-decay CV, and diagnostics.

Evaluates 6 primary models across 8 expanding outer folds (2018/19-2025/26, N=3,040,
training start 2012/13, strict 40-day forecast-freeze cutoff):
  - Regimes: MAIN_NO_ELO (54), CLEAN_NO_ELO_NO_PR (50), BENCH_ELO_ONLY (6)
  - Families: LR (Winsorized multinomial LogisticRegression), GBDT (HistGradientBoostingClassifier)
  - Baselines: FRQ (Laplace-smoothed empirical frequency), UNI (uniform 1/3)

Inner chronological CV strictly inside each outer training split tunes:
  - Feature-level xG half-life h_feat in {60, 120, 180, 365} days (None for BENCH_ELO_ONLY)
  - Sample-level exponential recency H_sample in {2.0, 3.0, 4.0, inf} seasons
  - Model regularization (LR C; GBDT max_depth, min_samples_leaf, l2_regularization)

Also runs a matched 0-day vs 40-day forecast-horizon diagnostic.
"""

from __future__ import annotations

import os

# Avoid OpenMP oversubscription when running parallel workers on multi-core Windows
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    CLASSES,
    COMMON_START_SEASON,
    EVAL_START_SEASON,
    IDX_TO_CLASS,
    LEAD_DAYS,
    OUTPUT_DIR,
    RANDOM_SEED,
    assert_no_odds_columns,
    ensure_dirs,
    season_start_year,
)
from src.eval import (
    diebold_mariano_ttest,
    encode_outcomes,
    evaluate_predictions,
    iter_expanding_season_splits,
    log_loss_per_match,
    paired_block_bootstrap,
    predict_frq,
    predict_uni,
    rps_per_match,
    rps_score,
    validate_probs,
)
from src.features import (
    DEFAULT_HALF_LIVES,
    REGIME_FEATURES,
    assert_regime_isolation,
    load_all_raw_inputs,
    precompute_halflife_datasets,
)

# ---------------------------------------------------------------------------
# Constants & grids
# ---------------------------------------------------------------------------

REGIME_ORDER: tuple[str, ...] = (
    "MAIN_NO_ELO",
    "CLEAN_NO_ELO_NO_PR",
    "BENCH_ELO_ONLY",
)
FAMILY_ORDER: tuple[str, ...] = ("LR", "GBDT")

SAMPLE_HALF_LIVES: tuple[float, ...] = (2.0, 3.0, 4.0, float("inf"))
LR_C_GRID: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0)
GBDT_DEPTH_GRID: tuple[int, ...] = (2, 3)
GBDT_LEAF_GRID: tuple[int, ...] = (20, 40)
GBDT_L2_GRID: tuple[float, ...] = (1.0, 10.0, 30.0)
GBDT_LEARNING_RATE: float = 0.04
GBDT_MAX_ITER: int = 150
GBDT_MAX_BINS: int = 127

N_JOBS: int = max(1, min(12, (os.cpu_count() or 4) - 2))


# ---------------------------------------------------------------------------
# Custom Transformer & Pipeline Builders
# ---------------------------------------------------------------------------

class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip feature values elementwise to [low, high] (default [-4.0, 4.0])."""

    def __init__(self, low: float = -4.0, high: float = 4.0) -> None:
        self.low = low
        self.high = high

    def fit(self, X: Any, y: Any = None) -> "Winsorizer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.low, self.high)


def make_lr_pipeline(C: float = 0.1) -> Pipeline:
    """Standardized, Winsorized multinomial LogisticRegression (sklearn 1.9+ safe)."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("winsor", Winsorizer(-4.0, 4.0)),
            (
                "clf",
                LogisticRegression(
                    C=float(C),
                    max_iter=3000,
                    solver="lbfgs",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def make_gbdt_pipeline(
    max_depth: int = 3,
    min_samples_leaf: int = 20,
    l2_regularization: float = 10.0,
    learning_rate: float = GBDT_LEARNING_RATE,
    max_iter: int = GBDT_MAX_ITER,
    max_bins: int = GBDT_MAX_BINS,
) -> Pipeline:
    """Depth-limited HistGradientBoostingClassifier pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=int(max_depth),
                    min_samples_leaf=int(min_samples_leaf),
                    l2_regularization=float(l2_regularization),
                    learning_rate=float(learning_rate),
                    max_iter=int(max_iter),
                    max_bins=int(max_bins),
                    random_state=RANDOM_SEED,
                    early_stopping=False,
                ),
            ),
        ]
    )


def make_model_pipeline(model_family: str, hyperparams: dict[str, Any]) -> Pipeline:
    """Factory creating LR or GBDT pipeline from a hyperparameter dictionary."""
    if model_family == "LR":
        return make_lr_pipeline(C=float(hyperparams["C"]))
    if model_family == "GBDT":
        return make_gbdt_pipeline(
            max_depth=int(hyperparams["max_depth"]),
            min_samples_leaf=int(hyperparams["min_samples_leaf"]),
            l2_regularization=float(hyperparams["l2_regularization"]),
        )
    raise ValueError(f"Unknown model_family: {model_family!r}")


def serialize_h_sample(val: float) -> float | str:
    """JSON-safe representation of H_sample (never writes non-standard Infinity)."""
    return "inf" if np.isinf(val) else float(val)


def parse_h_sample(val: Any) -> float:
    """Parse H_sample from float, None, or 'inf'."""
    if val is None or (isinstance(val, str) and val.lower() == "inf"):
        return float("inf")
    return float(val)


def compute_sample_weights(
    train_dates: pd.Series | np.ndarray,
    ref_date: pd.Timestamp,
    h_sample: float,
) -> np.ndarray:
    """Compute exponential recency weights 2 ** (-age_years / H_sample) (Pandas 3.0 safe)."""
    n = len(train_dates)
    if np.isinf(h_sample):
        return np.ones(n, dtype=np.float64)
    dt_series = pd.to_datetime(pd.Series(train_dates)).reset_index(drop=True)
    ref_ts = pd.Timestamp(ref_date)
    age_days = np.maximum(0.0, (ref_ts - dt_series).dt.days.to_numpy(dtype=np.float64))
    age_years = age_days / 365.25
    return np.power(2.0, -age_years / float(h_sample))


def predict_proba_ordered(pipe: Pipeline, X: np.ndarray) -> np.ndarray:
    """Predict calibrated probabilities strictly ordered as [p_H, p_D, p_A] = classes [0, 1, 2]."""
    raw_p = pipe.predict_proba(X)
    clf = pipe.named_steps["clf"]
    classes = list(clf.classes_)
    if classes == [0, 1, 2]:
        return validate_probs(raw_p, n_expected=len(X))
    out = np.zeros((len(X), 3), dtype=np.float64)
    for col_idx, cls_val in enumerate(classes):
        out[:, int(cls_val)] = raw_p[:, col_idx]
    return validate_probs(out, n_expected=len(X))


def fit_and_predict(
    model_family: str,
    hyperparams: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    sample_weight: np.ndarray,
) -> np.ndarray:
    """Fit model pipeline with clf__sample_weight and return ordered [p_H, p_D, p_A]."""
    pipe = make_model_pipeline(model_family, hyperparams)
    pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)
    return predict_proba_ordered(pipe, X_val)


# ---------------------------------------------------------------------------
# Inner Chronological CV Splits & Tuning
# ---------------------------------------------------------------------------

def build_inner_temporal_splits(
    dates: pd.Series,
    seasons: pd.Series,
    outer_tr_idx: np.ndarray,
    lead_days: int = LEAD_DAYS,
    n_inner_seasons: int = 3,
) -> list[tuple[str, np.ndarray, np.ndarray, pd.Timestamp]]:
    """Build inner chronological expanding folds strictly inside outer_tr_idx.

    Uses the last ``n_inner_seasons`` (default 3) of ``outer_tr_idx`` as inner
    validation seasons, enforcing ``inner_train_date <= inner_val_min - lead_days``.
    """
    tr_seasons = seasons.iloc[outer_tr_idx]
    unique_tr_seasons = sorted(tr_seasons.unique(), key=season_start_year)
    if len(unique_tr_seasons) <= n_inner_seasons:
        raise AssertionError(
            f"Not enough training seasons ({len(unique_tr_seasons)}) for {n_inner_seasons} inner folds."
        )
    inner_val_seasons = unique_tr_seasons[-n_inner_seasons:]
    outer_dates = dates.iloc[outer_tr_idx]
    outer_season_yrs = tr_seasons.map(season_start_year).to_numpy(dtype=np.int64)

    inner_splits: list[tuple[str, np.ndarray, np.ndarray, pd.Timestamp]] = []
    for s_in in inner_val_seasons:
        s_yr = season_start_year(s_in)
        val_local = np.flatnonzero(outer_season_yrs == s_yr)
        val_global = outer_tr_idx[val_local]
        val_min_dt = pd.Timestamp(dates.iloc[val_global].min())
        cutoff_dt = val_min_dt - pd.Timedelta(days=int(lead_days))

        tr_local = np.flatnonzero(
            (outer_season_yrs < s_yr) & (outer_dates <= cutoff_dt).to_numpy()
        )
        tr_global = outer_tr_idx[tr_local]
        if len(tr_global) == 0:
            raise AssertionError(f"Empty inner training split for inner season {s_in}")
        if pd.Timestamp(dates.iloc[tr_global].max()) > cutoff_dt:
            raise AssertionError(f"Inner CV temporal violation on inner season {s_in}")
        inner_splits.append((s_in, tr_global, val_global, cutoff_dt))
    return inner_splits


def _eval_candidate_inner_cv(
    model_family: str,
    hyperparams: dict[str, Any],
    h_feat: float | None,
    h_sample: float,
    X_full: np.ndarray,
    y_all: np.ndarray,
    dates_all: pd.Series,
    inner_splits: list[tuple[str, np.ndarray, np.ndarray, pd.Timestamp]],
) -> dict[str, Any]:
    """Evaluate a single (h_feat, H_sample, hyperparams) candidate on inner temporal CV."""
    fold_y: list[np.ndarray] = []
    fold_p: list[np.ndarray] = []
    for _s_in, in_tr, in_va, in_cutoff in inner_splits:
        sw = compute_sample_weights(dates_all.iloc[in_tr], in_cutoff, h_sample)
        probs = fit_and_predict(
            model_family=model_family,
            hyperparams=hyperparams,
            X_train=X_full[in_tr],
            y_train=y_all[in_tr],
            X_val=X_full[in_va],
            sample_weight=sw,
        )
        fold_y.append(y_all[in_va])
        fold_p.append(probs)

    y_cat = np.concatenate(fold_y)
    p_cat = np.vstack(fold_p)
    score = rps_score(y_cat, p_cat)
    ll = float(np.mean(log_loss_per_match(y_cat, p_cat)))
    return {
        "h_feat": h_feat,
        "h_sample": h_sample,
        "hyperparams": dict(hyperparams),
        "inner_rps": score,
        "inner_log_loss": ll,
    }


def _select_best_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select candidate minimizing inner_rps (tie-break: inner_log_loss)."""
    return min(results, key=lambda r: (r["inner_rps"], r["inner_log_loss"]))


def tune_outer_fold(
    regime: str,
    model_family: str,
    X_by_hl: dict[float, np.ndarray],
    y_all: np.ndarray,
    dates_all: pd.Series,
    inner_splits: list[tuple[str, np.ndarray, np.ndarray, pd.Timestamp]],
    default_hl: float = 180.0,
    n_jobs: int = N_JOBS,
) -> dict[str, Any]:
    """Tune (h_feat, H_sample, hyperparams) strictly inside inner temporal CV."""
    uses_xg = regime != "BENCH_ELO_ONLY"
    hl_candidates: list[float | None] = (
        [float(h) for h in sorted(X_by_hl.keys())] if uses_xg else [None]
    )

    if model_family == "LR":
        # Exhaustive Cartesian grid: h_feat x H_sample x C (very fast)
        tasks: list[tuple[float | None, float, dict[str, Any]]] = []
        for hf in hl_candidates:
            for hs in SAMPLE_HALF_LIVES:
                for c_val in LR_C_GRID:
                    tasks.append((hf, hs, {"C": float(c_val)}))

        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_eval_candidate_inner_cv)(
                model_family="LR",
                hyperparams=hp,
                h_feat=hf,
                h_sample=hs,
                X_full=X_by_hl[hf if hf is not None else default_hl],
                y_all=y_all,
                dates_all=dates_all,
                inner_splits=inner_splits,
            )
            for hf, hs, hp in tasks
        )
        return _select_best_candidate(results)

    if model_family == "GBDT":
        # Stage 1: tune (h_feat, H_sample) at balanced regularized depth-3 GBDT
        base_hp = {"max_depth": 3, "min_samples_leaf": 20, "l2_regularization": 10.0}
        s1_tasks = [(hf, hs, base_hp) for hf in hl_candidates for hs in SAMPLE_HALF_LIVES]
        s1_results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_eval_candidate_inner_cv)(
                model_family="GBDT",
                hyperparams=hp,
                h_feat=hf,
                h_sample=hs,
                X_full=X_by_hl[hf if hf is not None else default_hl],
                y_all=y_all,
                dates_all=dates_all,
                inner_splits=inner_splits,
            )
            for hf, hs, hp in s1_tasks
        )
        best_s1 = _select_best_candidate(s1_results)
        best_hf = best_s1["h_feat"]
        best_hs = best_s1["h_sample"]

        # Stage 2: tune (max_depth, min_samples_leaf, l2_regularization) at winning (h_feat*, H_sample*)
        s2_tasks: list[dict[str, Any]] = []
        for md in GBDT_DEPTH_GRID:
            for msl in GBDT_LEAF_GRID:
                for l2 in GBDT_L2_GRID:
                    hp = {"max_depth": int(md), "min_samples_leaf": int(msl), "l2_regularization": float(l2)}
                    if hp != base_hp:
                        s2_tasks.append(hp)

        X_best = X_by_hl[best_hf if best_hf is not None else default_hl]
        s2_results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_eval_candidate_inner_cv)(
                model_family="GBDT",
                hyperparams=hp,
                h_feat=best_hf,
                h_sample=best_hs,
                X_full=X_best,
                y_all=y_all,
                dates_all=dates_all,
                inner_splits=inner_splits,
            )
            for hp in s2_tasks
        )
        return _select_best_candidate([best_s1, *s2_results])

    raise ValueError(f"Unknown model_family: {model_family!r}")


def summarize_consensus_hyperparams(
    per_fold: list[dict[str, Any]],
    model_family: str,
) -> dict[str, Any]:
    """Compute modal/consensus hyperparameters across the 8 outer folds for final refit/ablation."""
    hf_vals = [f["h_feat"] for f in per_fold]
    hs_vals = [f["H_sample"] for f in per_fold]

    hf_mode = Counter(hf_vals).most_common(1)[0][0]
    hs_mode = Counter(hs_vals).most_common(1)[0][0]

    out: dict[str, Any] = {
        "h_feat": hf_mode,
        "H_sample": hs_mode,
    }
    if model_family == "LR":
        c_vals = [float(f["hyperparams"]["C"]) for f in per_fold]
        c_mode = Counter(c_vals).most_common(1)[0][0]
        out["hyperparams"] = {"C": float(c_mode)}
    elif model_family == "GBDT":
        hp_tuples = [
            (
                int(f["hyperparams"]["max_depth"]),
                int(f["hyperparams"]["min_samples_leaf"]),
                float(f["hyperparams"]["l2_regularization"]),
            )
            for f in per_fold
        ]
        md, msl, l2 = Counter(hp_tuples).most_common(1)[0][0]
        out["hyperparams"] = {
            "max_depth": md,
            "min_samples_leaf": msl,
            "l2_regularization": l2,
        }
    return out


# ---------------------------------------------------------------------------
# Full 8-Fold Evaluation Engine
# ---------------------------------------------------------------------------

def run_walk_forward_models(
    ds_map: dict[float, dict[str, pd.DataFrame]],
    lead_days: int = LEAD_DAYS,
    fixed_hyperparams_by_model: dict[str, list[dict[str, Any]]] | None = None,
    n_jobs: int = N_JOBS,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all 6 regime x family models + FRQ + UNI across the 8 expanding outer folds."""
    assert_regime_isolation()
    default_hl = 180.0 if 180.0 in ds_map else sorted(ds_map.keys())[0]
    ref_study = ds_map[default_hl]["study_df"].reset_index(drop=True)
    assert_no_odds_columns(ref_study, context="run_walk_forward_models:study")

    dates_all = pd.to_datetime(ref_study["match_date"])
    seasons_all = ref_study["Season"]
    y_all = encode_outcomes(ref_study["FTR"].to_numpy())

    outer_splits = list(
        iter_expanding_season_splits(
            ref_study,
            start_eval_season=EVAL_START_SEASON,
            min_train_season=COMMON_START_SEASON,
            lead_days=lead_days,
        )
    )
    if len(outer_splits) != 8:
        raise AssertionError(f"Expected 8 outer evaluation folds, got {len(outer_splits)}")

    # Pre-build inner splits for each outer fold (when tuning)
    inner_splits_by_fold: dict[str, list[tuple[str, np.ndarray, np.ndarray, pd.Timestamp]]] = {}
    if fixed_hyperparams_by_model is None:
        for season, tr_idx, _va_idx in outer_splits:
            inner_splits_by_fold[season] = build_inner_temporal_splits(
                dates_all, seasons_all, tr_idx, lead_days=lead_days, n_inner_seasons=3
            )

    oof_frames: list[pd.DataFrame] = []
    selected_records: dict[str, Any] = {}

    def _pack_oof(
        va_indices: list[np.ndarray],
        va_probs: list[np.ndarray],
        regime: str,
        model_family: str,
        model_key: str,
    ) -> pd.DataFrame:
        idx_cat = np.concatenate(va_indices)
        p_cat = validate_probs(np.vstack(va_probs), n_expected=len(idx_cat))
        meta = ref_study.iloc[idx_cat][
            ["match_id", "match_date", "Season", "HomeTeam", "AwayTeam", "FTR"]
        ].reset_index(drop=True)
        pred_idx = np.argmax(p_cat, axis=1)
        meta["y_true"] = y_all[idx_cat]
        meta["p_H"] = p_cat[:, 0]
        meta["p_D"] = p_cat[:, 1]
        meta["p_A"] = p_cat[:, 2]
        meta["pred_class"] = [IDX_TO_CLASS[int(k)] for k in pred_idx]
        meta["regime"] = regime
        meta["model_family"] = model_family
        meta["model_key"] = model_key
        return meta

    # 1. Reference Baselines: UNI and FRQ
    uni_idx, uni_p = [], []
    frq_idx, frq_p = [], []
    for _season, tr_idx, va_idx in outer_splits:
        uni_idx.append(va_idx)
        uni_p.append(predict_uni(len(va_idx)))
        frq_idx.append(va_idx)
        frq_p.append(predict_frq(y_all[tr_idx], len(va_idx), alpha=1.0))

    oof_frames.append(_pack_oof(uni_idx, uni_p, "BASELINE", "UNI", "UNI"))
    oof_frames.append(_pack_oof(frq_idx, frq_p, "BASELINE", "FRQ", "FRQ"))

    # 2. All 6 regime x family models
    for regime in REGIME_ORDER:
        feat_cols = list(REGIME_FEATURES[regime])
        X_by_hl: dict[float, np.ndarray] = {
            float(hl): ds["study_df"][feat_cols].to_numpy(dtype=np.float64)
            for hl, ds in ds_map.items()
        }

        for family in FAMILY_ORDER:
            model_key = f"{regime}_{family}"
            t0 = time.perf_counter()
            va_indices: list[np.ndarray] = []
            va_probs: list[np.ndarray] = []
            per_fold_log: list[dict[str, Any]] = []

            for fold_i, (season, tr_idx, va_idx) in enumerate(outer_splits):
                val_min_dt = pd.Timestamp(dates_all.iloc[va_idx].min())
                outer_ref_dt = val_min_dt - pd.Timedelta(days=int(lead_days))

                if fixed_hyperparams_by_model is not None:
                    fspec = fixed_hyperparams_by_model[model_key][fold_i]
                    chosen_hf = fspec["h_feat"]
                    chosen_hs = parse_h_sample(fspec["H_sample"])
                    chosen_hp = dict(fspec["hyperparams"])
                    inner_rps = fspec.get("inner_rps")
                else:
                    best = tune_outer_fold(
                        regime=regime,
                        model_family=family,
                        X_by_hl=X_by_hl,
                        y_all=y_all,
                        dates_all=dates_all,
                        inner_splits=inner_splits_by_fold[season],
                        default_hl=default_hl,
                        n_jobs=n_jobs,
                    )
                    chosen_hf = best["h_feat"]
                    chosen_hs = float(best["h_sample"])
                    chosen_hp = dict(best["hyperparams"])
                    inner_rps = float(best["inner_rps"])

                X_use = X_by_hl[chosen_hf if chosen_hf is not None else default_hl]
                sw = compute_sample_weights(dates_all.iloc[tr_idx], outer_ref_dt, chosen_hs)
                probs = fit_and_predict(
                    model_family=family,
                    hyperparams=chosen_hp,
                    X_train=X_use[tr_idx],
                    y_train=y_all[tr_idx],
                    X_val=X_use[va_idx],
                    sample_weight=sw,
                )
                outer_fold_rps = rps_score(y_all[va_idx], probs)

                va_indices.append(va_idx)
                va_probs.append(probs)
                per_fold_log.append(
                    {
                        "season": season,
                        "n_train": int(len(tr_idx)),
                        "n_val": int(len(va_idx)),
                        "outer_ref_date": str(outer_ref_dt.date()),
                        "h_feat": chosen_hf,
                        "H_sample": serialize_h_sample(chosen_hs),
                        "hyperparams": chosen_hp,
                        "inner_rps": round(float(inner_rps), 6) if inner_rps is not None else None,
                        "outer_rps": round(float(outer_fold_rps), 6),
                    }
                )

            oof_m = _pack_oof(va_indices, va_probs, regime, family, model_key)
            oof_frames.append(oof_m)

            overall_rps = rps_score(oof_m["y_true"].to_numpy(), oof_m[["p_H", "p_D", "p_A"]].to_numpy())
            selected_records[model_key] = {
                "regime": regime,
                "model_family": family,
                "n_features": int(len(feat_cols)),
                "lead_days": int(lead_days),
                "overall_oof_rps": round(float(overall_rps), 6),
                "consensus": summarize_consensus_hyperparams(per_fold_log, family),
                "per_fold": per_fold_log,
            }
            if verbose:
                dt = time.perf_counter() - t0
                cons = selected_records[model_key]["consensus"]
                print(
                    f"[{lead_days:2d}d] {model_key:26s} | OOF RPS={overall_rps:.5f} | "
                    f"consensus(h_feat={cons['h_feat']}, H_sample={cons['H_sample']}, hp={cons['hyperparams']}) | {dt:.1f}s"
                )

    oof_df = pd.concat(oof_frames, ignore_index=True)
    assert_no_odds_columns(oof_df, context="run_walk_forward_models:oof_df")
    return oof_df, selected_records


# ---------------------------------------------------------------------------
# Summary Tables, Season Breakdown, Significance Tests, Horizon Diagnostic
# ---------------------------------------------------------------------------

def build_model_comparison_table(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 8-fold OOF metrics across all models + FRQ + UNI."""
    rows: list[dict[str, Any]] = []
    elo_rps_by_family: dict[str, float] = {}

    model_order = [
        "MAIN_NO_ELO_LR",
        "CLEAN_NO_ELO_NO_PR_LR",
        "BENCH_ELO_ONLY_LR",
        "MAIN_NO_ELO_GBDT",
        "CLEAN_NO_ELO_NO_PR_GBDT",
        "BENCH_ELO_ONLY_GBDT",
        "FRQ",
        "UNI",
    ]
    for mk in model_order:
        sub = oof_df[oof_df["model_key"] == mk]
        if len(sub) == 0:
            continue
        regime = str(sub["regime"].iloc[0])
        family = str(sub["model_family"].iloc[0])
        n_feat = len(REGIME_FEATURES[regime]) if regime in REGIME_FEATURES else 0

        y = sub["y_true"].to_numpy()
        p = sub[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
        metrics = evaluate_predictions(y, p)

        ex_covid = sub[sub["Season"] != "2020/21"]
        rps_ex_covid = rps_score(
            ex_covid["y_true"].to_numpy(),
            ex_covid[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64),
        )

        if regime == "BENCH_ELO_ONLY":
            elo_rps_by_family[family] = float(metrics["rps"])

        rows.append(
            {
                "model_key": mk,
                "regime": regime,
                "model_family": family,
                "n_features": int(n_feat),
                "n_matches": int(metrics["n"]),
                "rps": float(metrics["rps"]),
                "rps_ex_covid": float(rps_ex_covid),
                "log_loss": float(metrics["log_loss"]),
                "ignorance_bits": float(metrics["ignorance"]),
                "brier": float(metrics["brier"]),
                "accuracy": float(metrics["accuracy"]),
                "macro_f1": float(metrics["macro_f1"]),
                "draw_auc": float(metrics["draw_auc"]),
                "draw_f1": float(metrics["draw_f1"]),
                "ece": float(metrics["ece"]),
                "classwise_ece": float(metrics["classwise_ece"]),
            }
        )

    comp = pd.DataFrame(rows)
    comp["delta_rps_vs_elo_same_family"] = [
        float(r["rps"] - elo_rps_by_family[r["model_family"]])
        if r["model_family"] in elo_rps_by_family
        else np.nan
        for _, r in comp.iterrows()
    ]
    assert_no_odds_columns(comp, context="build_model_comparison_table")
    return comp


def build_season_breakdown_table(oof_df: pd.DataFrame) -> pd.DataFrame:
    """Per-season RPS, LogLoss, Brier, Accuracy, ECE for every model + FRQ + UNI."""
    rows: list[dict[str, Any]] = []
    for (mk, season), sub in oof_df.groupby(["model_key", "Season"], sort=True):
        y = sub["y_true"].to_numpy()
        p = sub[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
        m = evaluate_predictions(y, p)
        rows.append(
            {
                "model_key": str(mk),
                "regime": str(sub["regime"].iloc[0]),
                "model_family": str(sub["model_family"].iloc[0]),
                "Season": str(season),
                "n_matches": int(m["n"]),
                "rps": float(m["rps"]),
                "log_loss": float(m["log_loss"]),
                "brier": float(m["brier"]),
                "accuracy": float(m["accuracy"]),
                "ece": float(m["ece"]),
            }
        )
    out = pd.DataFrame(rows).sort_values(["model_key", "Season"]).reset_index(drop=True)
    assert_no_odds_columns(out, context="build_season_breakdown_table")
    return out


def build_significance_tests_table(
    oof_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    block_days: int = 28,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Pairwise HAC Diebold-Mariano + 28-day paired block bootstrap on RPS and LogLoss."""
    # Pre-align match-level losses keyed strictly by sorted match_id
    aligned: dict[str, dict[str, np.ndarray]] = {}
    ref_dates: pd.Series | None = None
    ref_ids: np.ndarray | None = None

    for mk, sub in oof_df.groupby("model_key", sort=False):
        s = sub.sort_values("match_id", kind="mergesort").reset_index(drop=True)
        ids = s["match_id"].to_numpy(dtype=np.int64)
        if ref_ids is None:
            ref_ids = ids
            ref_dates = pd.to_datetime(s["match_date"])
        elif not np.array_equal(ids, ref_ids):
            raise AssertionError(f"match_id misalignment for model {mk}")
        y = s["y_true"].to_numpy()
        p = s[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
        aligned[str(mk)] = {
            "rps": rps_per_match(y, p),
            "log_loss": log_loss_per_match(y, p),
        }

    # Determine best Non-Elo and best Elo dynamically across families
    non_elo_sub = comp_df[comp_df["regime"].isin(["MAIN_NO_ELO", "CLEAN_NO_ELO_NO_PR"])]
    elo_sub = comp_df[comp_df["regime"] == "BENCH_ELO_ONLY"]
    best_non_elo = str(non_elo_sub.sort_values("rps").iloc[0]["model_key"])
    best_elo = str(elo_sub.sort_values("rps").iloc[0]["model_key"])

    raw_pairs: list[tuple[str, str]] = [
        # Same-family regime contrasts
        ("MAIN_NO_ELO_LR", "BENCH_ELO_ONLY_LR"),
        ("CLEAN_NO_ELO_NO_PR_LR", "BENCH_ELO_ONLY_LR"),
        ("MAIN_NO_ELO_LR", "CLEAN_NO_ELO_NO_PR_LR"),
        ("MAIN_NO_ELO_GBDT", "BENCH_ELO_ONLY_GBDT"),
        ("CLEAN_NO_ELO_NO_PR_GBDT", "BENCH_ELO_ONLY_GBDT"),
        ("MAIN_NO_ELO_GBDT", "CLEAN_NO_ELO_NO_PR_GBDT"),
        # Best Non-Elo vs Best Elo across families
        (best_non_elo, best_elo),
        # Cross-family contrasts
        ("MAIN_NO_ELO_LR", "MAIN_NO_ELO_GBDT"),
        ("CLEAN_NO_ELO_NO_PR_LR", "CLEAN_NO_ELO_NO_PR_GBDT"),
        ("BENCH_ELO_ONLY_LR", "BENCH_ELO_ONLY_GBDT"),
        # Every ML model vs FRQ + FRQ vs UNI
        ("MAIN_NO_ELO_LR", "FRQ"),
        ("CLEAN_NO_ELO_NO_PR_LR", "FRQ"),
        ("BENCH_ELO_ONLY_LR", "FRQ"),
        ("MAIN_NO_ELO_GBDT", "FRQ"),
        ("CLEAN_NO_ELO_NO_PR_GBDT", "FRQ"),
        ("BENCH_ELO_ONLY_GBDT", "FRQ"),
        ("FRQ", "UNI"),
    ]

    # Deduplicate preserving order
    pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for a, b in raw_pairs:
        if (a, b) not in seen_pairs and a in aligned and b in aligned:
            pairs.append((a, b))
            seen_pairs.add((a, b))

    rows: list[dict[str, Any]] = []
    for model_a, model_b in pairs:
        for metric in ("rps", "log_loss"):
            la = aligned[model_a][metric]
            lb = aligned[model_b][metric]
            dm = diebold_mariano_ttest(la, lb)
            bb = paired_block_bootstrap(
                la, lb, ref_dates, block_days=block_days, n_boot=n_boot, seed=seed
            )
            rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "n": int(dm["n"]),
                    "mean_a": float(np.mean(la)),
                    "mean_b": float(np.mean(lb)),
                    "mean_diff": float(dm["mean_diff"]),
                    "dm_stat": float(dm["dm_stat"]),
                    "dm_p_value": float(dm["p_value"]),
                    "dm_se": float(dm["se"]),
                    "dm_max_lag": int(dm["max_lag"]),
                    "boot_ci_low": float(bb["ci_low"]),
                    "boot_ci_high": float(bb["ci_high"]),
                    "boot_p_value": float(bb["p_boot"]),
                    "boot_n_blocks": int(bb["n_blocks"]),
                }
            )

    sig_df = pd.DataFrame(rows)
    assert_no_odds_columns(sig_df, context="build_significance_tests_table")
    return sig_df


def build_horizon_diagnostic_table(
    oof_40d: pd.DataFrame,
    oof_0d: pd.DataFrame,
) -> pd.DataFrame:
    """Compare matched lead_days=0 vs lead_days=40 performance across all 6 ML models."""
    rows: list[dict[str, Any]] = []
    for regime in REGIME_ORDER:
        for family in FAMILY_ORDER:
            mk = f"{regime}_{family}"
            s40 = oof_40d[oof_40d["model_key"] == mk].sort_values("match_id", kind="mergesort")
            s0 = oof_0d[oof_0d["model_key"] == mk].sort_values("match_id", kind="mergesort")
            if not np.array_equal(s40["match_id"].to_numpy(), s0["match_id"].to_numpy()):
                raise AssertionError(f"Horizon diagnostic match_id mismatch for {mk}")

            y = s40["y_true"].to_numpy()
            p40 = s40[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
            p0 = s0[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
            m40 = evaluate_predictions(y, p40)
            m0 = evaluate_predictions(y, p0)

            dm = diebold_mariano_ttest(rps_per_match(y, p40), rps_per_match(y, p0))
            rows.append(
                {
                    "model_key": mk,
                    "regime": regime,
                    "model_family": family,
                    "n_matches": int(m40["n"]),
                    "rps_0d": float(m0["rps"]),
                    "rps_40d": float(m40["rps"]),
                    "delta_rps_40d_minus_0d": float(m40["rps"] - m0["rps"]),
                    "log_loss_0d": float(m0["log_loss"]),
                    "log_loss_40d": float(m40["log_loss"]),
                    "delta_log_loss_40d_minus_0d": float(m40["log_loss"] - m0["log_loss"]),
                    "brier_0d": float(m0["brier"]),
                    "brier_40d": float(m40["brier"]),
                    "accuracy_0d": float(m0["accuracy"]),
                    "accuracy_40d": float(m40["accuracy"]),
                    "ece_0d": float(m0["ece"]),
                    "ece_40d": float(m40["ece"]),
                    "dm_stat_40d_vs_0d": float(dm["dm_stat"]),
                    "dm_p_value_40d_vs_0d": float(dm["p_value"]),
                }
            )
    diag = pd.DataFrame(rows)
    assert_no_odds_columns(diag, context="build_horizon_diagnostic_table")
    return diag


def run_all_models_pipeline(
    raw_inputs: dict[str, Any] | None = None,
    ds_map_40d: dict[float, dict[str, pd.DataFrame]] | None = None,
) -> dict[str, Any]:
    """End-to-end execution: build datasets, run 40d tuned CV, 0d horizon diagnostic, save outputs."""
    ensure_dirs()
    assert_regime_isolation()
    t_start = time.perf_counter()

    if raw_inputs is None:
        print("Loading raw cached inputs...")
        raw_inputs = load_all_raw_inputs()

    if ds_map_40d is None:
        print(f"Precomputing 40-day half-life datasets {DEFAULT_HALF_LIVES}...")
        ds_map_40d = precompute_halflife_datasets(
            half_lives=DEFAULT_HALF_LIVES,
            lead_days=LEAD_DAYS,
            raw_inputs=raw_inputs,
        )

    print(f"Running 8-fold walk-forward evaluation at lead_days={LEAD_DAYS} (n_jobs={N_JOBS})...")
    oof_40d, selected_hp = run_walk_forward_models(
        ds_map=ds_map_40d,
        lead_days=LEAD_DAYS,
        fixed_hyperparams_by_model=None,
        n_jobs=N_JOBS,
        verbose=True,
    )

    # Save selected_hyperparams.json
    hp_path = OUTPUT_DIR / "selected_hyperparams.json"
    with open(hp_path, "w", encoding="utf-8") as fh:
        json.dump(selected_hp, fh, indent=2)

    # Save OOF predictions parquet
    oof_path = OUTPUT_DIR / "oof_predictions.parquet"
    assert_no_odds_columns(oof_40d, context="save:oof_predictions.parquet")
    oof_40d.to_parquet(oof_path, index=False)

    # Save model_comparison.csv
    comp_df = build_model_comparison_table(oof_40d)
    comp_path = OUTPUT_DIR / "model_comparison.csv"
    assert_no_odds_columns(comp_df, context="save:model_comparison.csv")
    comp_df.to_csv(comp_path, index=False)

    # Save season_breakdown.csv
    season_df = build_season_breakdown_table(oof_40d)
    season_path = OUTPUT_DIR / "season_breakdown.csv"
    assert_no_odds_columns(season_df, context="save:season_breakdown.csv")
    season_df.to_csv(season_path, index=False)

    # Save significance_tests.csv
    sig_df = build_significance_tests_table(oof_40d, comp_df)
    sig_path = OUTPUT_DIR / "significance_tests.csv"
    assert_no_odds_columns(sig_df, context="save:significance_tests.csv")
    sig_df.to_csv(sig_path, index=False)

    # Matched 0-day vs 40-day Horizon Diagnostic (holding per-fold tuned hyperparams fixed)
    print("\nPrecomputing 0-day half-life datasets for Horizon Diagnostic...")
    ds_map_0d = precompute_halflife_datasets(
        half_lives=DEFAULT_HALF_LIVES,
        lead_days=0,
        raw_inputs=raw_inputs,
    )
    fixed_per_fold = {mk: rec["per_fold"] for mk, rec in selected_hp.items()}
    print("Running matched 0-day walk-forward diagnostic...")
    oof_0d, _ = run_walk_forward_models(
        ds_map=ds_map_0d,
        lead_days=0,
        fixed_hyperparams_by_model=fixed_per_fold,
        n_jobs=N_JOBS,
        verbose=True,
    )
    horizon_df = build_horizon_diagnostic_table(oof_40d, oof_0d)
    horizon_path = OUTPUT_DIR / "horizon_diagnostic.csv"
    assert_no_odds_columns(horizon_df, context="save:horizon_diagnostic.csv")
    horizon_df.to_csv(horizon_path, index=False)

    elapsed = time.perf_counter() - t_start
    print(f"\nAll models.py outputs written in {elapsed:.1f}s:")
    print("\n=== MODEL COMPARISON (8-fold 2018/19-2025/26, 40-day cutoff) ===")
    print(
        comp_df[
            [
                "model_key",
                "n_features",
                "rps",
                "rps_ex_covid",
                "log_loss",
                "brier",
                "accuracy",
                "ece",
                "delta_rps_vs_elo_same_family",
            ]
        ].to_string(index=False)
    )
    print("\n=== KEY SIGNIFICANCE TESTS (RPS) ===")
    print(
        sig_df[sig_df["metric"] == "rps"][
            ["model_a", "model_b", "mean_diff", "dm_stat", "dm_p_value", "boot_ci_low", "boot_ci_high", "boot_p_value"]
        ].to_string(index=False)
    )
    print("\n=== HORIZON DIAGNOSTIC (0d vs 40d) ===")
    print(
        horizon_df[
            ["model_key", "rps_0d", "rps_40d", "delta_rps_40d_minus_0d", "log_loss_0d", "log_loss_40d", "accuracy_0d", "accuracy_40d", "dm_p_value_40d_vs_0d"]
        ].to_string(index=False)
    )

    return {
        "oof_df": oof_40d,
        "comp_df": comp_df,
        "season_df": season_df,
        "sig_df": sig_df,
        "horizon_df": horizon_df,
        "selected_hp": selected_hp,
    }


if __name__ == "__main__":
    run_all_models_pipeline()
