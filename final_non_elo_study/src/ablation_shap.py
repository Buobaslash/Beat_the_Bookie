"""LOGO group ablation, single-group standalone benchmarks, Linear SHAP, and OOF permutation importance.

Outputs (all odds-free verified):
  - outputs/logo_ablation.csv
  - outputs/single_group_ablation.csv
  - outputs/feature_importance.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    COMMON_START_SEASON,
    CUTOFF_TEST_DATE,
    EVAL_START_SEASON,
    LEAD_DAYS,
    OUTPUT_DIR,
    RANDOM_SEED,
    assert_no_odds_columns,
    ensure_dirs,
)
from src.eval import (
    accuracy_score,
    diebold_mariano_ttest,
    encode_outcomes,
    evaluate_predictions,
    iter_expanding_season_splits,
    log_loss_per_match,
    paired_block_bootstrap,
    rps_per_match,
    rps_score,
    validate_probs,
)
from src.features import (
    DEFAULT_HALF_LIVES,
    FEATURE_GROUPS,
    FEATURE_TO_GROUP,
    NON_ELO_GROUP_ORDER,
    REGIME_FEATURES,
    REGIME_GROUPS,
    assert_regime_isolation,
    load_all_raw_inputs,
    precompute_halflife_datasets,
)
from src.models import (
    FAMILY_ORDER,
    LR_C_GRID,
    N_JOBS,
    build_inner_temporal_splits,
    compute_sample_weights,
    fit_and_predict,
    make_model_pipeline,
    parse_h_sample,
    predict_proba_ordered,
)

PERM_OOF_SEASONS: tuple[str, ...] = ("2023/24", "2024/25", "2025/26")
PERM_N_REPEATS: int = 10


def _load_selected_hyperparams(path: Path | str = OUTPUT_DIR / "selected_hyperparams.json") -> dict[str, Any]:
    with open(Path(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _run_subset_oof(
    feat_cols: list[str],
    model_family: str,
    per_fold_specs: list[dict[str, Any]],
    ds_map: dict[float, dict[str, pd.DataFrame]],
    outer_splits: list[tuple[str, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    dates_all: pd.Series,
    seasons_all: pd.Series,
    lead_days: int = LEAD_DAYS,
    retune_lr_c: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 8-fold OOF predictions on a given feature column subset using fixed per-fold decay/hyperparams."""
    default_hl = 180.0 if 180.0 in ds_map else sorted(ds_map.keys())[0]
    X_by_hl = {
        float(hl): ds["study_df"][feat_cols].to_numpy(dtype=np.float64)
        for hl, ds in ds_map.items()
    }

    va_indices: list[np.ndarray] = []
    va_probs: list[np.ndarray] = []

    for fold_i, (season, tr_idx, va_idx) in enumerate(outer_splits):
        spec = per_fold_specs[fold_i]
        if spec["season"] != season:
            raise AssertionError(f"Fold alignment mismatch: {spec['season']} != {season}")
        hf = spec["h_feat"]
        hs = parse_h_sample(spec["H_sample"])
        hp = dict(spec["hyperparams"])
        X_use = X_by_hl[float(hf) if hf is not None else default_hl]

        if retune_lr_c and model_family == "LR":
            inner_splits = build_inner_temporal_splits(
                dates_all, seasons_all, tr_idx, lead_days=lead_days, n_inner_seasons=3
            )
            best_c = hp["C"]
            best_score = float("inf")
            for c_val in LR_C_GRID:
                iy, ip = [], []
                for _s_in, in_tr, in_va, in_cut in inner_splits:
                    sw_in = compute_sample_weights(dates_all.iloc[in_tr], in_cut, hs)
                    p_in = fit_and_predict(
                        "LR", {"C": float(c_val)}, X_use[in_tr], y_all[in_tr], X_use[in_va], sw_in
                    )
                    iy.append(y_all[in_va])
                    ip.append(p_in)
                sc = rps_score(np.concatenate(iy), np.vstack(ip))
                if sc < best_score:
                    best_score = sc
                    best_c = float(c_val)
            hp = {"C": best_c}

        val_min_dt = pd.Timestamp(dates_all.iloc[va_idx].min())
        outer_ref_dt = val_min_dt - pd.Timedelta(days=int(lead_days))
        sw = compute_sample_weights(dates_all.iloc[tr_idx], outer_ref_dt, hs)
        probs = fit_and_predict(
            model_family=model_family,
            hyperparams=hp,
            X_train=X_use[tr_idx],
            y_train=y_all[tr_idx],
            X_val=X_use[va_idx],
            sample_weight=sw,
        )
        va_indices.append(va_idx)
        va_probs.append(probs)

    idx_cat = np.concatenate(va_indices)
    p_cat = validate_probs(np.vstack(va_probs), n_expected=len(idx_cat))
    return idx_cat, p_cat


def _run_logo_task(
    regime: str,
    family: str,
    removed_group: str,
    per_fold_specs: list[dict[str, Any]],
    ds_map: dict[float, dict[str, pd.DataFrame]],
    outer_splits: list[tuple[str, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    dates_all: pd.Series,
    seasons_all: pd.Series,
    full_oof_sub: pd.DataFrame,
    ref_match_ids: np.ndarray,
    lead_days: int = LEAD_DAYS,
) -> dict[str, Any]:
    """Single LOGO ablation task (parallelizable)."""
    model_key = f"{regime}_{family}"
    removed_cols = set(FEATURE_GROUPS[removed_group])
    remaining_cols = [c for c in REGIME_FEATURES[regime] if c not in removed_cols]

    idx_cat, p_abl = _run_subset_oof(
        feat_cols=remaining_cols,
        model_family=family,
        per_fold_specs=per_fold_specs,
        ds_map=ds_map,
        outer_splits=outer_splits,
        y_all=y_all,
        dates_all=dates_all,
        seasons_all=seasons_all,
        lead_days=lead_days,
        retune_lr_c=False,
    )

    # Align strictly by match_id
    default_hl = 180.0 if 180.0 in ds_map else sorted(ds_map.keys())[0]
    abl_ids = ds_map[default_hl]["study_df"]["match_id"].iloc[idx_cat].to_numpy(dtype=np.int64)
    abl_order = np.argsort(abl_ids, kind="mergesort")
    abl_ids_sorted = abl_ids[abl_order]
    p_abl_sorted = p_abl[abl_order]
    y_abl_sorted = y_all[idx_cat][abl_order]

    full_sorted = full_oof_sub.sort_values("match_id", kind="mergesort").reset_index(drop=True)
    if not np.array_equal(abl_ids_sorted, full_sorted["match_id"].to_numpy(dtype=np.int64)):
        raise AssertionError(f"LOGO match_id misalignment for {model_key} minus {removed_group}")

    p_full_sorted = full_sorted[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
    y_full_sorted = full_sorted["y_true"].to_numpy()
    dates_sorted = pd.to_datetime(full_sorted["match_date"])

    rps_full_arr = rps_per_match(y_full_sorted, p_full_sorted)
    rps_abl_arr = rps_per_match(y_abl_sorted, p_abl_sorted)
    ll_full_arr = log_loss_per_match(y_full_sorted, p_full_sorted)
    ll_abl_arr = log_loss_per_match(y_abl_sorted, p_abl_sorted)

    full_rps = float(np.mean(rps_full_arr))
    abl_rps = float(np.mean(rps_abl_arr))
    full_ll = float(np.mean(ll_full_arr))
    abl_ll = float(np.mean(ll_abl_arr))
    full_acc = accuracy_score(y_full_sorted, p_full_sorted)
    abl_acc = accuracy_score(y_abl_sorted, p_abl_sorted)

    # delta_rps = ablated - full (positive => removing group hurts => group helps!)
    dm = diebold_mariano_ttest(rps_abl_arr, rps_full_arr)
    bb = paired_block_bootstrap(
        rps_abl_arr, rps_full_arr, dates_sorted, block_days=28, n_boot=1000, seed=RANDOM_SEED
    )

    return {
        "regime": regime,
        "model_family": family,
        "model_key": model_key,
        "removed_group": removed_group,
        "n_features_removed": int(len(removed_cols)),
        "n_features_remaining": int(len(remaining_cols)),
        "full_rps": full_rps,
        "ablated_rps": abl_rps,
        "delta_rps": float(abl_rps - full_rps),
        "full_log_loss": full_ll,
        "ablated_log_loss": abl_ll,
        "delta_log_loss": float(abl_ll - full_ll),
        "full_acc": float(full_acc),
        "ablated_acc": float(abl_acc),
        "delta_acc": float(abl_acc - full_acc),
        "dm_stat": float(dm["dm_stat"]),
        "dm_p_value": float(dm["p_value"]),
        "boot_ci_low": float(bb["ci_low"]),
        "boot_ci_high": float(bb["ci_high"]),
        "boot_p_value": float(bb["p_boot"]),
    }


def _run_single_group_task(
    group: str,
    family: str,
    per_fold_specs: list[dict[str, Any]],
    ds_map: dict[float, dict[str, pd.DataFrame]],
    outer_splits: list[tuple[str, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    dates_all: pd.Series,
    seasons_all: pd.Series,
    frq_oof_sub: pd.DataFrame,
    elo_oof_sub: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> dict[str, Any]:
    """Evaluate one standalone feature group across the 8 expanding folds."""
    feat_cols = list(FEATURE_GROUPS[group])
    idx_cat, p_grp = _run_subset_oof(
        feat_cols=feat_cols,
        model_family=family,
        per_fold_specs=per_fold_specs,
        ds_map=ds_map,
        outer_splits=outer_splits,
        y_all=y_all,
        dates_all=dates_all,
        seasons_all=seasons_all,
        lead_days=lead_days,
        retune_lr_c=(group != "P_elo"),
    )

    default_hl = 180.0 if 180.0 in ds_map else sorted(ds_map.keys())[0]
    grp_ids = ds_map[default_hl]["study_df"]["match_id"].iloc[idx_cat].to_numpy(dtype=np.int64)
    order = np.argsort(grp_ids, kind="mergesort")
    p_sorted = p_grp[order]
    y_sorted = y_all[idx_cat][order]

    frq_sorted = frq_oof_sub.sort_values("match_id", kind="mergesort").reset_index(drop=True)
    elo_sorted = elo_oof_sub.sort_values("match_id", kind="mergesort").reset_index(drop=True)
    p_frq = frq_sorted[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
    p_elo = elo_sorted[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
    y_ref = frq_sorted["y_true"].to_numpy()

    m = evaluate_predictions(y_sorted, p_sorted)
    rps_grp_arr = rps_per_match(y_sorted, p_sorted)
    rps_frq_arr = rps_per_match(y_ref, p_frq)
    rps_elo_arr = rps_per_match(y_ref, p_elo)
    dm_frq = diebold_mariano_ttest(rps_grp_arr, rps_frq_arr)

    return {
        "group": group,
        "model_family": family,
        "model_key": f"SINGLE_{group}_{family}",
        "n_features": int(len(feat_cols)),
        "rps": float(m["rps"]),
        "log_loss": float(m["log_loss"]),
        "ignorance_bits": float(m["ignorance"]),
        "brier": float(m["brier"]),
        "accuracy": float(m["accuracy"]),
        "macro_f1": float(m["macro_f1"]),
        "draw_auc": float(m["draw_auc"]),
        "ece": float(m["ece"]),
        "delta_rps_vs_frq": float(m["rps"] - np.mean(rps_frq_arr)),
        "delta_rps_vs_elo_same_family": float(m["rps"] - np.mean(rps_elo_arr)),
        "dm_stat_vs_frq": float(dm_frq["dm_stat"]),
        "dm_p_value_vs_frq": float(dm_frq["p_value"]),
    }


def compute_feature_importance_table(
    ds_map: dict[float, dict[str, pd.DataFrame]],
    selected_hp: dict[str, Any],
    outer_splits: list[tuple[str, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    dates_all: pd.Series,
    lead_days: int = LEAD_DAYS,
    perm_seasons: tuple[str, ...] = PERM_OOF_SEASONS,
    n_repeats: int = PERM_N_REPEATS,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Compute exact Linear SHAP (LR final refit) and OOF permutation ΔRPS (LR & GBDT)."""
    default_hl = 180.0 if 180.0 in ds_map else sorted(ds_map.keys())[0]
    ref_cut = pd.Timestamp(CUTOFF_TEST_DATE)
    rows: list[dict[str, Any]] = []

    for regime in ("MAIN_NO_ELO", "CLEAN_NO_ELO_NO_PR"):
        feat_cols = list(REGIME_FEATURES[regime])
        n_feat = len(feat_cols)

        for family in FAMILY_ORDER:
            model_key = f"{regime}_{family}"
            rec = selected_hp[model_key]
            cons = rec["consensus"]
            per_fold = rec["per_fold"]

            # 1. Exact Linear SHAP on final 2012/13-2025/26 refit (LR only)
            mean_abs_shap = np.full(n_feat, np.nan, dtype=np.float64)
            shap_cls = np.full((n_feat, 3), np.nan, dtype=np.float64)
            coefs = np.full((n_feat, 3), np.nan, dtype=np.float64)

            if family == "LR":
                hf_cons = float(cons["h_feat"]) if cons["h_feat"] is not None else default_hl
                hs_cons = parse_h_sample(cons["H_sample"])
                study_cons = ds_map[hf_cons]["study_df"]
                X_refit = study_cons[feat_cols].to_numpy(dtype=np.float64)
                sw_refit = compute_sample_weights(study_cons["match_date"], ref_cut, hs_cons)
                pipe_refit = make_model_pipeline("LR", cons["hyperparams"])
                pipe_refit.fit(X_refit, y_all, clf__sample_weight=sw_refit)

                # Standardized + Winsorized design matrix Z
                Z = pipe_refit.named_steps["winsor"].transform(
                    pipe_refit.named_steps["scaler"].transform(
                        pipe_refit.named_steps["imputer"].transform(X_refit)
                    )
                )
                z_centered = Z - np.mean(Z, axis=0, keepdims=True)
                clf = pipe_refit.named_steps["clf"]
                coef_mat = clf.coef_  # shape (3, n_feat), classes [0, 1, 2] = (H, D, A)
                if list(clf.classes_) != [0, 1, 2]:
                    raise AssertionError(f"Unexpected LR class order: {clf.classes_}")

                for j in range(n_feat):
                    # Exact additive Linear SHAP: phi_{i, j, c} = coef_{c, j} * (z_{i, j} - E[z_j])
                    phi_j = z_centered[:, j : j + 1] * coef_mat[:, j][None, :]  # (N, 3)
                    abs_by_cls = np.mean(np.abs(phi_j), axis=0)
                    shap_cls[j, :] = abs_by_cls
                    mean_abs_shap[j] = float(np.mean(abs_by_cls))
                    coefs[j, :] = coef_mat[:, j]

            # 2. OOF Permutation Importance (ΔRPS over 10 repeats on recent OOF folds 2023/24-2025/26)
            fitted_folds: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = []
            for fold_i, (season, tr_idx, va_idx) in enumerate(outer_splits):
                if season not in perm_seasons:
                    continue
                spec = per_fold[fold_i]
                hf = float(spec["h_feat"]) if spec["h_feat"] is not None else default_hl
                hs = parse_h_sample(spec["H_sample"])
                hp = dict(spec["hyperparams"])
                X_use = ds_map[hf]["study_df"][feat_cols].to_numpy(dtype=np.float64)
                val_min_dt = pd.Timestamp(dates_all.iloc[va_idx].min())
                outer_ref_dt = val_min_dt - pd.Timedelta(days=int(lead_days))
                sw = compute_sample_weights(dates_all.iloc[tr_idx], outer_ref_dt, hs)

                pipe = make_model_pipeline(family, hp)
                pipe.fit(X_use[tr_idx], y_all[tr_idx], clf__sample_weight=sw)
                p_base = predict_proba_ordered(pipe, X_use[va_idx])
                base_rps_vec = rps_per_match(y_all[va_idx], p_base)
                fitted_folds.append((pipe, X_use[va_idx].copy(), y_all[va_idx].copy(), base_rps_vec))

            rng = np.random.default_rng(seed)
            perm_means = np.zeros(n_feat, dtype=np.float64)
            perm_stds = np.zeros(n_feat, dtype=np.float64)

            for j in range(n_feat):
                rep_deltas: list[float] = []
                for _rep in range(n_repeats):
                    all_deltas: list[np.ndarray] = []
                    for pipe, X_va, y_va, base_rps_vec in fitted_folds:
                        X_perm = X_va.copy()
                        X_perm[:, j] = rng.permutation(X_perm[:, j])
                        p_perm = predict_proba_ordered(pipe, X_perm)
                        perm_rps_vec = rps_per_match(y_va, p_perm)
                        all_deltas.append(perm_rps_vec - base_rps_vec)
                    rep_deltas.append(float(np.mean(np.concatenate(all_deltas))))
                perm_means[j] = float(np.mean(rep_deltas))
                perm_stds[j] = float(np.std(rep_deltas, ddof=1)) if n_repeats > 1 else 0.0

            # Build per-feature records
            model_rows: list[dict[str, Any]] = []
            for j, feat in enumerate(feat_cols):
                imp_score = float(mean_abs_shap[j]) if family == "LR" else float(perm_means[j])
                model_rows.append(
                    {
                        "regime": regime,
                        "model_family": family,
                        "model_key": model_key,
                        "feature": feat,
                        "feature_group": FEATURE_TO_GROUP[feat],
                        "importance_method": "linear_mean_abs_shap" if family == "LR" else "oof_permutation_delta_rps",
                        "importance_score": imp_score,
                        "mean_abs_shap": float(mean_abs_shap[j]) if np.isfinite(mean_abs_shap[j]) else np.nan,
                        "mean_abs_shap_H": float(shap_cls[j, 0]) if np.isfinite(shap_cls[j, 0]) else np.nan,
                        "mean_abs_shap_D": float(shap_cls[j, 1]) if np.isfinite(shap_cls[j, 1]) else np.nan,
                        "mean_abs_shap_A": float(shap_cls[j, 2]) if np.isfinite(shap_cls[j, 2]) else np.nan,
                        "coef_H": float(coefs[j, 0]) if np.isfinite(coefs[j, 0]) else np.nan,
                        "coef_D": float(coefs[j, 1]) if np.isfinite(coefs[j, 1]) else np.nan,
                        "coef_A": float(coefs[j, 2]) if np.isfinite(coefs[j, 2]) else np.nan,
                        "perm_delta_rps": float(perm_means[j]),
                        "perm_delta_rps_std": float(perm_stds[j]),
                    }
                )
            model_rows.sort(key=lambda r: r["importance_score"], reverse=True)
            for rank_idx, r in enumerate(model_rows, start=1):
                r["rank_in_model"] = rank_idx
            rows.extend(model_rows)

    imp_df = pd.DataFrame(rows)
    assert_no_odds_columns(imp_df, context="compute_feature_importance_table")
    return imp_df


def run_ablation_and_shap_pipeline(
    raw_inputs: dict[str, Any] | None = None,
    ds_map: dict[float, dict[str, pd.DataFrame]] | None = None,
    oof_df: pd.DataFrame | None = None,
    selected_hp: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run LOGO ablation, single-group standalone benchmarks, and feature importance end-to-end."""
    ensure_dirs()
    assert_regime_isolation()
    t0 = time.perf_counter()

    if selected_hp is None:
        selected_hp = _load_selected_hyperparams()
    if oof_df is None:
        oof_df = pd.read_parquet(OUTPUT_DIR / "oof_predictions.parquet")
    assert_no_odds_columns(oof_df, context="ablation:oof_predictions")

    if ds_map is None:
        if raw_inputs is None:
            raw_inputs = load_all_raw_inputs()
        ds_map = precompute_halflife_datasets(
            half_lives=DEFAULT_HALF_LIVES,
            lead_days=LEAD_DAYS,
            raw_inputs=raw_inputs,
        )
    ref_study = ds_map[180.0]["study_df"].reset_index(drop=True)
    y_all = encode_outcomes(ref_study["FTR"].to_numpy())
    dates_all = pd.to_datetime(ref_study["match_date"])
    seasons_all = ref_study["Season"]
    ref_match_ids = ref_study["match_id"].to_numpy(dtype=np.int64)

    outer_splits = list(
        iter_expanding_season_splits(
            ref_study,
            start_eval_season=EVAL_START_SEASON,
            min_train_season=COMMON_START_SEASON,
            lead_days=LEAD_DAYS,
        )
    )

    # 1. LOGO Ablation across MAIN_NO_ELO (8 groups) and CLEAN_NO_ELO_NO_PR (7 groups) x {LR, GBDT}
    print(f"Running LOGO ablation (30 tasks, n_jobs={N_JOBS})...")
    t_logo = time.perf_counter()
    logo_tasks: list[tuple[str, str, str]] = []
    for regime in ("MAIN_NO_ELO", "CLEAN_NO_ELO_NO_PR"):
        for family in FAMILY_ORDER:
            for grp in REGIME_GROUPS[regime]:
                logo_tasks.append((regime, family, grp))

    logo_rows = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_run_logo_task)(
            regime=reg,
            family=fam,
            removed_group=grp,
            per_fold_specs=selected_hp[f"{reg}_{fam}"]["per_fold"],
            ds_map=ds_map,
            outer_splits=outer_splits,
            y_all=y_all,
            dates_all=dates_all,
            seasons_all=seasons_all,
            full_oof_sub=oof_df[oof_df["model_key"] == f"{reg}_{fam}"],
            ref_match_ids=ref_match_ids,
            lead_days=LEAD_DAYS,
        )
        for reg, fam, grp in logo_tasks
    )
    logo_df = pd.DataFrame(logo_rows).sort_values(
        ["regime", "model_family", "delta_rps"], ascending=[True, True, False]
    ).reset_index(drop=True)
    assert_no_odds_columns(logo_df, context="save:logo_ablation.csv")
    logo_df.to_csv(OUTPUT_DIR / "logo_ablation.csv", index=False)
    print(f"LOGO ablation finished in {time.perf_counter() - t_logo:.1f}s ({len(logo_df)} rows)")

    # 2. Single-Group Standalone Benchmarks (8 non-Elo groups + P_elo benchmark x {LR, GBDT})
    print(f"Running single-group standalone benchmarks (18 tasks, n_jobs={N_JOBS})...")
    t_sg = time.perf_counter()
    all_groups = (*NON_ELO_GROUP_ORDER, "P_elo")
    frq_sub = oof_df[oof_df["model_key"] == "FRQ"]

    sg_tasks: list[tuple[str, str]] = [(grp, fam) for grp in all_groups for fam in FAMILY_ORDER]
    sg_rows = Parallel(n_jobs=N_JOBS, prefer="processes")(
        delayed(_run_single_group_task)(
            group=grp,
            family=fam,
            per_fold_specs=selected_hp[
                f"BENCH_ELO_ONLY_{fam}" if grp == "P_elo" else f"MAIN_NO_ELO_{fam}"
            ]["per_fold"],
            ds_map=ds_map,
            outer_splits=outer_splits,
            y_all=y_all,
            dates_all=dates_all,
            seasons_all=seasons_all,
            frq_oof_sub=frq_sub,
            elo_oof_sub=oof_df[oof_df["model_key"] == f"BENCH_ELO_ONLY_{fam}"],
            lead_days=LEAD_DAYS,
        )
        for grp, fam in sg_tasks
    )
    sg_df = pd.DataFrame(sg_rows).sort_values(
        ["model_family", "rps"], ascending=[True, True]
    ).reset_index(drop=True)
    assert_no_odds_columns(sg_df, context="save:single_group_ablation.csv")
    sg_df.to_csv(OUTPUT_DIR / "single_group_ablation.csv", index=False)
    print(f"Single-group benchmarks finished in {time.perf_counter() - t_sg:.1f}s ({len(sg_df)} rows)")

    # 3. Feature Importance (Exact Linear SHAP + OOF Permutation Importance)
    print("Computing exact Linear SHAP and OOF permutation importance...")
    t_imp = time.perf_counter()
    imp_df = compute_feature_importance_table(
        ds_map=ds_map,
        selected_hp=selected_hp,
        outer_splits=outer_splits,
        y_all=y_all,
        dates_all=dates_all,
        lead_days=LEAD_DAYS,
        perm_seasons=PERM_OOF_SEASONS,
        n_repeats=PERM_N_REPEATS,
        seed=RANDOM_SEED,
    )
    assert_no_odds_columns(imp_df, context="save:feature_importance.csv")
    imp_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    print(f"Feature importance finished in {time.perf_counter() - t_imp:.1f}s ({len(imp_df)} rows)")

    print(f"\nablation_shap.py completed in {time.perf_counter() - t0:.1f}s")
    print("\n=== LOGO ABLATION (MAIN_NO_ELO_LR & MAIN_NO_ELO_GBDT) ===")
    print(
        logo_df[logo_df["regime"] == "MAIN_NO_ELO"][
            ["model_key", "removed_group", "full_rps", "ablated_rps", "delta_rps", "dm_p_value", "boot_ci_low", "boot_ci_high"]
        ].to_string(index=False)
    )
    print("\n=== SINGLE-GROUP STANDALONE (LR) ===")
    print(
        sg_df[sg_df["model_family"] == "LR"][
            ["group", "n_features", "rps", "log_loss", "accuracy", "delta_rps_vs_frq", "delta_rps_vs_elo_same_family"]
        ].to_string(index=False)
    )
    print("\n=== TOP 10 FEATURES (MAIN_NO_ELO_LR Linear |SHAP|) ===")
    print(
        imp_df[imp_df["model_key"] == "MAIN_NO_ELO_LR"].head(10)[
            ["rank_in_model", "feature", "feature_group", "importance_score", "perm_delta_rps"]
        ].to_string(index=False)
    )

    return {
        "logo_df": logo_df,
        "single_group_df": sg_df,
        "feature_importance_df": imp_df,
    }


if __name__ == "__main__":
    run_ablation_and_shap_pipeline()
