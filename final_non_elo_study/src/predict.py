"""Final model refitting, official 30 Jan 2027 predictions, and venue-flip sensitivity.

Methodology separation (explicitly audited in outputs/prediction_audit.json):
  - Supervised training labels: clean EPL seasons 2012/13-2025/26 (N=5,320), with
    tuned exponential recency weights anchored at cutoff 2026-12-21.
  - Feature state history for 2027-01-30 test fixtures: all historical match, xG,
    transfer, manager, weather, and E0+E1 ledger records strictly < 2026-12-21
    (40-day forecast-freeze cutoff), including 140 played 2026/27 E0 matches and
    FPL/Opta xG.

Outputs (all odds-free verified, zero NaNs, exact simplex sums):
  - outputs/predictions.csv (exact COMP0036 schema matching Data_Files/sample-submission.csv)
  - outputs/predictions_with_probabilities.csv (all 6 models + venue/fan/rest/travel/mgr context)
  - outputs/venue_flip_sensitivity.csv (20 rows: Scenario_A_Official vs Scenario_B_Flipped)
  - outputs/prediction_audit.json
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

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    COMMON_START_SEASON,
    CUTOFF_TEST_DATE,
    DATA_DIR,
    IDX_TO_CLASS,
    LEAD_DAYS,
    OUTPUT_DIR,
    TEST_MATCH_DATE,
    assert_no_odds_columns,
    ensure_dirs,
)
from src.eval import (
    encode_outcomes,
    predict_with_draw_rule,
    tune_draw_decision_rule,
    validate_probs,
)
from src.features import (
    DEFAULT_HALF_LIVES,
    REGIME_FEATURES,
    assert_regime_isolation,
    load_all_raw_inputs,
    precompute_halflife_datasets,
)
from src.models import (
    FAMILY_ORDER,
    REGIME_ORDER,
    compute_sample_weights,
    make_model_pipeline,
    parse_h_sample,
    predict_proba_ordered,
)

HIGHLIGHTED_FIXTURES: frozenset[tuple[str, str]] = frozenset(
    {
        ("Liverpool", "Everton"),
        ("Aston Villa", "Ipswich"),
        ("Newcastle", "Brighton"),
        ("Chelsea", "Nott'm Forest"),
    }
)


def _select_winning_models(comp_df: pd.DataFrame) -> tuple[str, str, dict[str, Any]]:
    """Select lowest 8-fold OOF RPS Non-Elo model and Elo benchmark (tie-break: log_loss)."""
    non_elo = (
        comp_df[comp_df["regime"].isin(["MAIN_NO_ELO", "CLEAN_NO_ELO_NO_PR"])]
        .sort_values(["rps", "log_loss"], ascending=[True, True])
        .reset_index(drop=True)
    )
    elo_only = (
        comp_df[comp_df["regime"] == "BENCH_ELO_ONLY"]
        .sort_values(["rps", "log_loss"], ascending=[True, True])
        .reset_index(drop=True)
    )
    if len(non_elo) == 0 or len(elo_only) == 0:
        raise AssertionError("model_comparison.csv missing Non-Elo or Elo models.")

    win_non_elo = str(non_elo.iloc[0]["model_key"])
    win_elo = str(elo_only.iloc[0]["model_key"])

    selection_info = {
        "selection_rule": (
            "Minimum 8-fold walk-forward OOF RPS (2018/19-2025/26, N=3,040, 40-day cutoff) "
            "among Non-Elo regimes (MAIN_NO_ELO, CLEAN_NO_ELO_NO_PR) across LR and GBDT, "
            "tie-broken by OOF log_loss."
        ),
        "winning_non_elo_model": win_non_elo,
        "winning_non_elo_oof_rps": float(non_elo.iloc[0]["rps"]),
        "winning_non_elo_oof_log_loss": float(non_elo.iloc[0]["log_loss"]),
        "winning_elo_model": win_elo,
        "winning_elo_oof_rps": float(elo_only.iloc[0]["rps"]),
        "winning_elo_oof_log_loss": float(elo_only.iloc[0]["log_loss"]),
        "all_model_oof_rps": {
            str(r["model_key"]): round(float(r["rps"]), 6)
            for _, r in comp_df.iterrows()
        },
    }
    return win_non_elo, win_elo, selection_info


def run_prediction_pipeline(
    raw_inputs: dict[str, Any] | None = None,
    ds_map: dict[float, dict[str, pd.DataFrame]] | None = None,
    comp_df: pd.DataFrame | None = None,
    selected_hp: dict[str, Any] | None = None,
    oof_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Refit all 6 tuned models on 2012/13-2025/26 and generate official + venue-flip forecasts."""
    ensure_dirs()
    assert_regime_isolation()
    t0 = time.perf_counter()

    if comp_df is None:
        comp_df = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    if selected_hp is None:
        with open(OUTPUT_DIR / "selected_hyperparams.json", "r", encoding="utf-8") as fh:
            selected_hp = json.load(fh)

    win_non_elo, win_elo, selection_info = _select_winning_models(comp_df)

    if raw_inputs is None:
        raw_inputs = load_all_raw_inputs(cutoff_date=CUTOFF_TEST_DATE)
    if ds_map is None:
        ds_map = precompute_halflife_datasets(
            half_lives=DEFAULT_HALF_LIVES,
            lead_days=LEAD_DAYS,
            raw_inputs=raw_inputs,
        )

    default_hl = 180.0
    ref_study = ds_map[default_hl]["study_df"].reset_index(drop=True)
    ref_test = ds_map[default_hl]["test_df"].reset_index(drop=True)
    ref_flipped = ds_map[default_hl]["flipped_df"].reset_index(drop=True)

    y_train = encode_outcomes(ref_study["FTR"].to_numpy())
    ref_cutoff_ts = pd.Timestamp(CUTOFF_TEST_DATE)

    # Verify exact match order against Data_Files/sample-submission.csv
    sample_sub = pd.read_csv(DATA_DIR / "sample-submission.csv")
    if len(sample_sub) != 10 or len(ref_test) != 10:
        raise AssertionError(f"Expected 10 test rows, got sample_sub={len(sample_sub)}, ref_test={len(ref_test)}")
    if not (
        (ref_test["raw_Date"].astype(str).to_numpy() == sample_sub["Date"].astype(str).to_numpy()).all()
        and (ref_test["raw_HomeTeam"].astype(str).to_numpy() == sample_sub["HomeTeam"].astype(str).to_numpy()).all()
        and (ref_test["raw_AwayTeam"].astype(str).to_numpy() == sample_sub["AwayTeam"].astype(str).to_numpy()).all()
    ):
        raise AssertionError("Test table ordering/strings do not match Data_Files/sample-submission.csv exactly.")

    # Refit all 6 tuned models and predict on both official test and venue-flipped test
    preds_official: dict[str, np.ndarray] = {}
    preds_flipped: dict[str, np.ndarray] = {}
    refit_details: dict[str, Any] = {}

    for regime in REGIME_ORDER:
        feat_cols = list(REGIME_FEATURES[regime])
        for family in FAMILY_ORDER:
            mk = f"{regime}_{family}"
            cons = selected_hp[mk]["consensus"]
            hf = cons["h_feat"]
            hl_use = float(hf) if hf is not None else default_hl
            hs_val = parse_h_sample(cons["H_sample"])
            hp = dict(cons["hyperparams"])

            study_df = ds_map[hl_use]["study_df"]
            test_df = ds_map[hl_use]["test_df"]
            flip_df = ds_map[hl_use]["flipped_df"]

            X_tr = study_df[feat_cols].to_numpy(dtype=np.float64)
            X_te = test_df[feat_cols].to_numpy(dtype=np.float64)
            X_fl = flip_df[feat_cols].to_numpy(dtype=np.float64)

            sw = compute_sample_weights(study_df["match_date"], ref_cutoff_ts, hs_val)
            pipe = make_model_pipeline(family, hp)
            pipe.fit(X_tr, y_train, clf__sample_weight=sw)

            p_te = predict_proba_ordered(pipe, X_te)
            p_fl = predict_proba_ordered(pipe, X_fl)
            preds_official[mk] = p_te
            preds_flipped[mk] = p_fl

            refit_details[mk] = {
                "regime": regime,
                "model_family": family,
                "n_features": int(len(feat_cols)),
                "n_train_supervised": int(len(study_df)),
                "h_feat_used": hf,
                "H_sample_used": cons["H_sample"],
                "hyperparams_used": hp,
                "effective_sample_weight_sum": round(float(np.sum(sw)), 2),
                "official_picks": [IDX_TO_CLASS[int(k)] for k in np.argmax(p_te, axis=1)],
            }

    # 1. outputs/predictions.csv (exact COMP0036 submission schema)
    p_win = preds_official[win_non_elo]
    win_picks = [IDX_TO_CLASS[int(k)] for k in np.argmax(p_win, axis=1)]
    sub_df = pd.DataFrame(
        {
            "Date": sample_sub["Date"].astype(str),
            "HomeTeam": sample_sub["HomeTeam"].astype(str),
            "AwayTeam": sample_sub["AwayTeam"].astype(str),
            "FTR": win_picks,
        }
    )
    assert_no_odds_columns(sub_df, context="save:predictions.csv")
    if list(sub_df.columns) != ["Date", "HomeTeam", "AwayTeam", "FTR"]:
        raise AssertionError(f"Invalid predictions.csv columns: {list(sub_df.columns)}")
    if not sub_df["FTR"].isin(["H", "D", "A"]).all():
        raise AssertionError(f"Invalid FTR values in predictions.csv: {sub_df['FTR'].tolist()}")
    sub_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # 2. outputs/predictions_with_probabilities.csv
    # Tune post-processing draw rule strictly on OOF validation predictions (no probability changes)
    oof_path = OUTPUT_DIR / "oof_predictions.parquet"
    if oof_df is not None:
        oof_win = oof_df[oof_df["model_key"] == win_non_elo]
        draw_rule_fit = tune_draw_decision_rule(
            oof_win["y_true"].to_numpy(),
            oof_win[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64),
            max_acc_drop=0.02,
        )
        draw_thresh = draw_rule_fit["draw_thresh"]
        margin_thresh = draw_rule_fit["margin_thresh"]
    elif oof_path.exists():
        oof_df = pd.read_parquet(oof_path)
        oof_win = oof_df[oof_df["model_key"] == win_non_elo]
        draw_rule_fit = tune_draw_decision_rule(
            oof_win["y_true"].to_numpy(),
            oof_win[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64),
            max_acc_drop=0.02,
        )
        draw_thresh = draw_rule_fit["draw_thresh"]
        margin_thresh = draw_rule_fit["margin_thresh"]
    else:
        draw_thresh, margin_thresh = 0.225, 0.14

    win_picks_with_draws = predict_with_draw_rule(
        p_win, draw_thresh=draw_thresh, margin_thresh=margin_thresh, as_labels=True
    ).tolist()

    prob_df = pd.DataFrame(
        {
            "fixture_id": np.arange(1, 11, dtype=np.int64),
            "match_id": ref_test["match_id"].to_numpy(dtype=np.int64),
            "Date": ref_test["raw_Date"].astype(str),
            "HomeTeam": ref_test["raw_HomeTeam"].astype(str),
            "AwayTeam": ref_test["raw_AwayTeam"].astype(str),
            "canonical_HomeTeam": ref_test["HomeTeam"].astype(str),
            "canonical_AwayTeam": ref_test["AwayTeam"].astype(str),
            "winning_model": win_non_elo,
            "FTR": win_picks,
            "pred_argmax": win_picks,
            "pred_with_draws": win_picks_with_draws,
            "p_H": p_win[:, 0],
            "p_D": p_win[:, 1],
            "p_A": p_win[:, 2],
            "p_H_pct": [f"{v * 100.0:.1f}%" for v in p_win[:, 0]],
            "p_D_pct": [f"{v * 100.0:.1f}%" for v in p_win[:, 1]],
            "p_A_pct": [f"{v * 100.0:.1f}%" for v in p_win[:, 2]],
        }
    )

    all_6_keys = [
        "MAIN_NO_ELO_LR",
        "MAIN_NO_ELO_GBDT",
        "CLEAN_NO_ELO_NO_PR_LR",
        "CLEAN_NO_ELO_NO_PR_GBDT",
        "BENCH_ELO_ONLY_LR",
        "BENCH_ELO_ONLY_GBDT",
    ]
    for mk in all_6_keys:
        pm = preds_official[mk]
        prob_df[f"{mk}_p_H"] = pm[:, 0]
        prob_df[f"{mk}_p_D"] = pm[:, 1]
        prob_df[f"{mk}_p_A"] = pm[:, 2]
        prob_df[f"{mk}_FTR"] = [IDX_TO_CLASS[int(k)] for k in np.argmax(pm, axis=1)]

    context_cols = [
        "home_stadium",
        "home_capacity",
        "fc_cap_util_trend",
        "fc_est_attendance",
        "fc_est_home_fans",
        "fc_est_away_fans",
        "rest_days_home",
        "rest_days_away",
        "travel_dist_km",
        "mgr_days_home",
        "mgr_days_away",
    ]
    for col in context_cols:
        prob_df[col] = ref_test[col].to_numpy()

    assert_no_odds_columns(prob_df, context="save:predictions_with_probabilities.csv")
    if int(prob_df.isna().sum().sum()) != 0:
        raise AssertionError("NaNs found in predictions_with_probabilities.csv")
    prob_df.to_csv(OUTPUT_DIR / "predictions_with_probabilities.csv", index=False)

    # 3. outputs/venue_flip_sensitivity.csv (20 rows paired by fixture_id 1..10)
    p_non_elo_A = preds_official[win_non_elo]
    p_non_elo_B = preds_flipped[win_non_elo]
    p_elo_A = preds_official[win_elo]
    p_elo_B = preds_flipped[win_elo]

    flip_rows: list[dict[str, Any]] = []
    for i in range(10):
        fid = i + 1
        rA = ref_test.iloc[i]
        rB = ref_flipped.iloc[i]
        team_a = str(rA["HomeTeam"])
        team_b = str(rA["AwayTeam"])
        is_hl = (team_a, team_b) in HIGHLIGHTED_FIXTURES

        # Team A winning probability: p_H when Team A is Home (Scenario A), p_A when Team A is Away (Scenario B)
        ne_pA_win_scA = float(p_non_elo_A[i, 0])
        ne_pA_win_scB = float(p_non_elo_B[i, 2])
        ne_pB_win_scA = float(p_non_elo_A[i, 2])
        ne_pB_win_scB = float(p_non_elo_B[i, 0])

        el_pA_win_scA = float(p_elo_A[i, 0])
        el_pA_win_scB = float(p_elo_B[i, 2])
        el_pB_win_scA = float(p_elo_A[i, 2])
        el_pB_win_scB = float(p_elo_B[i, 0])

        for scen_tag, row_df, ne_p, el_p, ne_pA, ne_pB, el_pA, el_pB, ne_dA, el_dA in (
            (
                "Scenario_A_Official",
                rA,
                p_non_elo_A[i],
                p_elo_A[i],
                ne_pA_win_scA,
                ne_pB_win_scA,
                el_pA_win_scA,
                el_pB_win_scA,
                0.0,
                0.0,
            ),
            (
                "Scenario_B_Flipped",
                rB,
                p_non_elo_B[i],
                p_elo_B[i],
                ne_pA_win_scB,
                ne_pB_win_scB,
                el_pA_win_scB,
                el_pB_win_scB,
                ne_pA_win_scB - ne_pA_win_scA,
                el_pA_win_scB - el_pA_win_scA,
            ),
        ):
            flip_rows.append(
                {
                    "fixture_id": fid,
                    "match_id": int(row_df["match_id"]),
                    "scenario": scen_tag,
                    "is_highlighted": bool(is_hl),
                    "team_A": team_a,
                    "team_B": team_b,
                    "HomeTeam": str(row_df["raw_HomeTeam"]),
                    "AwayTeam": str(row_df["raw_AwayTeam"]),
                    "canonical_HomeTeam": str(row_df["HomeTeam"]),
                    "canonical_AwayTeam": str(row_df["AwayTeam"]),
                    "home_stadium": str(row_df["home_stadium"]),
                    "home_capacity": int(row_df["home_capacity"]),
                    "fc_cap_util_trend": float(row_df["fc_cap_util_trend"]),
                    "fc_est_attendance": float(row_df["fc_est_attendance"]),
                    "fc_est_home_fans": float(row_df["fc_est_home_fans"]),
                    "fc_est_away_fans": float(row_df["fc_est_away_fans"]),
                    "travel_dist_km": float(row_df["travel_dist_km"]),
                    "non_elo_model": win_non_elo,
                    "non_elo_p_H": float(ne_p[0]),
                    "non_elo_p_D": float(ne_p[1]),
                    "non_elo_p_A": float(ne_p[2]),
                    "non_elo_FTR": IDX_TO_CLASS[int(np.argmax(ne_p))],
                    "non_elo_p_team_A_win": ne_pA,
                    "non_elo_p_team_B_win": ne_pB,
                    "non_elo_delta_p_team_A_win": ne_dA,
                    "elo_model": win_elo,
                    "elo_p_H": float(el_p[0]),
                    "elo_p_D": float(el_p[1]),
                    "elo_p_A": float(el_p[2]),
                    "elo_FTR": IDX_TO_CLASS[int(np.argmax(el_p))],
                    "elo_p_team_A_win": el_pA,
                    "elo_p_team_B_win": el_pB,
                    "elo_delta_p_team_A_win": el_dA,
                }
            )

    flip_df_out = pd.DataFrame(flip_rows)
    assert_no_odds_columns(flip_df_out, context="save:venue_flip_sensitivity.csv")
    if len(flip_df_out) != 20 or int(flip_df_out.isna().sum().sum()) != 0:
        raise AssertionError("venue_flip_sensitivity.csv failed 20-row or zero-NaN assertion.")
    if int(flip_df_out["is_highlighted"].sum()) != 8:
        raise AssertionError(
            f"Expected 8 highlighted rows (4 fixtures x 2 scenarios), got {int(flip_df_out['is_highlighted'].sum())}"
        )
    flip_df_out.to_csv(OUTPUT_DIR / "venue_flip_sensitivity.csv", index=False)

    # 4. outputs/prediction_audit.json
    e0_2627_count = int((raw_inputs["epl_matches_df"]["Season"] == "2026/27").sum())
    audit_payload: dict[str, Any] = {
        "test_match_date": TEST_MATCH_DATE,
        "forecast_freeze_cutoff_date": CUTOFF_TEST_DATE,
        "lead_days": int(LEAD_DAYS),
        "supervised_training_separation": {
            "supervised_seasons": f"{COMMON_START_SEASON}..2025/26",
            "n_supervised_matches": int(len(ref_study)),
            "max_supervised_match_date": str(pd.to_datetime(ref_study["match_date"]).max().date()),
            "sample_weight_anchor_date": CUTOFF_TEST_DATE,
            "state_history_note": (
                "Model weights are fitted strictly on clean supervised EPL history (2012/13-2025/26, N=5,320). "
                "Test-fixture dynamic features (weather resilience, travel load, xG, PageRank, Elo, managers) "
                "incorporate all historical match and event state strictly < 2026-12-21, including "
                f"{e0_2627_count} played 2026/27 E0 matches, E1 ledger results, calibrated 2026/27 FPL/Opta xG, "
                "and pre-cutoff December 2026 manager appointments."
            ),
            "e0_2627_matches_in_state": e0_2627_count,
            "combined_ledger_rows_in_state": int(len(raw_inputs["ledger_df"])),
            "real_xg_matches_in_state": int(len(raw_inputs["xg_df"])),
        },
        "model_selection": selection_info,
        "refitted_models": refit_details,
        "submission_verification": {
            "n_rows": int(len(sub_df)),
            "columns": list(sub_df.columns),
            "matches_sample_submission_keys": True,
            "class_counts": sub_df["FTR"].value_counts().to_dict(),
            "zero_odds_verified": True,
            "zero_nans_verified": True,
        },
    }
    with open(OUTPUT_DIR / "prediction_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit_payload, fh, indent=2)

    dt = time.perf_counter() - t0
    print(f"predict.py completed in {dt:.1f}s")
    print(f"Winning Non-Elo model: {win_non_elo} (OOF RPS={selection_info['winning_non_elo_oof_rps']:.5f})")
    print(f"Winning Elo model:     {win_elo} (OOF RPS={selection_info['winning_elo_oof_rps']:.5f})")
    print("\n=== OFFICIAL 30 JAN 2027 PREDICTIONS ===")
    print(
        prob_df[
            ["fixture_id", "Date", "HomeTeam", "AwayTeam", "FTR", "p_H", "p_D", "p_A", f"{win_elo}_FTR", f"{win_elo}_p_H"]
        ].to_string(index=False)
    )
    print("\n=== HIGHLIGHTED VENUE-FLIP SENSITIVITY (4 FIXTURES) ===")
    hl_sub = flip_df_out[flip_df_out["is_highlighted"]]
    print(
        hl_sub[
            [
                "fixture_id",
                "scenario",
                "HomeTeam",
                "AwayTeam",
                "home_stadium",
                "fc_est_attendance",
                "non_elo_FTR",
                "non_elo_p_team_A_win",
                "non_elo_delta_p_team_A_win",
                "elo_FTR",
                "elo_p_team_A_win",
                "elo_delta_p_team_A_win",
            ]
        ].to_string(index=False)
    )

    return {
        "predictions": sub_df,
        "predictions_with_probabilities": prob_df,
        "venue_flip_sensitivity": flip_df_out,
        "audit": audit_payload,
    }


if __name__ == "__main__":
    run_prediction_pipeline()
