"""Acceptance, leakage-audit, and contract verification test suite for final_non_elo_study.

Implements all 8 mandatory acceptance suites:
1. test_readonly_and_zero_odds
2. test_data_hygiene_invariants
3. test_strict_model_isolation
4. test_temporal_leakage_40day_mutation
5. test_covid_decoupling_sanity
6. test_probability_simplex_and_metrics
7. test_submission_and_venue_flip_contract
8. test_notebook_and_figures
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.clean import BLANK_ROW_RAW_IDX, load_clean_data
from src.config import (
    CACHE_DIR,
    CANONICAL_TEAM_SET,
    COMMON_START_SEASON,
    CUTOFF_TEST_DATE,
    DATA_DIR,
    NUMERIC_STAT_COLUMNS,
    OUTPUT_DIR,
    assert_no_odds_columns,
    season_start_year,
)
from src.data_fans_rest import FANS_REPORTING_COLS, build_fans_from_inputs
from src.eval import rps_per_match, rps_score
from src.features import (
    ALL_MODEL_FEATURES,
    FEATURE_GROUPS,
    REGIME_FEATURES,
    assemble_features_from_inputs,
    assert_regime_isolation,
    load_all_raw_inputs,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED_FIGURES = (
    "fig1_model_comparison_rps.png",
    "fig2_logo_ablation.png",
    "fig3_shap_importance.png",
    "fig4_calibration_curves.png",
    "fig5_season_stability.png",
    "fig6_elo_tuning_and_venue_flip.png",
)
EXPECTED_ML_MODELS = (
    "MAIN_NO_ELO_LR",
    "MAIN_NO_ELO_GBDT",
    "CLEAN_NO_ELO_NO_PR_LR",
    "CLEAN_NO_ELO_NO_PR_GBDT",
    "BENCH_ELO_ONLY_LR",
    "BENCH_ELO_ONLY_GBDT",
)
EXPECTED_EVAL_SEASONS = (
    "2018/19",
    "2019/20",
    "2020/21",
    "2021/22",
    "2022/23",
    "2023/24",
    "2024/25",
    "2025/26",
)


@pytest.fixture(scope="module")
def raw_inputs() -> dict[str, Any]:
    """Load cached Wave 1 raw inputs once for in-memory leakage and sanity tests."""
    return load_all_raw_inputs(cutoff_date=CUTOFF_TEST_DATE)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================
# 1. Read-Only & Zero-Odds Audit
# =============================================================================


EXPECTED_RAW_SHA256: dict[str, str] = {
    "epl-training.csv": "ebed6cb25481456e8fd265201b9d6e04ff1a91fd27e747d0b818120abac2ed3b",
    "epl-test.csv": "d3b3b5eee8de429374d58973cc4f2c889dd53f3c0cc2a8ecc97dc94e63facf3a",
    "sample-submission.csv": "7cf9bbad8ae4de35fb37b0bc1260f76bcf12ebd9e94de9b28ce89d0edbc9feda",
}


def test_readonly_and_zero_odds() -> None:
    """Verify original Data_Files CSVs are unmodified and zero odds columns exist anywhere."""
    zip_path = REPO_ROOT / "Data_Files.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zip_members = set(zf.namelist())
            for filename, expected_hash in EXPECTED_RAW_SHA256.items():
                disk_path = DATA_DIR / filename
                assert disk_path.exists(), f"Missing original data file: {disk_path}"
                assert filename in zip_members, f"Archive {zip_path} missing member {filename}"

                disk_bytes = disk_path.read_bytes()
                zip_bytes = zf.read(filename)
                disk_hash = _sha256_bytes(disk_bytes)
                assert disk_hash == _sha256_bytes(zip_bytes), (
                    f"SHA-256 mismatch for {disk_path} vs Data_Files.zip/{filename}!"
                )
                assert disk_hash == expected_hash, (
                    f"SHA-256 mismatch for {disk_path} vs expected immutable hash!"
                )
                assert disk_bytes == zip_bytes, (
                    f"Byte content mismatch for {disk_path} vs Data_Files.zip/{filename}!"
                )
    else:
        for filename, expected_hash in EXPECTED_RAW_SHA256.items():
            disk_path = DATA_DIR / filename
            assert disk_path.exists(), f"Missing original data file: {disk_path}"
            disk_hash = _sha256_bytes(disk_path.read_bytes())
            assert disk_hash == expected_hash, (
                f"SHA-256 mismatch for {disk_path} vs expected immutable hash!"
            )

    # Scan EVERY .csv, .csv.gz, and .parquet under data_cache/ and outputs/
    scanned_cache = 0
    scanned_outputs = 0
    for root_label, root_dir in (("data_cache", CACHE_DIR), ("outputs", OUTPUT_DIR)):
        assert root_dir.exists(), f"Expected directory does not exist: {root_dir}"
        for path in sorted(root_dir.rglob("*")):
            if not path.is_file():
                continue
            name_lower = path.name.lower()
            if name_lower.endswith(".csv") or name_lower.endswith(".csv.gz"):
                cols = list(pd.read_csv(path, nrows=0).columns)
            elif name_lower.endswith(".parquet"):
                cols = list(pq.read_schema(path).names)
            else:
                continue

            assert_no_odds_columns(cols, context=str(path.relative_to(PROJECT_DIR)))
            if root_label == "data_cache":
                scanned_cache += 1
            else:
                scanned_outputs += 1

    assert scanned_cache > 0, "Expected at least one tabular file in data_cache/"
    assert scanned_outputs > 0, "Expected at least one tabular file in outputs/"

    # Verify odds-ban detector catches bookmaker columns and avoids false positives
    with pytest.raises(ValueError, match="B365H"):
        assert_no_odds_columns(["beta", "alphabet", "B365H"], context="unit-check-pos")

    # Must NOT raise on benign substrings like "beta" or "alphabet"
    assert_no_odds_columns(["beta_home", "alphabet"], context="unit-check-neg")


# =============================================================================
# 2. Data Hygiene Invariants
# =============================================================================


def test_data_hygiene_invariants() -> None:
    """Verify raw blank row, exact cleaned shape, un-swapped HC/HF & AC/AF, clipping, and dedup."""
    raw_train = pd.read_csv(DATA_DIR / "epl-training.csv")
    assert BLANK_ROW_RAW_IDX in raw_train.index
    assert bool(raw_train.loc[BLANK_ROW_RAW_IDX].isna().all()), (
        f"Expected raw index {BLANK_ROW_RAW_IDX} of Data_Files/epl-training.csv to be all-null."
    )

    df = load_clean_data()

    assert len(df) == 9880, f"Expected 9,880 rows, got {len(df)}"
    assert int(df.isna().sum().sum()) == 0, f"Found nulls: {df.isna().sum().to_dict()}"
    assert bool(df["match_date"].is_monotonic_increasing), "match_date is not monotonic increasing"

    home_teams = set(df["HomeTeam"].unique())
    away_teams = set(df["AwayTeam"].unique())
    assert len(home_teams) == 46 and home_teams == CANONICAL_TEAM_SET
    assert len(away_teams) == 46 and away_teams == CANONICAL_TEAM_SET

    # Verify corner/foul un-swap on 2023/24-2025/26
    recent = df[df["Season"].isin(["2023/24", "2024/25", "2025/26"])]
    assert len(recent) == 1140, f"Expected 1,140 rows in 2023/24-2025/26, got {len(recent)}"
    hc_mean = float(recent["HC"].mean())
    hf_mean = float(recent["HF"].mean())
    ac_mean = float(recent["AC"].mean())
    af_mean = float(recent["AF"].mean())
    assert 4.0 <= hc_mean <= 7.5, f"Recent HC mean out of [4.0, 7.5]: {hc_mean:.4f}"
    assert 8.0 <= hf_mean <= 14.0, f"Recent HF mean out of [8.0, 14.0]: {hf_mean:.4f}"
    assert 3.5 <= ac_mean <= 7.5, f"Recent AC mean out of [3.5, 7.5]: {ac_mean:.4f}"
    assert 8.0 <= af_mean <= 14.0, f"Recent AF mean out of [8.0, 14.0]: {af_mean:.4f}"

    # Verify shots-on-target <= total shots
    assert bool((df["HST"] <= df["HS"]).all()), "Found HST > HS"
    assert bool((df["AST"] <= df["AS"]).all()), "Found AST > AS"

    # Verify all 16 numeric stats have dtype int64
    assert len(NUMERIC_STAT_COLUMNS) == 16
    for col in NUMERIC_STAT_COLUMNS:
        assert df[col].dtype == np.dtype("int64"), f"Column {col} has dtype {df[col].dtype}, expected int64"

    # Verify 2023-10-29 Liverpool vs Nott'm Forest referee and zero duplicates
    assert not bool(df.duplicated(subset=["match_date", "HomeTeam", "AwayTeam"]).any()), (
        "Found duplicate (match_date, HomeTeam, AwayTeam) rows"
    )
    liv_nf = df[
        (df["match_date"] == pd.Timestamp("2023-10-29"))
        & (df["HomeTeam"] == "Liverpool")
        & (df["AwayTeam"] == "Nott'm Forest")
    ]
    assert len(liv_nf) == 1, f"Expected 1 row for 2023-10-29 Liverpool vs Nott'm Forest, got {len(liv_nf)}"
    assert str(liv_nf["Referee"].iloc[0]).strip() == "C Kavanagh", (
        f"Expected Referee 'C Kavanagh', got {liv_nf['Referee'].iloc[0]!r}"
    )


# =============================================================================
# 3. Strict Model-Isolation Guards
# =============================================================================


def test_strict_model_isolation() -> None:
    """Verify regime feature sets strictly isolate Non-Elo, Clean Non-Elo/PR, Elo-only, and reporting cols."""
    assert_regime_isolation()

    main_cols = REGIME_FEATURES["MAIN_NO_ELO"]
    clean_cols = REGIME_FEATURES["CLEAN_NO_ELO_NO_PR"]
    elo_cols = REGIME_FEATURES["BENCH_ELO_ONLY"]

    assert len(main_cols) == 54
    assert len(clean_cols) == 50
    assert len(elo_cols) == 6

    # MAIN_NO_ELO: zero Elo columns
    assert not any("elo" in c.lower() for c in main_cols), (
        f"Found Elo-like columns in MAIN_NO_ELO: {[c for c in main_cols if 'elo' in c.lower()]}"
    )

    # CLEAN_NO_ELO_NO_PR: zero Elo AND zero PageRank columns
    bad_clean = [
        c
        for c in clean_cols
        if ("elo" in c.lower() or c.lower().startswith("pr_") or "pagerank" in c.lower())
    ]
    assert not bad_clean, f"Found Elo/PageRank columns in CLEAN_NO_ELO_NO_PR: {bad_clean}"

    # BENCH_ELO_ONLY: strictly ONLY elo_* columns
    assert all(c.startswith("elo_") for c in elo_cols), (
        f"Found non-elo columns in BENCH_ELO_ONLY: {[c for c in elo_cols if not c.startswith('elo_')]}"
    )

    # Reporting-only fan columns must NEVER enter model feature lists
    reporting_set = set(FANS_REPORTING_COLS)
    assert len(reporting_set) > 0
    for regime_name in ("MAIN_NO_ELO", "CLEAN_NO_ELO_NO_PR", "BENCH_ELO_ONLY"):
        overlap = reporting_set.intersection(REGIME_FEATURES[regime_name])
        assert not overlap, f"Reporting-only fan columns leaked into {regime_name}: {sorted(overlap)}"


# =============================================================================
# 4. 40-Day Temporal-Leakage Mutation Test (CRITICAL)
# =============================================================================


def test_temporal_leakage_40day_mutation(raw_inputs: dict[str, Any]) -> None:
    """Corrupt all records >= 2024-02-01 and verify bit-for-bit invariance <= 2024-03-12 + non-vacuity > 2024-06-01."""
    clean_epl = raw_inputs["clean_epl_df"]
    target_mask = (clean_epl["match_date"] >= pd.Timestamp("2024-01-01")) & (
        clean_epl["match_date"] <= pd.Timestamp("2025-05-31")
    )
    target_df = (
        clean_epl.loc[
            target_mask,
            ["match_id", "Date", "match_date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"],
        ]
        .copy()
        .reset_index(drop=True)
    )

    pre_mask = (target_df["match_date"] <= pd.Timestamp("2024-03-12")).to_numpy()
    post_mask = (target_df["match_date"] > pd.Timestamp("2024-06-01")).to_numpy()
    assert int(pre_mask.sum()) >= 50, f"Expected >= 50 pre-embargo matches, got {int(pre_mask.sum())}"
    assert int(post_mask.sum()) >= 300, f"Expected >= 300 post-embargo matches, got {int(post_mask.sum())}"

    baseline = assemble_features_from_inputs(
        epl_matches_df=raw_inputs["epl_matches_df"],
        ledger_df=raw_inputs["ledger_df"],
        target_df=target_df,
        weather_df=raw_inputs["weather_df"],
        stadium_df=raw_inputs["stadium_df"],
        travel_df=raw_inputs["travel_df"],
        attendance_df=raw_inputs["attendance_df"],
        epl_schedule_df=raw_inputs["epl_schedule_df"],
        tm_valuations_df=raw_inputs["tm_valuations_df"],
        clubs_df=raw_inputs["clubs_df"],
        manager_games_df=raw_inputs["manager_games_df"],
        xg_df=raw_inputs["xg_df"],
        elo_params=copy.deepcopy(raw_inputs["elo_params"]),
        lead_days=40,
        xg_half_life_days=180.0,
    )

    # Deep-copy and aggressively corrupt ALL records strictly on/after 2024-02-01
    corrupt_date = pd.Timestamp("2024-02-01")

    mut_epl = raw_inputs["epl_matches_df"].copy(deep=True)
    epl_m = pd.to_datetime(mut_epl["match_date"]) >= corrupt_date
    assert int(epl_m.sum()) > 0
    mut_epl.loc[epl_m, "FTHG"] = 9
    mut_epl.loc[epl_m, "FTAG"] = 0
    mut_epl.loc[epl_m, "FTR"] = "H"
    mut_epl.loc[epl_m, "HS"] = 35
    mut_epl.loc[epl_m, "AS"] = 1
    mut_epl.loc[epl_m, "HST"] = 25
    mut_epl.loc[epl_m, "AST"] = 0
    mut_epl.loc[epl_m, "HC"] = 18
    mut_epl.loc[epl_m, "AC"] = 0

    mut_ledger = raw_inputs["ledger_df"].copy(deep=True)
    led_m = pd.to_datetime(mut_ledger["match_date"]) >= corrupt_date
    assert int(led_m.sum()) > 0
    mut_ledger.loc[led_m, "FTHG"] = 9
    mut_ledger.loc[led_m, "FTAG"] = 0
    mut_ledger.loc[led_m, "FTR"] = "H"

    mut_xg = raw_inputs["xg_df"].copy(deep=True)
    xg_m = pd.to_datetime(mut_xg["match_date"]) >= corrupt_date
    assert int(xg_m.sum()) > 0
    mut_xg.loc[xg_m, "home_xg"] = 6.5
    mut_xg.loc[xg_m, "away_xg"] = 0.05

    mut_att = raw_inputs["attendance_df"].copy(deep=True)
    att_m = pd.to_datetime(mut_att["match_date"]) >= corrupt_date
    assert int(att_m.sum()) > 0
    mut_att.loc[att_m, "attendance"] = 12345.0

    mut_mgr = raw_inputs["manager_games_df"].copy(deep=True)
    mgr_m = pd.to_datetime(mut_mgr["match_date"]) >= corrupt_date
    assert int(mgr_m.sum()) > 0
    mut_mgr.loc[mgr_m, "manager"] = "CORRUPTED_FUTURE_MANAGER_999"

    mut_weather = raw_inputs["weather_df"].copy(deep=True)
    w_m = pd.to_datetime(mut_weather["date"]) >= corrupt_date
    assert int(w_m.sum()) > 0
    mut_weather.loc[w_m, "rain_mm"] = 85.0
    mut_weather.loc[w_m, "wind_max_kmh"] = 95.0
    mut_weather.loc[w_m, "t2m_min"] = -8.0
    mut_weather.loc[w_m, "t2m_max"] = 0.5
    mut_weather.loc[w_m, "et0_mm"] = 0.05

    mut_tm = raw_inputs["tm_valuations_df"].copy(deep=True)
    tm_m = pd.to_datetime(mut_tm["date"]) >= corrupt_date
    assert int(tm_m.sum()) > 0
    mut_tm.loc[tm_m, "market_value_in_eur"] = mut_tm.loc[tm_m, "market_value_in_eur"] * 10.0

    mutated = assemble_features_from_inputs(
        epl_matches_df=mut_epl,
        ledger_df=mut_ledger,
        target_df=target_df,
        weather_df=mut_weather,
        stadium_df=raw_inputs["stadium_df"].copy(deep=True),
        travel_df=raw_inputs["travel_df"].copy(deep=True),
        attendance_df=mut_att,
        epl_schedule_df=raw_inputs["epl_schedule_df"].copy(deep=True),
        tm_valuations_df=mut_tm,
        clubs_df=raw_inputs["clubs_df"].copy(deep=True),
        manager_games_df=mut_mgr,
        xg_df=mut_xg,
        elo_params=copy.deepcopy(raw_inputs["elo_params"]),
        lead_days=40,
        xg_half_life_days=180.0,
    )

    assert np.array_equal(baseline["match_id"].to_numpy(), mutated["match_id"].to_numpy())

    # 1) STRICT ZERO-LEAKAGE CHECK: bit-for-bit equality for all target matches <= 2024-03-12
    regime_union_cols = list(
        dict.fromkeys(
            REGIME_FEATURES["MAIN_NO_ELO"]
            + REGIME_FEATURES["CLEAN_NO_ELO_NO_PR"]
            + REGIME_FEATURES["BENCH_ELO_ONLY"]
        )
    )
    assert set(regime_union_cols) == set(ALL_MODEL_FEATURES)

    base_pre = baseline.loc[pre_mask]
    mut_pre = mutated.loc[pre_mask]
    assert int(base_pre[regime_union_cols].isna().sum().sum()) == 0, "NaNs found in baseline pre-embargo features"
    assert int(mut_pre[regime_union_cols].isna().sum().sum()) == 0, "NaNs found in mutated pre-embargo features"

    leaking_cols: list[str] = []
    for col in regime_union_cols:
        a = base_pre[col].to_numpy()
        b = mut_pre[col].to_numpy()
        if not np.array_equal(a, b, equal_nan=True):
            diff_idx = np.flatnonzero(a != b)
            first_dt = str(base_pre["match_date"].iloc[diff_idx[0]].date())
            max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            leaking_cols.append(f"{col}(n_diff={len(diff_idx)}, first_date={first_dt}, max_abs={max_abs:.6g})")

    assert not leaking_cols, (
        f"TEMPORAL LEAKAGE DETECTED for matches <= 2024-03-12 (corruption >= 2024-02-01, lead=40d): {leaking_cols}"
    )

    # 2) NON-VACUITY CHECK: post-embargo matches (> 2024-06-01) MUST reflect the corruption
    base_post = baseline.loc[post_mask]
    mut_post = mutated.loc[post_mask]

    for grp in ("P_xg", "P_pagerank", "P_elo", "P_fans", "P_mgr", "P_weather", "P_tm"):
        grp_cols = list(FEATURE_GROUPS[grp])
        changed_cols = [
            col
            for col in grp_cols
            if not np.array_equal(base_post[col].to_numpy(), mut_post[col].to_numpy(), equal_nan=True)
        ]
        assert len(changed_cols) > 0, (
            f"NON-VACUITY FAILED for group {grp}: none of {grp_cols} changed for matches > 2024-06-01!"
        )

    # Specifically verify wet_resil features in P_weather changed after 2024-06-01
    wet_cols = ["wet_resil_home", "wet_resil_away", "wet_resil_diff"]
    wet_changed = [
        col
        for col in wet_cols
        if not np.array_equal(base_post[col].to_numpy(), mut_post[col].to_numpy(), equal_nan=True)
    ]
    assert len(wet_changed) > 0, (
        "NON-VACUITY FAILED for P_weather wet_resil features on matches > 2024-06-01!"
    )


# =============================================================================
# 5. COVID Decoupling Sanity Check
# =============================================================================


def test_covid_decoupling_sanity(raw_inputs: dict[str, Any]) -> None:
    """Verify StandardScaler fitted on 2012/13-2018/19 has |z| <= 4.0 on 2019/20 and 2020/21 folds."""
    clean_epl = raw_inputs["clean_epl_df"]
    study_targets = clean_epl[
        clean_epl["Season"].map(season_start_year) >= season_start_year(COMMON_START_SEASON)
    ][["match_id", "Date", "match_date", "Season", "HomeTeam", "AwayTeam"]].copy()

    fans_df = build_fans_from_inputs(
        matches_df=raw_inputs["epl_matches_df"],
        target_df=study_targets,
        attendance_df=raw_inputs["attendance_df"],
        stadium_df=raw_inputs["stadium_df"],
        travel_df=raw_inputs["travel_df"],
        lead_days=40,
    )
    merged = study_targets.merge(fans_df, on="match_id", how="inner", validate="one_to_one")

    cont_cols = [
        "decoupled_cap_util",
        "decoupled_log_att",
        "decoupled_away_share",
        "decoupled_away_share_x_dist",
    ]
    assert int(merged[cont_cols].isna().sum().sum()) == 0

    pre_covid_seasons = {"2012/13", "2013/14", "2014/15", "2015/16", "2016/17", "2017/18", "2018/19"}
    train_pre = merged[merged["Season"].isin(pre_covid_seasons)]
    fold_1920 = merged[merged["Season"] == "2019/20"]
    fold_2021 = merged[merged["Season"] == "2020/21"]

    assert len(train_pre) == 7 * 380
    assert len(fold_1920) == 380
    assert len(fold_2021) == 380

    scaler = StandardScaler()
    scaler.fit(train_pre[cont_cols].to_numpy(dtype=np.float64))

    z_1920 = scaler.transform(fold_1920[cont_cols].to_numpy(dtype=np.float64))
    z_2021 = scaler.transform(fold_2021[cont_cols].to_numpy(dtype=np.float64))

    max_z_1920 = float(np.max(np.abs(z_1920)))
    max_z_2021 = float(np.max(np.abs(z_2021)))
    assert max_z_1920 <= 4.0, f"COVID scaling blowup in 2019/20 decoupled fan features: max|z|={max_z_1920:.3f} > 4.0"
    assert max_z_2021 <= 4.0, f"COVID scaling blowup in 2020/21 decoupled fan features: max|z|={max_z_2021:.3f} > 4.0"


# =============================================================================
# 6. Probability Simplex & Metric Sanity
# =============================================================================


def test_probability_simplex_and_metrics() -> None:
    """Verify OOF + test probability simplex constraints, 3,040-match coverage, and RPS properties."""
    oof_path = OUTPUT_DIR / "oof_predictions.parquet"
    prob_path = OUTPUT_DIR / "predictions_with_probabilities.csv"
    assert oof_path.exists(), f"Missing {oof_path}"
    assert prob_path.exists(), f"Missing {prob_path}"

    oof = pd.read_parquet(oof_path)
    p_oof = oof[["p_H", "p_D", "p_A"]].to_numpy(dtype=np.float64)
    assert np.isfinite(p_oof).all(), "oof_predictions.parquet contains NaN or Inf probabilities"
    assert bool(((p_oof >= 0.0) & (p_oof <= 1.0)).all()), "oof probabilities outside [0, 1]"
    assert np.allclose(p_oof.sum(axis=1), 1.0, atol=1e-9), (
        f"oof probability sums deviate from 1.0 (max err={np.max(np.abs(p_oof.sum(axis=1) - 1.0)):.3e})"
    )

    # Check exact 3,040-match coverage across 2018/19-2025/26 for all 6 ML models
    present_models = set(oof["model_key"].unique())
    for mk in EXPECTED_ML_MODELS:
        assert mk in present_models, f"Missing model {mk} in oof_predictions.parquet"
        sub = oof[oof["model_key"] == mk]
        assert len(sub) == 3040, f"Model {mk} has {len(sub)} OOF rows, expected 3040"
        assert tuple(sorted(sub["Season"].unique())) == EXPECTED_EVAL_SEASONS, (
            f"Model {mk} seasons mismatch: {sorted(sub['Season'].unique())}"
        )
        assert sub["match_id"].nunique() == 3040, f"Model {mk} has duplicate match_ids"

    # Check predictions_with_probabilities.csv simplex sums for winning model & all 6 models
    pwp = pd.read_csv(prob_path)
    assert len(pwp) == 10, f"Expected 10 rows in predictions_with_probabilities.csv, got {len(pwp)}"
    prob_triplets = [("p_H", "p_D", "p_A")] + [
        (f"{mk}_p_H", f"{mk}_p_D", f"{mk}_p_A") for mk in EXPECTED_ML_MODELS
    ]
    for cols in prob_triplets:
        arr = pwp[list(cols)].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all(), f"NaN/Inf in predictions_with_probabilities.csv columns {cols}"
        assert bool(((arr >= 0.0) & (arr <= 1.0)).all()), f"Probabilities out of [0,1] in {cols}"
        assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-9), (
            f"Simplex sum violation in {cols}: max err={np.max(np.abs(arr.sum(axis=1) - 1.0)):.3e}"
        )

    # Verify rps_score symmetry under H <-> A reversal, perfection == 0.0, and bounds [0, 1]
    rng = np.random.default_rng(42)
    raw_p = rng.dirichlet([2.0, 1.5, 2.0], size=500)
    y_int = rng.integers(0, 3, size=500)
    y_rev = 2 - y_int  # H(0) <-> A(2), D(1) -> D(1)

    rps_orig = rps_score(y_int, raw_p)
    rps_flipped = rps_score(y_rev, raw_p[:, [2, 1, 0]])
    assert abs(rps_orig - rps_flipped) <= 1e-12, (
        f"RPS asymmetry under H<->A reversal: orig={rps_orig:.15f}, rev={rps_flipped:.15f}"
    )
    assert np.allclose(
        rps_per_match(y_int, raw_p),
        rps_per_match(y_rev, raw_p[:, [2, 1, 0]]),
        atol=1e-12,
    )
    assert 0.0 <= rps_orig <= 1.0

    # Perfect predictions => RPS == 0.0
    perfect_p = np.eye(3, dtype=np.float64)[y_int]
    assert abs(rps_score(y_int, perfect_p)) <= 1e-15

    # Worst-case H predicted as A => RPS == 1.0; D predicted as H => RPS == 0.5
    assert abs(rps_score(["H"], [[0.0, 0.0, 1.0]]) - 1.0) <= 1e-15
    assert abs(rps_score(["A"], [[1.0, 0.0, 0.0]]) - 1.0) <= 1e-15
    assert abs(rps_score(["D"], [[1.0, 0.0, 0.0]]) - 0.5) <= 1e-15


# =============================================================================
# 7. Submission & Venue-Flip Contract
# =============================================================================


def test_submission_and_venue_flip_contract() -> None:
    """Verify exact predictions.csv schema/raw strings and venue_flip_sensitivity.csv contract."""
    sub_path = OUTPUT_DIR / "predictions.csv"
    sample_path = DATA_DIR / "sample-submission.csv"
    vf_path = OUTPUT_DIR / "venue_flip_sensitivity.csv"
    assert sub_path.exists(), f"Missing {sub_path}"
    assert vf_path.exists(), f"Missing {vf_path}"

    sub = pd.read_csv(sub_path)
    sample = pd.read_csv(sample_path)

    assert sub.shape == (10, 4), f"Expected predictions.csv shape (10, 4), got {sub.shape}"
    assert list(sub.columns) == ["Date", "HomeTeam", "AwayTeam", "FTR"], (
        f"Unexpected predictions.csv columns: {list(sub.columns)}"
    )
    assert int(sub.isna().sum().sum()) == 0, "NaNs found in predictions.csv"
    assert (sub["Date"].astype(str).to_numpy() == sample["Date"].astype(str).to_numpy()).all()
    assert (sub["HomeTeam"].astype(str).to_numpy() == sample["HomeTeam"].astype(str).to_numpy()).all()
    assert (sub["AwayTeam"].astype(str).to_numpy() == sample["AwayTeam"].astype(str).to_numpy()).all()

    # Explicitly confirm exact raw string formatting preserved
    assert (sub["Date"].astype(str) == "30 Jan 27").all(), "Date string must be exact '30 Jan 27'"
    raw_teams_present = set(sub["HomeTeam"].astype(str)).union(set(sub["AwayTeam"].astype(str)))
    assert "Ipswich Town" in raw_teams_present, "Raw 'Ipswich Town' string not preserved"
    assert "Nottingham Forest" in raw_teams_present, "Raw 'Nottingham Forest' string not preserved"
    assert set(sub["FTR"].unique()).issubset({"H", "D", "A"}), (
        f"Invalid FTR labels in predictions.csv: {sub['FTR'].unique().tolist()}"
    )

    # Venue-flip sensitivity table checks
    vf = pd.read_csv(vf_path)
    assert len(vf) == 20, f"Expected 20 rows in venue_flip_sensitivity.csv, got {len(vf)}"
    assert int(vf.isna().sum().sum()) == 0, "NaNs found in venue_flip_sensitivity.csv"

    scen_counts = vf["scenario"].value_counts().to_dict()
    assert scen_counts == {"Scenario_A_Official": 10, "Scenario_B_Flipped": 10}, (
        f"Unexpected scenario counts: {scen_counts}"
    )

    hl = vf[vf["is_highlighted"].astype(bool)]
    assert len(hl) == 8, f"Expected 8 highlighted rows (4 fixtures x 2 scenarios), got {len(hl)}"

    hl_sc_a = hl[hl["scenario"] == "Scenario_A_Official"]
    hl_raw_pairs = set(zip(hl_sc_a["HomeTeam"].astype(str), hl_sc_a["AwayTeam"].astype(str)))
    expected_hl_raw = {
        ("Liverpool", "Everton"),
        ("Aston Villa", "Ipswich Town"),
        ("Newcastle", "Brighton"),
        ("Chelsea", "Nottingham Forest"),
    }
    assert hl_raw_pairs == expected_hl_raw, (
        f"Highlighted Scenario A fixtures mismatch: got {hl_raw_pairs}, expected {expected_hl_raw}"
    )

    # Valid probability simplex sums for both Non-Elo and Elo models
    for prefix in ("non_elo", "elo"):
        arr = vf[[f"{prefix}_p_H", f"{prefix}_p_D", f"{prefix}_p_A"]].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all()
        assert bool(((arr >= 0.0) & (arr <= 1.0)).all())
        assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-9), (
            f"Simplex sum violation in venue_flip_sensitivity.csv ({prefix})"
        )

    # Realistic positive open-doors attendance proportions and positive fan counts
    prop_trend = vf["fc_cap_util_trend"].to_numpy(dtype=np.float64)
    prop_est = (vf["fc_est_attendance"] / vf["home_capacity"]).to_numpy(dtype=np.float64)
    assert bool(((prop_trend >= 0.25) & (prop_trend <= 1.05)).all()), (
        f"Unrealistic fc_cap_util_trend range: [{prop_trend.min():.4f}, {prop_trend.max():.4f}]"
    )
    assert bool(((prop_est >= 0.25) & (prop_est <= 1.05)).all()), (
        f"Unrealistic fc_est_attendance/capacity range: [{prop_est.min():.4f}, {prop_est.max():.4f}]"
    )
    assert bool((vf["fc_est_home_fans"] > 0).all()), "Non-positive fc_est_home_fans found"
    assert bool((vf["fc_est_away_fans"] > 0).all()), "Non-positive fc_est_away_fans found"


# =============================================================================
# 8. End-to-End Notebook & Figures Verification
# =============================================================================


def test_notebook_and_figures() -> None:
    """Verify all 6 PNG figures (>10KB, valid header), executed notebook with 0 errors, and clean report."""
    fig_dir = OUTPUT_DIR / "figures"
    assert fig_dir.exists(), f"Missing figures directory: {fig_dir}"

    for fig_name in EXPECTED_FIGURES:
        fig_path = fig_dir / fig_name
        assert fig_path.exists(), f"Missing figure: {fig_path}"
        size_bytes = fig_path.stat().st_size
        assert size_bytes > 10_240, f"Figure {fig_name} too small ({size_bytes} bytes <= 10KB)"
        header = fig_path.read_bytes()[:8]
        assert header == PNG_MAGIC, f"Figure {fig_name} does not have valid PNG header: {header!r}"

    nb_path = PROJECT_DIR / "notebooks" / "COMP0036_NonElo_vs_Elo_Final.ipynb"
    assert nb_path.exists(), f"Missing executed notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) > 0, "Notebook contains zero code cells"

    unexecuted: list[int] = []
    error_cells: list[tuple[int, str]] = []
    for idx, cell in enumerate(code_cells):
        if cell.get("execution_count") is None:
            unexecuted.append(idx)
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                ename = out.get("ename", "Error")
                evalue = out.get("evalue", "")
                error_cells.append((idx, f"{ename}: {evalue}"))

    assert not unexecuted, f"Notebook has unexecuted code cells (0-based code-cell indices): {unexecuted}"
    assert not error_cells, f"Notebook has error outputs in code cells: {error_cells}"

    report_path = PROJECT_DIR / "docs" / "FINAL_STUDY_REPORT.md"
    assert report_path.exists(), f"Missing final study report: {report_path}"
    report_size = report_path.stat().st_size
    assert report_size > 5_120, f"FINAL_STUDY_REPORT.md too small ({report_size} bytes <= 5KB)"
    report_text = report_path.read_text(encoding="utf-8")

    placeholder_matches = re.findall(r"\b(?:TODO|TBD|NaN)\b", report_text)
    assert not placeholder_matches, (
        f"FINAL_STUDY_REPORT.md contains placeholder/NaN tokens: {sorted(set(placeholder_matches))}"
    )
