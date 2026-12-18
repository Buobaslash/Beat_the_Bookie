"""Unified feature assembly, strict regime isolation, and multi-halflife dataset builders.

Guarantees:
1. Strict Betting-Odds Ban via `assert_no_odds_columns` on every assembled table.
2. Strict Regime Isolation via `assert_regime_isolation`:
   - `MAIN_NO_ELO`: 8 non-Elo feature groups (54 features), ZERO `elo_*` columns.
   - `CLEAN_NO_ELO_NO_PR`: 7 non-Elo non-PageRank groups (50 features), ZERO `elo_*` or `pr_*` columns.
   - `BENCH_ELO_ONLY`: 1 Elo group (6 features), ONLY `elo_*` columns.
3. Pure In-Memory Assembly Contract:
   - `assemble_features_from_inputs(...)` performs zero disk/network I/O so temporal
     leakage mutation tests can perturb inputs in memory and assert bit-for-bit invariance.
4. Reporting-only fan columns (`FANS_REPORTING_COLS`) are retained as metadata on the
   assembled DataFrame for audit/tables, NEVER included in any model feature list.
"""

from __future__ import annotations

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

from src.clean import (
    load_clean_data,
    load_combined_ledger,
    load_test_data,
    make_venue_flipped_test,
)
from src.config import (
    COMMON_START_SEASON,
    CUTOFF_TEST_DATE,
    EVAL_START_SEASON,
    LEAD_DAYS,
    OUTPUT_DIR,
    assert_no_odds_columns,
    season_start_year,
)
from src.data_fans_rest import (
    FANS_MODEL_COLS,
    FANS_REPORTING_COLS,
    REST_FEATURE_COLS,
    build_epl_schedule,
    build_fans_from_inputs,
    build_rest_from_inputs,
    download_attendance_data,
)
from src.data_squad_manager import (
    MGR_FEATURE_COLUMNS,
    TM_FEATURE_COLUMNS,
    build_manager_from_inputs,
    build_tm_from_inputs,
    load_manager_games,
    load_tm_valuations_and_clubs,
)
from src.data_weather_travel import (
    TRAVEL_FEATURE_COLS,
    WEATHER_FEATURE_COLS,
    build_travel_from_inputs,
    build_weather_from_inputs,
    download_travel_matrix,
    download_weather_data,
    load_stadium_metadata,
)
from src.data_xg_pagerank import (
    PAGERANK_FEATURE_COLUMNS,
    XG_FEATURE_COLUMNS,
    _load_epl_matches_with_2627,
    build_pagerank_from_inputs,
    build_xg_from_inputs,
    download_and_cache_real_xg,
)
from src.elo import ELO_FEATURE_COLUMNS, build_elo_from_inputs

# ---------------------------------------------------------------------------
# Feature groups & regime definitions (strictly excluding match_id & metadata)
# ---------------------------------------------------------------------------

TM_MODEL_COLS: tuple[str, ...] = tuple(c for c in TM_FEATURE_COLUMNS if c != "match_id")
MGR_MODEL_COLS: tuple[str, ...] = tuple(c for c in MGR_FEATURE_COLUMNS if c != "match_id")
XG_MODEL_COLS: tuple[str, ...] = tuple(c for c in XG_FEATURE_COLUMNS if c != "match_id")
PAGERANK_MODEL_COLS: tuple[str, ...] = tuple(c for c in PAGERANK_FEATURE_COLUMNS if c != "match_id")

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "P_weather": tuple(WEATHER_FEATURE_COLS),      # 7 cols
    "P_fans": tuple(FANS_MODEL_COLS),              # 5 decoupled cols
    "P_travel": tuple(TRAVEL_FEATURE_COLS),        # 6 cols
    "P_rest": tuple(REST_FEATURE_COLS),            # 9 cols
    "P_tm": TM_MODEL_COLS,                         # 4 cols
    "P_mgr": MGR_MODEL_COLS,                       # 9 cols
    "P_xg": XG_MODEL_COLS,                         # 10 cols
    "P_pagerank": PAGERANK_MODEL_COLS,             # 4 cols
    "P_elo": tuple(ELO_FEATURE_COLUMNS),           # 6 cols
}

NON_ELO_GROUP_ORDER: tuple[str, ...] = (
    "P_weather",
    "P_fans",
    "P_travel",
    "P_rest",
    "P_tm",
    "P_mgr",
    "P_xg",
    "P_pagerank",
)

REGIME_GROUPS: dict[str, tuple[str, ...]] = {
    "MAIN_NO_ELO": NON_ELO_GROUP_ORDER,
    "CLEAN_NO_ELO_NO_PR": tuple(g for g in NON_ELO_GROUP_ORDER if g != "P_pagerank"),
    "BENCH_ELO_ONLY": ("P_elo",),
}

REGIME_FEATURES: dict[str, tuple[str, ...]] = {
    regime: tuple(col for grp in groups for col in FEATURE_GROUPS[grp])
    for regime, groups in REGIME_GROUPS.items()
}

ALL_MODEL_FEATURES: tuple[str, ...] = tuple(
    col for grp in (*NON_ELO_GROUP_ORDER, "P_elo") for col in FEATURE_GROUPS[grp]
)

FEATURE_TO_GROUP: dict[str, str] = {
    col: grp for grp, cols in FEATURE_GROUPS.items() for col in cols
}

DEFAULT_HALF_LIVES: tuple[float, ...] = (60.0, 120.0, 180.0, 365.0)


def assert_regime_isolation() -> None:
    """Programmatically verify feature group counts, zero overlaps, and strict regime isolation."""
    expected_counts = {
        "P_weather": 7,
        "P_fans": 5,
        "P_travel": 6,
        "P_rest": 9,
        "P_tm": 4,
        "P_mgr": 9,
        "P_xg": 10,
        "P_pagerank": 4,
        "P_elo": 6,
    }
    for grp, exp_n in expected_counts.items():
        cols = FEATURE_GROUPS[grp]
        if len(cols) != exp_n:
            raise AssertionError(f"Group {grp} expected {exp_n} features, got {len(cols)}: {cols}")
        if "match_id" in cols:
            raise AssertionError(f"Group {grp} must not contain 'match_id'")

    # Verify zero duplicate feature names across all groups
    seen: set[str] = set()
    for grp, cols in FEATURE_GROUPS.items():
        for col in cols:
            if col in seen:
                raise AssertionError(f"Duplicate feature column {col!r} across groups (found in {grp})")
            seen.add(col)

    # Verify reporting-only fan columns never leak into model features
    reporting_overlap = set(FANS_REPORTING_COLS).intersection(seen)
    if reporting_overlap:
        raise AssertionError(f"Reporting-only fan columns leaked into model features: {sorted(reporting_overlap)}")

    # Verify strict regime isolation
    main_cols = REGIME_FEATURES["MAIN_NO_ELO"]
    clean_cols = REGIME_FEATURES["CLEAN_NO_ELO_NO_PR"]
    elo_cols = REGIME_FEATURES["BENCH_ELO_ONLY"]

    if len(main_cols) != 54:
        raise AssertionError(f"MAIN_NO_ELO expected 54 features, got {len(main_cols)}")
    if len(clean_cols) != 50:
        raise AssertionError(f"CLEAN_NO_ELO_NO_PR expected 50 features, got {len(clean_cols)}")
    if len(elo_cols) != 6:
        raise AssertionError(f"BENCH_ELO_ONLY expected 6 features, got {len(elo_cols)}")

    bad_main_elo = [c for c in main_cols if c.startswith("elo_")]
    if bad_main_elo:
        raise AssertionError(f"MAIN_NO_ELO must contain ZERO elo_* columns, found: {bad_main_elo}")

    bad_clean_elo = [c for c in clean_cols if c.startswith("elo_")]
    bad_clean_pr = [c for c in clean_cols if c.startswith("pr_")]
    if bad_clean_elo or bad_clean_pr:
        raise AssertionError(
            f"CLEAN_NO_ELO_NO_PR must contain ZERO elo_* or pr_* columns, "
            f"found elo={bad_clean_elo}, pr={bad_clean_pr}"
        )

    bad_bench = [c for c in elo_cols if not c.startswith("elo_")]
    if bad_bench:
        raise AssertionError(f"BENCH_ELO_ONLY must contain ONLY elo_* columns, found: {bad_bench}")

    for regime, cols in REGIME_FEATURES.items():
        assert_no_odds_columns(cols, context=f"assert_regime_isolation:{regime}")


# Run assertion immediately at import time
assert_regime_isolation()


def load_elo_best_params(path: Path | str = OUTPUT_DIR / "elo_best_params.json") -> dict[str, float]:
    """Load pre-2018 tuned Elo hyperparameters from outputs/elo_best_params.json."""
    with open(Path(path), "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    params = payload.get("best_params", payload)
    return {
        "k0": float(params["k0"]),
        "lam": float(params["lam"]),
        "home_adv": float(params["home_adv"]),
        "revert_rate": float(params["revert_rate"]),
    }


def _extract_elo_kwargs(elo_params: dict[str, Any] | None) -> dict[str, float]:
    if elo_params is None:
        return load_elo_best_params()
    p = elo_params.get("best_params", elo_params)
    return {
        "k0": float(p["k0"]),
        "lam": float(p["lam"]),
        "home_adv": float(p["home_adv"]),
        "revert_rate": float(p["revert_rate"]),
    }


def _merge_feature_block(
    base_df: pd.DataFrame,
    block_df: pd.DataFrame,
    block_name: str,
) -> pd.DataFrame:
    """Safely merge a match_id-keyed feature block onto base_df (strict 1:1 check)."""
    overlap = [c for c in block_df.columns if c != "match_id" and c in base_df.columns]
    left = base_df.drop(columns=overlap) if overlap else base_df
    merged = left.merge(block_df, on="match_id", how="inner", validate="one_to_one")
    if len(merged) != len(base_df):
        raise AssertionError(
            f"Feature merge row mismatch on {block_name}: expected {len(base_df)}, got {len(merged)}"
        )
    return merged


def _assemble_non_xg_blocks_from_inputs(
    epl_matches_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    weather_df: pd.DataFrame,
    stadium_df: pd.DataFrame,
    travel_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    epl_schedule_df: pd.DataFrame,
    tm_valuations_df: pd.DataFrame,
    clubs_df: pd.DataFrame,
    manager_games_df: pd.DataFrame,
    elo_params: dict[str, Any] | None,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Pure in-memory builder for all feature groups EXCEPT P_xg (for fast halflife reuse)."""
    assert_regime_isolation()
    assert_no_odds_columns(epl_matches_df, context="assemble:epl_matches_df")
    assert_no_odds_columns(ledger_df, context="assemble:ledger_df")
    assert_no_odds_columns(target_df, context="assemble:target_df")

    elo_kw = _extract_elo_kwargs(elo_params)

    # Preserve canonical target metadata columns
    keep_meta = [
        c
        for c in (
            "match_id",
            "Date",
            "match_date",
            "Season",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG",
            "FTR",
            "raw_Date",
            "raw_HomeTeam",
            "raw_AwayTeam",
        )
        if c in target_df.columns
    ]
    out = target_df[keep_meta].copy().reset_index(drop=True)
    out["match_date"] = pd.to_datetime(out["match_date"])

    w_feats = build_weather_from_inputs(
        matches_df=epl_matches_df,
        target_df=target_df,
        weather_df=weather_df,
        stadium_df=stadium_df,
        lead_days=lead_days,
    )
    f_feats = build_fans_from_inputs(
        matches_df=epl_matches_df,
        target_df=target_df,
        attendance_df=attendance_df,
        stadium_df=stadium_df,
        travel_df=travel_df,
        lead_days=lead_days,
    )
    t_feats = build_travel_from_inputs(
        matches_df=epl_matches_df,
        target_df=target_df,
        travel_df=travel_df,
        lead_days=lead_days,
    )
    r_feats = build_rest_from_inputs(
        epl_schedule_df=epl_schedule_df,
        target_df=target_df,
        lead_days=lead_days,
    )
    tm_feats = build_tm_from_inputs(
        target_df=target_df,
        tm_valuations_df=tm_valuations_df,
        clubs_df=clubs_df,
        lead_days=lead_days,
    )
    mgr_feats = build_manager_from_inputs(
        target_df=target_df,
        manager_games_df=manager_games_df,
        lead_days=lead_days,
    )
    pr_feats = build_pagerank_from_inputs(
        matches_df=epl_matches_df,
        target_df=target_df,
        lead_days=lead_days,
    )
    elo_feats = build_elo_from_inputs(
        ledger_df=ledger_df,
        target_df=target_df,
        lead_days=lead_days,
        **elo_kw,
    )

    for name, blk in (
        ("P_weather", w_feats),
        ("P_fans", f_feats),
        ("P_travel", t_feats),
        ("P_rest", r_feats),
        ("P_tm", tm_feats),
        ("P_mgr", mgr_feats),
        ("P_pagerank", pr_feats),
        ("P_elo", elo_feats),
    ):
        out = _merge_feature_block(out, blk, name)

    assert_no_odds_columns(out, context="assemble_non_xg:output")
    return out


def assemble_features_from_inputs(
    epl_matches_df: pd.DataFrame,
    ledger_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    weather_df: pd.DataFrame,
    stadium_df: pd.DataFrame,
    travel_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    epl_schedule_df: pd.DataFrame,
    tm_valuations_df: pd.DataFrame,
    clubs_df: pd.DataFrame,
    manager_games_df: pd.DataFrame,
    xg_df: pd.DataFrame,
    elo_params: dict[str, Any] | None,
    lead_days: int = LEAD_DAYS,
    xg_half_life_days: float = 180.0,
) -> pd.DataFrame:
    """Pure in-memory feature assembler across all 9 feature groups + reporting metadata.

    Performs ZERO disk or network I/O when `elo_params` is supplied, enabling offline
    temporal-leakage mutation tests across every feature in all 3 regimes.
    """
    base = _assemble_non_xg_blocks_from_inputs(
        epl_matches_df=epl_matches_df,
        ledger_df=ledger_df,
        target_df=target_df,
        weather_df=weather_df,
        stadium_df=stadium_df,
        travel_df=travel_df,
        attendance_df=attendance_df,
        epl_schedule_df=epl_schedule_df,
        tm_valuations_df=tm_valuations_df,
        clubs_df=clubs_df,
        manager_games_df=manager_games_df,
        elo_params=elo_params,
        lead_days=lead_days,
    )
    xg_feats = build_xg_from_inputs(
        matches_df=epl_matches_df,
        target_df=target_df,
        xg_df=xg_df,
        lead_days=lead_days,
        half_life_days=xg_half_life_days,
    )
    full = _merge_feature_block(base, xg_feats, "P_xg")
    assert_no_odds_columns(full, context="assemble_features_from_inputs:output")

    # Ensure every expected model feature and reporting column exists
    missing_feats = [c for c in ALL_MODEL_FEATURES if c not in full.columns]
    if missing_feats:
        raise AssertionError(f"Assembled table missing model features: {missing_feats}")
    missing_rep = [c for c in FANS_REPORTING_COLS if c not in full.columns]
    if missing_rep:
        raise AssertionError(f"Assembled table missing reporting columns: {missing_rep}")

    return full


def load_all_raw_inputs(
    cutoff_date: str = CUTOFF_TEST_DATE,
    elo_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load all cached Wave 1 raw inputs once into memory (zero odds columns)."""
    clean_epl = load_clean_data()
    test_df = load_test_data()
    flipped_df = make_venue_flipped_test(test_df)

    # Full EPL match state (2000/01..2025/26 clean + 2026/27 E0 <= cutoff_date)
    epl_matches_all = _load_epl_matches_with_2627(
        clean_epl_df=clean_epl,
        cutoff_date=cutoff_date,
    )
    # Combined E0 + E1 ledger (<= cutoff_date) for Elo
    ledger_df = load_combined_ledger(
        clean_epl_df=clean_epl,
        cutoff_date=cutoff_date,
        include_e1=True,
        include_e0_2627=True,
    )

    stadium_df = load_stadium_metadata()
    weather_df = download_weather_data(stadium_df=stadium_df)
    travel_df = download_travel_matrix(stadium_df=stadium_df)
    attendance_df = download_attendance_data(clean_epl_df=clean_epl)
    epl_schedule_df = build_epl_schedule(clean_epl, include_2627=True)
    tm_valuations_df, clubs_df = load_tm_valuations_and_clubs()
    manager_games_df, manager_meta = load_manager_games(
        cutoff_date=cutoff_date,
        include_2627_snapshot=True,
    )
    xg_df, xg_meta = download_and_cache_real_xg(
        clean_epl_df=clean_epl,
        cutoff_date=cutoff_date,
    )
    if elo_params is not None:
        elo_params_resolved = _extract_elo_kwargs(elo_params)
    else:
        elo_params_path = OUTPUT_DIR / "elo_best_params.json"
        if not elo_params_path.exists():
            from src.elo import tune_elo_pre2018

            _, best_payload = tune_elo_pre2018(ledger_df, clean_epl)
            elo_params_resolved = _extract_elo_kwargs(best_payload)
        else:
            elo_params_resolved = load_elo_best_params(elo_params_path)

    return {
        "clean_epl_df": clean_epl,
        "test_df": test_df,
        "flipped_df": flipped_df,
        "epl_matches_df": epl_matches_all,
        "ledger_df": ledger_df,
        "stadium_df": stadium_df,
        "weather_df": weather_df,
        "travel_df": travel_df,
        "attendance_df": attendance_df,
        "epl_schedule_df": epl_schedule_df,
        "tm_valuations_df": tm_valuations_df,
        "clubs_df": clubs_df,
        "manager_games_df": manager_games_df,
        "manager_meta": manager_meta,
        "xg_df": xg_df,
        "xg_meta": xg_meta,
        "elo_params": elo_params_resolved,
    }


def _slice_study_splits(full_all: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split combined assembled table into study (2012/13-2025/26), test (-1..-10), and flipped (-101..-110)."""
    study_mask = (full_all["match_id"] >= 0) & (
        full_all["Season"].map(season_start_year) >= season_start_year(COMMON_START_SEASON)
    )
    study_df = full_all.loc[study_mask].sort_values("match_id", kind="mergesort").reset_index(drop=True)

    test_df = (
        full_all[full_all["match_id"].between(-10, -1)]
        .sort_values("match_id", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    flipped_df = (
        full_all[full_all["match_id"].between(-110, -101)]
        .sort_values("match_id", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )

    # Strict assertions per study specification
    if len(study_df) != 5320:
        raise AssertionError(f"Expected 5,320 study matches (2012/13-2025/26), got {len(study_df)}")
    if len(test_df) != 10:
        raise AssertionError(f"Expected 10 official test fixtures, got {len(test_df)}")
    if len(flipped_df) != 10:
        raise AssertionError(f"Expected 10 venue-flipped test fixtures, got {len(flipped_df)}")

    eval_mask = study_df["Season"].map(season_start_year) >= season_start_year(EVAL_START_SEASON)
    eval_sub = study_df.loc[eval_mask]
    if len(eval_sub) != 3040:
        raise AssertionError(f"Expected 3,040 evaluation matches (2018/19-2025/26), got {len(eval_sub)}")

    # Assert zero NaNs across all model features on study (especially eval 2018/19-2025/26), test, and flipped
    for tag, sub in (("study_2012_2025", study_df), ("eval_2018_2025", eval_sub), ("test", test_df), ("flipped", flipped_df)):
        nans = int(sub[list(ALL_MODEL_FEATURES)].isna().sum().sum())
        if nans != 0:
            bad_cols = sub[list(ALL_MODEL_FEATURES)].isna().sum()
            bad_cols = bad_cols[bad_cols > 0].to_dict()
            raise AssertionError(f"Found {nans} NaNs in {tag} model features: {bad_cols}")
        assert_no_odds_columns(sub, context=f"_slice_study_splits:{tag}")

    return {
        "study_df": study_df,
        "test_df": test_df,
        "flipped_df": flipped_df,
    }


def _make_combined_targets(raw: dict[str, Any]) -> pd.DataFrame:
    """Stack study targets (2012/13-2025/26) + official test (-1..-10) + flipped (-101..-110)."""
    clean_epl = raw["clean_epl_df"]
    study_targets = clean_epl[
        clean_epl["Season"].map(season_start_year) >= season_start_year(COMMON_START_SEASON)
    ][["match_id", "Date", "match_date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].copy()

    test_t = raw["test_df"][
        ["match_id", "Date", "match_date", "Season", "HomeTeam", "AwayTeam", "raw_Date", "raw_HomeTeam", "raw_AwayTeam"]
    ].copy()
    flip_t = raw["flipped_df"][
        ["match_id", "Date", "match_date", "Season", "HomeTeam", "AwayTeam", "raw_Date", "raw_HomeTeam", "raw_AwayTeam"]
    ].copy()

    combined = pd.concat([study_targets, test_t, flip_t], ignore_index=True, sort=False)
    return combined


def build_study_datasets(
    lead_days: int = LEAD_DAYS,
    xg_half_life_days: float = 180.0,
    raw_inputs: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build aligned study (2012/13-2025/26), test (10 official), and flipped (10) feature tables."""
    raw = raw_inputs if raw_inputs is not None else load_all_raw_inputs()
    combined_targets = _make_combined_targets(raw)

    full_all = assemble_features_from_inputs(
        epl_matches_df=raw["epl_matches_df"],
        ledger_df=raw["ledger_df"],
        target_df=combined_targets,
        weather_df=raw["weather_df"],
        stadium_df=raw["stadium_df"],
        travel_df=raw["travel_df"],
        attendance_df=raw["attendance_df"],
        epl_schedule_df=raw["epl_schedule_df"],
        tm_valuations_df=raw["tm_valuations_df"],
        clubs_df=raw["clubs_df"],
        manager_games_df=raw["manager_games_df"],
        xg_df=raw["xg_df"],
        elo_params=raw["elo_params"],
        lead_days=lead_days,
        xg_half_life_days=xg_half_life_days,
    )
    return _slice_study_splits(full_all)


def precompute_halflife_datasets(
    half_lives: tuple[float, ...] = DEFAULT_HALF_LIVES,
    lead_days: int = LEAD_DAYS,
    raw_inputs: dict[str, Any] | None = None,
) -> dict[float, dict[str, pd.DataFrame]]:
    """Build all non-xG blocks ONCE and swap only P_xg across requested half-lives."""
    raw = raw_inputs if raw_inputs is not None else load_all_raw_inputs()
    combined_targets = _make_combined_targets(raw)

    base_non_xg = _assemble_non_xg_blocks_from_inputs(
        epl_matches_df=raw["epl_matches_df"],
        ledger_df=raw["ledger_df"],
        target_df=combined_targets,
        weather_df=raw["weather_df"],
        stadium_df=raw["stadium_df"],
        travel_df=raw["travel_df"],
        attendance_df=raw["attendance_df"],
        epl_schedule_df=raw["epl_schedule_df"],
        tm_valuations_df=raw["tm_valuations_df"],
        clubs_df=raw["clubs_df"],
        manager_games_df=raw["manager_games_df"],
        elo_params=raw["elo_params"],
        lead_days=lead_days,
    )

    out: dict[float, dict[str, pd.DataFrame]] = {}
    for hl in half_lives:
        hl_f = float(hl)
        xg_feats = build_xg_from_inputs(
            matches_df=raw["epl_matches_df"],
            target_df=combined_targets,
            xg_df=raw["xg_df"],
            lead_days=lead_days,
            half_life_days=hl_f,
        )
        full_all = _merge_feature_block(base_non_xg, xg_feats, f"P_xg(h={hl_f})")
        out[hl_f] = _slice_study_splits(full_all)

    return out


if __name__ == "__main__":
    assert_regime_isolation()
    t0 = time.perf_counter()
    raw = load_all_raw_inputs()
    ds_map = precompute_halflife_datasets(half_lives=DEFAULT_HALF_LIVES, lead_days=LEAD_DAYS, raw_inputs=raw)
    dt = time.perf_counter() - t0
    print(f"Precomputed {len(ds_map)} half-life datasets at lead_days={LEAD_DAYS} in {dt:.2f}s")
    for hl, ds in ds_map.items():
        print(
            f"  h={hl:5.1f}d: study={ds['study_df'].shape}, "
            f"test={ds['test_df'].shape}, flipped={ds['flipped_df'].shape}"
        )
    print(
        "Regime feature counts:",
        {r: len(cols) for r, cols in REGIME_FEATURES.items()},
    )
    print(
        "Test sample preview (h=180.0d):\n",
        ds_map[180.0]["test_df"][
            [
                "match_id",
                "HomeTeam",
                "AwayTeam",
                "home_stadium",
                "home_capacity",
                "fc_est_attendance",
                "travel_dist_km",
                "rest_diff",
                "tm_log_diff",
                "xgd_ewm_diff",
                "pr_diff",
                "elo_diff",
            ]
        ].to_string(index=False),
    )
