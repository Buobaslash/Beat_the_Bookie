"""Leakage-free goal-based Elo benchmark (Hvattum & Arntzen 2010) and pre-2018 tuning."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    COMMON_START_SEASON,
    EVAL_START_SEASON,
    LEAD_DAYS,
    OUTPUT_DIR,
    RANDOM_SEED,
    assert_no_odds_columns,
    compute_season_label,
    season_start_year,
)
from src.eval import (
    encode_outcomes,
    evaluate_predictions,
    iter_expanding_season_splits,
)

ELO_FEATURE_COLUMNS: tuple[str, ...] = (
    "elo_home",
    "elo_away",
    "elo_diff",
    "elo_abs_diff",
    "elo_mean",
    "elo_win_prob_h",
)

TIER_INITIAL_RATING: dict[str, float] = {
    "E0": 1500.0,
    "E1": 1350.0,
}

DEFAULT_PRE2018_GRID: dict[str, tuple[float, ...]] = {
    "k0": (8.0, 10.0, 15.0, 20.0),
    "lam": (0.0, 0.5, 0.75, 1.0),
    "home_adv": (40.0, 60.0, 80.0),
    "revert_rate": (0.10, 0.20, 0.30),
}


def _tier_target_rating(tier: str) -> float:
    return TIER_INITIAL_RATING.get(str(tier), 1500.0)


def _read_rating_for_season(
    team: str,
    season_yr: int,
    tier: str,
    ratings: dict[str, float],
    last_season_yr: dict[str, int],
    revert_rate: float,
) -> float:
    """Read a club's rating adjusted deterministically for any elapsed summer breaks.

    Never mutates ``ratings`` or ``last_season_yr`` and never reads future ledger
    rows: summer reversion pulls strictly toward the known fixed tier mean
    (1500 for E0, 1350 for E1).
    """
    target_mean = _tier_target_rating(tier)
    if team not in ratings:
        return target_mean
    r = ratings[team]
    gap = season_yr - last_season_yr[team]
    if gap > 0 and revert_rate > 0.0:
        decay = (1.0 - revert_rate) ** gap
        r = decay * r + (1.0 - decay) * target_mean
    return r


def build_elo_from_inputs(
    ledger_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    k0: float = 10.0,
    lam: float = 1.0,
    home_adv: float = 60.0,
    revert_rate: float = 0.20,
) -> pd.DataFrame:
    """Compute strictly embargoed goal-based Elo features in memory.

    For every target match at date ``t``, ONLY ledger matches with
    ``ledger_date < t - pd.Timedelta(days=lead_days)`` (strict inequality) are
    incorporated into the Elo ratings. All state updates on the ledger are
    batched strictly by calendar date.

    Parameters
    ----------
    ledger_df:
        Chronological combined E0 + E1 ledger with columns
        ``match_date, HomeTeam, AwayTeam, FTHG, FTAG, FTR`` and optional
        ``Tier`` (defaults to ``"E0"``) and ``Season``.
    target_df:
        Target fixtures with columns ``match_id, match_date, HomeTeam, AwayTeam``
        and optional ``Season`` and ``Tier`` (defaults to ``"E0"``).
    lead_days:
        Forecast embargo horizon in calendar days (default: 40).
    k0, lam, home_adv, revert_rate:
        Hvattum & Arntzen (2010) goal-based Elo hyperparameters.

    Returns
    -------
    pd.DataFrame
        Keyed by ``match_id`` (in exact ``target_df`` row order) with columns:
        ``match_id, elo_home, elo_away, elo_diff, elo_abs_diff, elo_mean, elo_win_prob_h``.
    """
    assert_no_odds_columns(ledger_df, context="build_elo_from_inputs:ledger")
    assert_no_odds_columns(target_df, context="build_elo_from_inputs:target")

    n_target = len(target_df)
    if n_target == 0:
        return pd.DataFrame(columns=["match_id", *ELO_FEATURE_COLUMNS])

    # Prepare ledger grouped by calendar date (sorted strictly ascending)
    led = ledger_df.copy()
    led["match_date"] = pd.to_datetime(led["match_date"]).dt.normalize()
    if "Tier" not in led.columns:
        led["Tier"] = "E0"
    if "Season" not in led.columns:
        led["Season"] = [compute_season_label(ts) for ts in led["match_date"]]
    led = led.sort_values("match_date", kind="mergesort").reset_index(drop=True)

    led_dates_ns = led["match_date"].to_numpy(dtype="datetime64[ns]")
    led_homes = led["HomeTeam"].astype(str).to_numpy()
    led_aways = led["AwayTeam"].astype(str).to_numpy()
    led_tiers = led["Tier"].astype(str).to_numpy()
    led_season_yrs = led["Season"].map(season_start_year).to_numpy(dtype=np.int64)
    led_goal_diff_abs = np.abs(
        led["FTHG"].to_numpy(dtype=np.float64) - led["FTAG"].to_numpy(dtype=np.float64)
    )
    led_ftr = led["FTR"].astype(str).to_numpy()
    led_actual_h = np.where(led_ftr == "H", 1.0, np.where(led_ftr == "D", 0.5, 0.0))

    # Find date-batch slice boundaries in ledger
    n_led = len(led)
    if n_led > 0:
        change_idx = np.flatnonzero(led_dates_ns[1:] != led_dates_ns[:-1]) + 1
        batch_starts = np.concatenate(([0], change_idx))
        batch_ends = np.concatenate((change_idx, [n_led]))
        batch_dates = led_dates_ns[batch_starts]
    else:
        batch_starts = np.empty(0, dtype=np.int64)
        batch_ends = np.empty(0, dtype=np.int64)
        batch_dates = np.empty(0, dtype="datetime64[ns]")
    n_batches = len(batch_starts)

    # Prepare target fixtures sorted by cutoff_date = match_date - lead_days
    tgt_dates = pd.to_datetime(target_df["match_date"]).dt.normalize()
    tgt_cutoffs_ns = (tgt_dates - pd.Timedelta(days=int(lead_days))).to_numpy(
        dtype="datetime64[ns]"
    )
    tgt_homes = target_df["HomeTeam"].astype(str).to_numpy()
    tgt_aways = target_df["AwayTeam"].astype(str).to_numpy()
    tgt_tiers = (
        target_df["Tier"].astype(str).to_numpy()
        if "Tier" in target_df.columns
        else np.full(n_target, "E0", dtype=object)
    )
    if "Season" in target_df.columns:
        tgt_season_yrs = target_df["Season"].map(season_start_year).to_numpy(dtype=np.int64)
    else:
        tgt_season_yrs = np.array(
            [season_start_year(compute_season_label(ts)) for ts in tgt_dates],
            dtype=np.int64,
        )

    order = np.argsort(tgt_cutoffs_ns, kind="mergesort")

    elo_home = np.empty(n_target, dtype=np.float64)
    elo_away = np.empty(n_target, dtype=np.float64)

    ratings: dict[str, float] = {}
    last_season_yr: dict[str, int] = {}
    b_ptr = 0

    for pos in order:
        cutoff = tgt_cutoffs_ns[pos]

        # Advance ledger strictly for dates < cutoff (strict inequality enforces embargo)
        while b_ptr < n_batches and batch_dates[b_ptr] < cutoff:
            s_idx = int(batch_starts[b_ptr])
            e_idx = int(batch_ends[b_ptr])

            # Calendar-day batch update: compute all pre-match ratings & deltas first
            pre_r: dict[str, float] = {}
            deltas: dict[str, float] = {}
            day_season: dict[str, int] = {}

            for i in range(s_idx, e_idx):
                h_team = led_homes[i]
                a_team = led_aways[i]
                tier = led_tiers[i]
                s_yr = int(led_season_yrs[i])

                if h_team not in pre_r:
                    pre_r[h_team] = _read_rating_for_season(
                        h_team, s_yr, tier, ratings, last_season_yr, revert_rate
                    )
                if a_team not in pre_r:
                    pre_r[a_team] = _read_rating_for_season(
                        a_team, s_yr, tier, ratings, last_season_yr, revert_rate
                    )

                r_h = pre_r[h_team]
                r_a = pre_r[a_team]
                exp_h = 1.0 / (1.0 + 10.0 ** (-(r_h + home_adv - r_a) / 400.0))
                k_eff = k0 * ((1.0 + led_goal_diff_abs[i]) ** lam)
                delta = k_eff * (led_actual_h[i] - exp_h)

                deltas[h_team] = deltas.get(h_team, 0.0) + delta
                deltas[a_team] = deltas.get(a_team, 0.0) - delta
                day_season[h_team] = s_yr
                day_season[a_team] = s_yr

            for team, pre_val in pre_r.items():
                ratings[team] = pre_val + deltas[team]
                last_season_yr[team] = day_season[team]

            b_ptr += 1

        # Read target ratings without mutating state
        t_tier = tgt_tiers[pos]
        t_s_yr = int(tgt_season_yrs[pos])
        elo_home[pos] = _read_rating_for_season(
            tgt_homes[pos], t_s_yr, t_tier, ratings, last_season_yr, revert_rate
        )
        elo_away[pos] = _read_rating_for_season(
            tgt_aways[pos], t_s_yr, t_tier, ratings, last_season_yr, revert_rate
        )

    elo_diff = elo_home - elo_away
    elo_abs_diff = np.abs(elo_diff)
    elo_mean = 0.5 * (elo_home + elo_away)
    elo_win_prob_h = 1.0 / (1.0 + 10.0 ** (-(elo_diff + home_adv) / 400.0))

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_diff": elo_diff,
            "elo_abs_diff": elo_abs_diff,
            "elo_mean": elo_mean,
            "elo_win_prob_h": elo_win_prob_h,
        }
    )
    assert_no_odds_columns(out, context="build_elo_from_inputs:output")
    return out


# Public alias per specification
compute_goal_based_elo = build_elo_from_inputs


def fit_predict_elo_oof(
    elo_features: pd.DataFrame,
    epl_df: pd.DataFrame,
    start_eval_season: str = EVAL_START_SEASON,
    min_train_season: str = COMMON_START_SEASON,
    lead_days: int = LEAD_DAYS,
    c_reg: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run expanding-season multinomial LogisticRegression on the 6 Elo features."""
    merged = epl_df[["match_id", "match_date", "Season", "FTR"]].merge(
        elo_features, on="match_id", how="inner", validate="one_to_one"
    )
    if len(merged) != len(epl_df):
        raise AssertionError(
            f"Elo feature merge mismatch: expected {len(epl_df)} rows, got {len(merged)}."
        )

    X_all = merged[list(ELO_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_all = encode_outcomes(merged["FTR"].to_numpy())

    val_indices: list[np.ndarray] = []
    val_probs: list[np.ndarray] = []

    for _season, tr_idx, va_idx in iter_expanding_season_splits(
        merged,
        start_eval_season=start_eval_season,
        min_train_season=min_train_season,
        lead_days=lead_days,
    ):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )
        pipe.fit(X_all[tr_idx], y_all[tr_idx])
        clf = pipe.named_steps["clf"]
        if list(clf.classes_) != [0, 1, 2]:
            raise AssertionError(f"Unexpected LogisticRegression class order: {clf.classes_}")
        probs = pipe.predict_proba(X_all[va_idx])
        val_indices.append(va_idx)
        val_probs.append(probs)

    oof_idx = np.concatenate(val_indices)
    oof_probs = np.vstack(val_probs)
    oof_y = y_all[oof_idx]
    oof_meta = merged.iloc[oof_idx][["match_id", "match_date", "Season", "FTR"]].reset_index(
        drop=True
    )
    return oof_y, oof_probs, oof_meta


def tune_elo_pre2018(
    ledger_df: pd.DataFrame,
    epl_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    output_path: Path | str = OUTPUT_DIR / "elo_tuning_grid.csv",
    best_params_path: Path | str | None = None,
    param_grid: dict[str, tuple[float, ...]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Grid-search Elo hyperparameters strictly on pre-2018 inner folds (2014/15-2017/18).

    Training starts at 2012/13; 2018/19-2025/26 is completely excluded before tuning
    begins so zero test/evaluation seasons are ever touched.
    """
    grid = param_grid or DEFAULT_PRE2018_GRID
    out_csv = Path(output_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if best_params_path is None:
        best_json = out_csv.parent / "elo_best_params.json"
    else:
        best_json = Path(best_params_path)
        best_json.parent.mkdir(parents=True, exist_ok=True)

    # Hard-exclude 2018/19+ before tuning so outer evaluation folds are physically unreachable
    eval_start_yr = season_start_year(EVAL_START_SEASON)
    pre2018_mask = epl_df["Season"].map(season_start_year) < eval_start_yr
    epl_pre = epl_df.loc[pre2018_mask].copy().reset_index(drop=True)
    max_pre_date = pd.to_datetime(epl_pre["match_date"]).max()
    ledger_pre = ledger_df[pd.to_datetime(ledger_df["match_date"]) <= max_pre_date].copy()

    # Pre-compute expanding splits on pre-2018 EPL data (2014/15-2017/18, N=1,520)
    splits = list(
        iter_expanding_season_splits(
            epl_pre,
            start_eval_season="2014/15",
            min_train_season=COMMON_START_SEASON,
            lead_days=lead_days,
        )
    )
    eval_seasons_used = [s for s, _, _ in splits]
    if eval_seasons_used != ["2014/15", "2015/16", "2016/17", "2017/18"]:
        raise AssertionError(f"Unexpected pre-2018 tuning seasons: {eval_seasons_used}")

    y_pre = encode_outcomes(epl_pre["FTR"].to_numpy())
    results: list[dict[str, Any]] = []

    combos = list(
        itertools.product(
            grid["k0"], grid["lam"], grid["home_adv"], grid["revert_rate"]
        )
    )
    for k0, lam, home_adv, revert_rate in combos:
        elo_df = build_elo_from_inputs(
            ledger_pre,
            epl_pre,
            lead_days=lead_days,
            k0=float(k0),
            lam=float(lam),
            home_adv=float(home_adv),
            revert_rate=float(revert_rate),
        )
        X_pre = elo_df[list(ELO_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)

        fold_y: list[np.ndarray] = []
        fold_p: list[np.ndarray] = []
        for _season, tr_idx, va_idx in splits:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.0,
                            max_iter=1000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            )
            pipe.fit(X_pre[tr_idx], y_pre[tr_idx])
            fold_y.append(y_pre[va_idx])
            fold_p.append(pipe.predict_proba(X_pre[va_idx]))

        metrics = evaluate_predictions(np.concatenate(fold_y), np.vstack(fold_p))
        results.append(
            {
                "k0": float(k0),
                "lam": float(lam),
                "home_adv": float(home_adv),
                "revert_rate": float(revert_rate),
                **metrics,
            }
        )

    grid_df = (
        pd.DataFrame(results)
        .sort_values(["rps", "log_loss"], ascending=[True, True])
        .reset_index(drop=True)
    )
    grid_df.to_csv(out_csv, index=False)

    best_row = grid_df.iloc[0].to_dict()
    best_payload: dict[str, Any] = {
        "tuning_seasons": eval_seasons_used,
        "min_train_season": COMMON_START_SEASON,
        "lead_days": int(lead_days),
        "n_val_matches": int(best_row["n"]),
        "n_grid_combos": int(len(grid_df)),
        "best_params": {
            "k0": float(best_row["k0"]),
            "lam": float(best_row["lam"]),
            "home_adv": float(best_row["home_adv"]),
            "revert_rate": float(best_row["revert_rate"]),
        },
        "pre2018_oof_metrics": {
            k: float(best_row[k])
            for k in (
                "rps",
                "log_loss",
                "ignorance",
                "brier",
                "accuracy",
                "macro_f1",
                "draw_auc",
                "draw_f1",
                "ece",
                "classwise_ece",
            )
        },
    }
    with open(best_json, "w", encoding="utf-8") as fh:
        json.dump(best_payload, fh, indent=2)

    return grid_df, best_payload


if __name__ == "__main__":
    from src.clean import load_clean_data, load_combined_ledger

    clean_df = load_clean_data()
    ledger_df = load_combined_ledger(clean_df)
    grid_df, best_info = tune_elo_pre2018(ledger_df, clean_df)
    print(f"Pre-2018 Elo grid search complete ({len(grid_df)} combos):")
    print("Top 5 configs:")
    print(grid_df.head(5)[["k0", "lam", "home_adv", "revert_rate", "rps", "log_loss", "brier", "accuracy", "ece"]].to_string(index=False))
    print("\nBest params JSON:")
    print(json.dumps(best_info, indent=2))
