"""Attendance acquisition, COVID-decoupled home/away fan forecasts, and EPL-only rest/congestion features."""

from __future__ import annotations

import io
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.config import (
    CACHE_DIR,
    CANONICAL_TEAM_SET,
    CUTOFF_TEST_DATE,
    LEAD_DAYS,
    TEST_MATCH_DATE,
    TEST_SEASON,
    assert_no_odds_columns,
    canonicalize_team,
    compute_season_label,
)
from src.data_weather_travel import (
    download_travel_matrix,
    load_stadium_metadata,
    resolve_stadium_for_matches,
)

ATTENDANCE_CACHE_PATH: Path = CACHE_DIR / "attendance.csv"
REST_2627_AUDIT_PATH: Path = CACHE_DIR / "rest_2627_audit.json"

TM_GAMES_URL: str = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/games.csv.gz"
REZA_ATTENDANCE_URL: str = (
    "https://raw.githubusercontent.com/RezaGooner/english-premier-league-match-dataset/"
    "main/Data/EPL_Match_Data_2000_2026.csv"
)
FPL_BOOTSTRAP_URL: str = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL: str = "https://fantasy.premierleague.com/api/fixtures/"

# Extra aliases found in RezaGooner dataset
_EXTRA_TEAM_ALIASES: dict[str, str] = {
    "Nottingham": "Nott'm Forest",
    "Sheffield": "Sheffield United",
}

FANS_MODEL_COLS: tuple[str, ...] = (
    "is_closed_doors",
    "decoupled_cap_util",
    "decoupled_log_att",
    "decoupled_away_share",
    "decoupled_away_share_x_dist",
)

FANS_REPORTING_COLS: tuple[str, ...] = (
    "home_stadium",
    "home_capacity",
    "fc_cap_util_ewma",
    "fc_cap_util_slope",
    "fc_cap_util_trend",
    "fc_est_attendance",
    "fc_est_home_fans",
    "fc_est_away_fans",
    "fc_est_away_share",
    "fc_away_share_x_dist",
)

REST_FEATURE_COLS: tuple[str, ...] = (
    "rest_days_home",
    "rest_days_away",
    "rest_diff",
    "short_rest_home",
    "short_rest_away",
    "short_rest_diff",
    "congestion_14d_home",
    "congestion_14d_away",
    "congestion_14d_diff",
)


def _dates_to_epoch_days(series: pd.Series) -> np.ndarray:
    """Convert datetime-like Series to int64 days since 1970-01-01 (Pandas 3.0 safe)."""
    dt = pd.to_datetime(series)
    return (dt - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)


def _canon_team_ext(name: str, strict: bool = True) -> str:
    """Canonicalize team name including RezaGooner short aliases."""
    s = str(name).strip()
    s = _EXTRA_TEAM_ALIASES.get(s, s)
    return canonicalize_team(s, strict=strict)


def _is_closed_doors_series(dates: pd.Series) -> np.ndarray:
    """Return int64 0/1 indicator for EPL behind-closed-doors COVID window."""
    dt = pd.to_datetime(dates)
    return (
        (dt >= pd.Timestamp("2020-06-17")) & (dt <= pd.Timestamp("2021-05-23"))
    ).astype(np.int64).to_numpy()


def download_attendance_data(
    clean_epl_df: pd.DataFrame | None = None,
    cache_path: Path | str = ATTENDANCE_CACHE_PATH,
    force: bool = False,
) -> pd.DataFrame:
    """Download and harmonize clean EPL match attendance from Transfermarkt R2 + RezaGooner backfill.

    Strict Betting-Odds Ban:
    - RezaGooner CSV is streamed/read in memory with explicit allow-list
      ``['Year', 'Month', 'Day', 'HomeTeam', 'AwayTeam', 'Attendance']`` ONLY.
    - No raw third-party CSV containing odds is ever written to disk.
    - Cached file strictly contains ``match_date, HomeTeam, AwayTeam, attendance``.
    """
    out = Path(cache_path)
    if out.exists() and not force:
        df = pd.read_csv(out)
        assert_no_odds_columns(df, context="download_attendance_data:cached")
        return df

    session = requests.Session()
    session.headers.update({"User-Agent": "COMP0036-EPL-Research/1.0"})

    # 1. Primary source (2012/13..2025/26): Transfermarkt R2 games.csv.gz
    tm_records: dict[tuple[int, str, str], float] = {}
    tm_pair_dates: dict[tuple[str, str], list[tuple[int, float]]] = {}
    try:
        resp_tm = session.get(TM_GAMES_URL, timeout=45.0)
        resp_tm.raise_for_status()
        tm_df = pd.read_csv(
            io.BytesIO(resp_tm.content),
            compression="gzip",
            usecols=["competition_id", "date", "home_club_name", "away_club_name", "attendance"],
        )
        assert_no_odds_columns(tm_df, context="download_attendance_data:tm_raw")
        gb1 = tm_df[tm_df["competition_id"] == "GB1"].copy()
        gb1["match_date"] = pd.to_datetime(gb1["date"], errors="coerce")
        gb1 = gb1.dropna(subset=["match_date", "home_club_name", "away_club_name"]).copy()
        gb1["HomeTeam"] = gb1["home_club_name"].map(lambda x: _canon_team_ext(x, strict=False))
        gb1["AwayTeam"] = gb1["away_club_name"].map(lambda x: _canon_team_ext(x, strict=False))
        gb1 = gb1[
            gb1["HomeTeam"].isin(CANONICAL_TEAM_SET) & gb1["AwayTeam"].isin(CANONICAL_TEAM_SET)
        ].copy()
        gb1["attendance"] = pd.to_numeric(gb1["attendance"], errors="coerce")
        gb1_days = _dates_to_epoch_days(gb1["match_date"])
        for d_val, ht, at, att in zip(
            gb1_days, gb1["HomeTeam"].to_numpy(), gb1["AwayTeam"].to_numpy(), gb1["attendance"].to_numpy()
        ):
            if np.isfinite(att) and att >= 0:
                tm_records[(int(d_val), str(ht), str(at))] = float(att)
                tm_pair_dates.setdefault((str(ht), str(at)), []).append((int(d_val), float(att)))
    except Exception as exc:
        print(f"[warn] Transfermarkt games.csv.gz fetch issue: {exc}")

    # 2. Backfill source (2000/01..2025/26, e.g. pre-2012 & rare TM gaps): RezaGooner allow-list in memory ONLY
    reza_records: dict[tuple[int, str, str], float] = {}
    reza_pair_dates: dict[tuple[str, str], list[tuple[int, float]]] = {}
    try:
        resp_rz = session.get(REZA_ATTENDANCE_URL, timeout=45.0)
        resp_rz.raise_for_status()
        allowed_reza = {"Year", "Month", "Day", "HomeTeam", "AwayTeam", "Attendance"}
        rz_df = pd.read_csv(
            io.BytesIO(resp_rz.content),
            usecols=lambda c: str(c).strip() in allowed_reza,
        )
        rz_df.columns = [str(c).strip() for c in rz_df.columns]
        assert_no_odds_columns(rz_df, context="download_attendance_data:reza_allowlist")
        rz_df["match_date"] = pd.to_datetime(
            dict(
                year=pd.to_numeric(rz_df["Year"], errors="coerce"),
                month=pd.to_numeric(rz_df["Month"], errors="coerce"),
                day=pd.to_numeric(rz_df["Day"], errors="coerce"),
            ),
            errors="coerce",
        )
        rz_df = rz_df.dropna(subset=["match_date", "HomeTeam", "AwayTeam"]).copy()
        rz_df["HomeTeam"] = rz_df["HomeTeam"].map(lambda x: _canon_team_ext(x, strict=False))
        rz_df["AwayTeam"] = rz_df["AwayTeam"].map(lambda x: _canon_team_ext(x, strict=False))
        rz_df = rz_df[
            rz_df["HomeTeam"].isin(CANONICAL_TEAM_SET) & rz_df["AwayTeam"].isin(CANONICAL_TEAM_SET)
        ].copy()
        rz_df["Attendance"] = pd.to_numeric(rz_df["Attendance"], errors="coerce")
        rz_days = _dates_to_epoch_days(rz_df["match_date"])
        for d_val, ht, at, att in zip(
            rz_days, rz_df["HomeTeam"].to_numpy(), rz_df["AwayTeam"].to_numpy(), rz_df["Attendance"].to_numpy()
        ):
            if np.isfinite(att) and att >= 0:
                reza_records[(int(d_val), str(ht), str(at))] = float(att)
                reza_pair_dates.setdefault((str(ht), str(at)), []).append((int(d_val), float(att)))
    except Exception as exc:
        print(f"[warn] RezaGooner attendance backfill issue: {exc}")

    def _lookup_with_tolerance(
        exact_map: dict[tuple[int, str, str], float],
        pair_map: dict[tuple[str, str], list[tuple[int, float]]],
        d_val: int,
        ht: str,
        at: str,
        tol_days: int = 2,
    ) -> float | None:
        val = exact_map.get((d_val, ht, at))
        if val is not None:
            return val
        cands = pair_map.get((ht, at))
        if not cands:
            return None
        best_val = None
        best_gap = tol_days + 1
        for cd, catt in cands:
            gap = abs(cd - d_val)
            if gap <= tol_days and gap < best_gap:
                best_gap = gap
                best_val = catt
        return best_val

    # 3. Align directly to clean EPL training schedule when available; else union of TM + Reza
    if clean_epl_df is None:
        from src.clean import load_clean_data

        clean_epl_df = load_clean_data()

    epl_days = _dates_to_epoch_days(clean_epl_df["match_date"])
    epl_closed = (
        clean_epl_df["is_closed_doors"].to_numpy(dtype=np.int64)
        if "is_closed_doors" in clean_epl_df.columns
        else _is_closed_doors_series(clean_epl_df["match_date"])
    )
    epl_dates_str = pd.to_datetime(clean_epl_df["match_date"]).dt.strftime("%Y-%m-%d").to_numpy()
    epl_homes = clean_epl_df["HomeTeam"].to_numpy()
    epl_aways = clean_epl_df["AwayTeam"].to_numpy()

    rows: list[dict[str, Any]] = []
    for d_str, d_val, ht, at, is_cd in zip(epl_dates_str, epl_days, epl_homes, epl_aways, epl_closed):
        ht_s = str(ht)
        at_s = str(at)
        if int(is_cd) == 1:
            att_val: float = 0.0
        else:
            tm_v = _lookup_with_tolerance(tm_records, tm_pair_dates, int(d_val), ht_s, at_s, tol_days=2)
            rz_v = _lookup_with_tolerance(reza_records, reza_pair_dates, int(d_val), ht_s, at_s, tol_days=2)
            # Prefer positive Transfermarkt value; backfill with positive Reza value if TM missing/0
            if tm_v is not None and tm_v > 0:
                att_val = tm_v
            elif rz_v is not None and rz_v > 0:
                att_val = rz_v
            elif tm_v is not None:
                att_val = tm_v
            elif rz_v is not None:
                att_val = rz_v
            else:
                att_val = np.nan
        rows.append(
            {
                "match_date": d_str,
                "HomeTeam": ht_s,
                "AwayTeam": at_s,
                "attendance": att_val,
            }
        )

    att_df = pd.DataFrame(rows, columns=["match_date", "HomeTeam", "AwayTeam", "attendance"])
    assert_no_odds_columns(att_df, context="download_attendance_data:save")
    out.parent.mkdir(parents=True, exist_ok=True)
    att_df.to_csv(out, index=False)
    return att_df


def _ols_slope(vals: list[float]) -> float:
    """Compute simple OLS linear slope over x = 0..k-1 for k >= 5."""
    k = len(vals)
    if k < 5:
        return 0.0
    x_mean = 0.5 * (k - 1)
    y_mean = sum(vals) / k
    num = 0.0
    den = 0.0
    for idx, y in enumerate(vals):
        dx = idx - x_mean
        num += dx * (y - y_mean)
        den += dx * dx
    return num / den if den > 1e-12 else 0.0


def build_fans_from_inputs(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    stadium_df: pd.DataFrame,
    travel_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Pure in-memory builder for forecastable attendance, home/away fan split, and COVID-decoupled features.

    Leakage guarantees:
    - Uses strictly historical open-doors matches with ``hist_date < target_date - lead_days``
      batched by calendar date.
    - Expanding league open-doors means are computed strictly ``< target_date - lead_days``.
    - Closed-doors matches (``is_closed_doors == 1``) have ``decoupled_* = 0.0`` so linear models
      never experience a -25 SD COVID out-of-distribution blowup.
    """
    assert_no_odds_columns(matches_df, context="build_fans_from_inputs:matches")
    assert_no_odds_columns(target_df, context="build_fans_from_inputs:target")
    assert_no_odds_columns(attendance_df, context="build_fans_from_inputs:attendance")

    all_cols = ["match_id", *FANS_MODEL_COLS, *FANS_REPORTING_COLS]
    if len(target_df) == 0:
        return pd.DataFrame(columns=all_cols)

    # 1. Travel distance lookup
    pair_dist: dict[tuple[str, str], float] = {}
    for fc, tc, dk in zip(
        travel_df["from_club"].to_numpy(),
        travel_df["to_club"].to_numpy(),
        travel_df["dist_km"].to_numpy(dtype=np.float64),
    ):
        pair_dist[
            (canonicalize_team(str(fc), strict=False), canonicalize_team(str(tc), strict=False))
        ] = float(dk)

    def _dist_km(away_club: str, home_club: str) -> float:
        if away_club == home_club:
            return 0.0
        val = pair_dist.get((away_club, home_club))
        if val is not None:
            return val
        val_rev = pair_dist.get((home_club, away_club))
        if val_rev is not None:
            return val_rev
        return 150.0

    # 2. Build attendance lookup keyed by (epoch_day, HomeTeam, AwayTeam)
    att_lookup: dict[tuple[int, str, str], float] = {}
    if len(attendance_df) > 0:
        att_date_col = "match_date" if "match_date" in attendance_df.columns else "Date"
        att_days = _dates_to_epoch_days(attendance_df[att_date_col])
        att_homes = [canonicalize_team(str(t), strict=False) for t in attendance_df["HomeTeam"].to_numpy()]
        att_aways = [canonicalize_team(str(t), strict=False) for t in attendance_df["AwayTeam"].to_numpy()]
        att_col = "attendance" if "attendance" in attendance_df.columns else "Attendance"
        att_vals = pd.to_numeric(attendance_df[att_col], errors="coerce").to_numpy(dtype=np.float64)
        for d_val, ht, at, av in zip(att_days, att_homes, att_aways, att_vals):
            if np.isfinite(av):
                att_lookup[(int(d_val), ht, at)] = float(av)

    # 3. Prepare historical matches strictly sorted by calendar date
    hist = matches_df.copy()
    hist["h_date"] = pd.to_datetime(hist["match_date"])
    hist = hist.sort_values("h_date", kind="mergesort").reset_index(drop=True)
    hist_stad = resolve_stadium_for_matches(hist, stadium_df)
    hist_days = _dates_to_epoch_days(hist["h_date"])
    hist_homes = [canonicalize_team(str(t), strict=False) for t in hist["HomeTeam"].to_numpy()]
    hist_aways = [canonicalize_team(str(t), strict=False) for t in hist["AwayTeam"].to_numpy()]
    hist_stads = hist_stad["stadium_name"].to_numpy()
    hist_caps = hist_stad["capacity"].to_numpy(dtype=np.float64)
    hist_closed = (
        hist["is_closed_doors"].to_numpy(dtype=np.int64)
        if "is_closed_doors" in hist.columns
        else _is_closed_doors_series(hist["h_date"])
    )

    # 4. Prepare target metadata
    tgt_stad = resolve_stadium_for_matches(target_df, stadium_df)
    tgt_days = _dates_to_epoch_days(target_df["match_date"])
    tgt_cutoff_days = tgt_days - int(lead_days)
    tgt_homes = [canonicalize_team(str(t), strict=False) for t in target_df["HomeTeam"].to_numpy()]
    tgt_aways = [canonicalize_team(str(t), strict=False) for t in target_df["AwayTeam"].to_numpy()]
    tgt_stads = tgt_stad["stadium_name"].to_numpy()
    tgt_caps = tgt_stad["capacity"].to_numpy(dtype=np.float64)
    tgt_closed = (
        target_df["is_closed_doors"].to_numpy(dtype=np.int64)
        if "is_closed_doors" in target_df.columns
        else _is_closed_doors_series(target_df["match_date"])
    )

    n_tgt = len(target_df)
    out_ewma = np.empty(n_tgt, dtype=np.float64)
    out_slope = np.empty(n_tgt, dtype=np.float64)
    out_trend = np.empty(n_tgt, dtype=np.float64)
    out_est_att = np.empty(n_tgt, dtype=np.float64)
    out_home_fans = np.empty(n_tgt, dtype=np.float64)
    out_away_fans = np.empty(n_tgt, dtype=np.float64)
    out_away_share = np.empty(n_tgt, dtype=np.float64)
    out_away_x_dist = np.empty(n_tgt, dtype=np.float64)
    out_dec_cap = np.empty(n_tgt, dtype=np.float64)
    out_dec_log = np.empty(n_tgt, dtype=np.float64)
    out_dec_away = np.empty(n_tgt, dtype=np.float64)
    out_dec_away_dist = np.empty(n_tgt, dtype=np.float64)

    # State variables updated strictly by calendar date < cutoff_day
    ewma_alpha = 0.15
    shrink_m = 3.0
    # Calendar time-decay on club-stadium effective weight (half-life = 365.25 days)
    # ensures clubs returning after multi-year relegation smoothly shrink toward current league mean.
    decay_lambda = math.log(2.0) / 365.25
    # Per (HomeTeam, stadium_name) -> [last_day, eff_n, raw_ewma, deque((day, util), maxlen=20)]
    club_stad_state: dict[tuple[str, str], list[Any]] = {}

    league_n = 0
    league_sum_cap = 0.0
    league_sum_log = 0.0
    league_sum_away = 0.0

    # Priors before sufficient open-doors league history (< 20 matches)
    prior_open_mean = 0.95
    prior_open_log_mean = 10.4
    prior_open_away_mean = 0.075

    order = np.argsort(tgt_cutoff_days, kind="mergesort")
    n_hist = len(hist)
    h_ptr = 0

    for idx in order:
        cut_d = int(tgt_cutoff_days[idx])
        # Batch ingest all historical matches strictly before cut_d by calendar date
        while h_ptr < n_hist and int(hist_days[h_ptr]) < cut_d:
            cur_day = int(hist_days[h_ptr])
            batch_end = h_ptr
            while batch_end < n_hist and int(hist_days[batch_end]) == cur_day:
                batch_end += 1
            for k in range(h_ptr, batch_end):
                if int(hist_closed[k]) == 1:
                    continue
                ht = hist_homes[k]
                at = hist_aways[k]
                cap = float(hist_caps[k])
                if cap <= 0.0:
                    continue
                att = att_lookup.get((cur_day, ht, at))
                if att is None or not np.isfinite(att) or att <= 0.0:
                    continue
                # Skip corrupted placeholder open-doors records (e.g. 2,000 flat placeholders)
                if att / cap < 0.20:
                    continue
                util = float(np.clip(att / cap, 0.25, 1.02))
                stad_key = (ht, str(hist_stads[k]))
                rec = club_stad_state.get(stad_key)
                if rec is None:
                    dq: deque[tuple[int, float]] = deque([(cur_day, util)], maxlen=20)
                    club_stad_state[stad_key] = [cur_day, 1.0, util, dq]
                else:
                    dt_d = float(cur_day - int(rec[0]))
                    decay_f = math.exp(-decay_lambda * dt_d) if dt_d > 0.0 else 1.0
                    rec[0] = cur_day
                    rec[1] = float(rec[1]) * decay_f + 1.0
                    rec[2] = (1.0 - ewma_alpha) * float(rec[2]) + ewma_alpha * util
                    rec[3].append((cur_day, util))

                # Update expanding league open-doors means
                d_km = _dist_km(at, ht)
                away_base_h = min(3000.0, 0.10 * cap)
                t_decay_h = float(np.clip(math.exp(-d_km / 600.0), 0.55, 1.0))
                away_fans_h = min(away_base_h * t_decay_h, 0.25 * att)
                away_share_h = away_fans_h / max(att, 1.0)

                league_n += 1
                league_sum_cap += util
                league_sum_log += math.log1p(att)
                league_sum_away += away_share_h

            h_ptr = batch_end

        if league_n >= 20:
            l_open_mean = league_sum_cap / league_n
            l_open_log = league_sum_log / league_n
            l_open_away = league_sum_away / league_n
        else:
            l_open_mean = prior_open_mean
            l_open_log = prior_open_log_mean
            l_open_away = prior_open_away_mean

        ht_t = tgt_homes[idx]
        at_t = tgt_aways[idx]
        cap_t = float(tgt_caps[idx])
        is_cd_t = int(tgt_closed[idx])
        stad_key_t = (ht_t, str(tgt_stads[idx]))
        rec_t = club_stad_state.get(stad_key_t)
        if rec_t is None:
            ewma_t = l_open_mean
            slope_t = 0.0
        else:
            dt_q = float(cut_d - int(rec_t[0]))
            decay_q = math.exp(-decay_lambda * dt_q) if dt_q > 0.0 else 1.0
            eff_n = float(rec_t[1]) * decay_q
            ewma_t = (eff_n * float(rec_t[2]) + shrink_m * l_open_mean) / (eff_n + shrink_m)
            recent_vals = [u for (d_ev, u) in rec_t[3] if (cut_d - d_ev) <= 730]
            slope_t = _ols_slope(recent_vals)

        slope_step = float(np.clip(slope_t * 2.0, -0.05, 0.05))
        trend_t = float(np.clip(ewma_t + slope_step, 0.25, 1.02))

        d_km_t = _dist_km(at_t, ht_t)
        if is_cd_t == 1:
            est_att_t = 0.0
            away_fans_t = 0.0
            home_fans_t = 0.0
            away_share_t = 0.0
            away_x_dist_t = 0.0
            dec_cap_t = 0.0
            dec_log_t = 0.0
            dec_away_t = 0.0
            dec_away_dist_t = 0.0
        else:
            est_att_t = trend_t * cap_t
            away_base_t = min(3000.0, 0.10 * cap_t)
            t_decay_t = float(np.clip(math.exp(-d_km_t / 600.0), 0.55, 1.0))
            away_fans_t = min(away_base_t * t_decay_t, 0.25 * est_att_t)
            home_fans_t = max(est_att_t - away_fans_t, 0.0)
            away_share_t = away_fans_t / max(est_att_t, 1.0)
            away_x_dist_t = away_share_t * math.log1p(d_km_t)
            dec_cap_t = trend_t - l_open_mean
            dec_log_t = math.log1p(est_att_t) - l_open_log
            dec_away_t = away_share_t - l_open_away
            dec_away_dist_t = away_x_dist_t - (l_open_away * 4.5)

        out_ewma[idx] = ewma_t
        out_slope[idx] = slope_t
        out_trend[idx] = trend_t
        out_est_att[idx] = est_att_t
        out_home_fans[idx] = home_fans_t
        out_away_fans[idx] = away_fans_t
        out_away_share[idx] = away_share_t
        out_away_x_dist[idx] = away_x_dist_t
        out_dec_cap[idx] = dec_cap_t
        out_dec_log[idx] = dec_log_t
        out_dec_away[idx] = dec_away_t
        out_dec_away_dist[idx] = dec_away_dist_t

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "is_closed_doors": tgt_closed.astype(np.int64),
            "decoupled_cap_util": out_dec_cap,
            "decoupled_log_att": out_dec_log,
            "decoupled_away_share": out_dec_away,
            "decoupled_away_share_x_dist": out_dec_away_dist,
            "home_stadium": tgt_stads.astype(str),
            "home_capacity": tgt_caps.astype(np.int64),
            "fc_cap_util_ewma": out_ewma,
            "fc_cap_util_slope": out_slope,
            "fc_cap_util_trend": out_trend,
            "fc_est_attendance": out_est_att,
            "fc_est_home_fans": out_home_fans,
            "fc_est_away_fans": out_away_fans,
            "fc_est_away_share": out_away_share,
            "fc_away_share_x_dist": out_away_x_dist,
        }
    )
    assert_no_odds_columns(out, context="build_fans_from_inputs:out")
    return out


def fetch_2627_epl_schedule(
    test_df: pd.DataFrame | None = None,
    audit_path: Path | str = REST_2627_AUDIT_PATH,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch published 2026/27 EPL fixture calendar (FPL API) and save audit JSON.

    Falls back gracefully to standard GW22 = 2027-01-23 (7 days before 2027-01-30) if
    the FPL API is unavailable or does not cover the 20 test clubs.
    """
    out = Path(audit_path)
    if out.exists() and not force:
        with open(out, "r", encoding="utf-8") as fh:
            audit = json.load(fh)
        fixtures = audit.get("fixtures_pre_test", [])
        sched_df = pd.DataFrame(fixtures, columns=["match_date", "HomeTeam", "AwayTeam"])
        if len(sched_df) > 0:
            sched_df["match_date"] = pd.to_datetime(sched_df["match_date"])
        return sched_df, audit

    session = requests.Session()
    session.headers.update({"User-Agent": "COMP0036-EPL-Research/1.0"})

    if test_df is None:
        from src.clean import load_test_data

        test_df = load_test_data()
    expected_clubs = sorted(set(test_df["HomeTeam"]).union(set(test_df["AwayTeam"])))

    fixtures_pre_test: list[dict[str, Any]] = []
    source = "fpl_api"
    error_msg: str | None = None
    gw21_22_summary: list[dict[str, Any]] = []

    try:
        rb = session.get(FPL_BOOTSTRAP_URL, timeout=20.0)
        rb.raise_for_status()
        boot = rb.json()
        id_to_team = {
            int(t["id"]): _canon_team_ext(str(t["name"]), strict=True)
            for t in boot.get("teams", [])
        }
        rf = session.get(FPL_FIXTURES_URL, timeout=20.0)
        rf.raise_for_status()
        raw_fx = rf.json()

        test_ts = pd.Timestamp(TEST_MATCH_DATE)
        for fx in raw_fx:
            ko = fx.get("kickoff_time")
            th = fx.get("team_h")
            ta = fx.get("team_a")
            ev = fx.get("event")
            if not ko or th not in id_to_team or ta not in id_to_team:
                continue
            dt = pd.Timestamp(ko).tz_localize(None).normalize()
            if dt < test_ts:
                rec = {
                    "event": int(ev) if ev is not None else None,
                    "match_date": dt.strftime("%Y-%m-%d"),
                    "HomeTeam": id_to_team[th],
                    "AwayTeam": id_to_team[ta],
                }
                fixtures_pre_test.append(rec)
                if ev in (21, 22):
                    gw21_22_summary.append(rec)

        covered_clubs = sorted(
            {r["HomeTeam"] for r in gw21_22_summary}.union({r["AwayTeam"] for r in gw21_22_summary})
        )
        if set(expected_clubs) - set(covered_clubs):
            raise RuntimeError(
                f"FPL API missing expected 26/27 clubs in GW21-22: "
                f"{sorted(set(expected_clubs) - set(covered_clubs))}"
            )
    except Exception as exc:
        source = "synthetic_gw22_fallback"
        error_msg = f"{type(exc).__name__}: {exc}"
        fixtures_pre_test = []
        gw21_22_summary = []
        # Pair the 20 test clubs into 10 synthetic GW22 matches on 2027-01-23 -> rest_days=7.0, congestion_14d=1
        for i in range(0, len(expected_clubs), 2):
            rec = {
                "event": 22,
                "match_date": "2027-01-23",
                "HomeTeam": expected_clubs[i],
                "AwayTeam": expected_clubs[i + 1],
            }
            fixtures_pre_test.append(rec)
            gw21_22_summary.append(rec)

    fixtures_pre_test.sort(key=lambda r: (r["match_date"], r["HomeTeam"], r["AwayTeam"]))
    gw21_22_summary.sort(key=lambda r: (r["match_date"], r["HomeTeam"], r["AwayTeam"]))

    # Compute exact last prior match date before 2027-01-30 per 26/27 club for audit transparency
    last_date_by_club: dict[str, str] = {}
    for r in fixtures_pre_test:
        for club in (r["HomeTeam"], r["AwayTeam"]):
            prev = last_date_by_club.get(club)
            if prev is None or r["match_date"] > prev:
                last_date_by_club[club] = r["match_date"]

    audit: dict[str, Any] = {
        "season": TEST_SEASON,
        "test_match_date": TEST_MATCH_DATE,
        "cutoff_date": CUTOFF_TEST_DATE,
        "source": source,
        "error": error_msg,
        "n_fixtures_pre_test": len(fixtures_pre_test),
        "n_clubs_covered": len(last_date_by_club),
        "last_match_date_before_test_by_club": dict(sorted(last_date_by_club.items())),
        "gw21_22_fixtures": gw21_22_summary,
        "fixtures_pre_test": [
            {
                "match_date": r["match_date"],
                "HomeTeam": r["HomeTeam"],
                "AwayTeam": r["AwayTeam"],
            }
            for r in fixtures_pre_test
        ],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    sched_df = pd.DataFrame(audit["fixtures_pre_test"], columns=["match_date", "HomeTeam", "AwayTeam"])
    if len(sched_df) > 0:
        sched_df["match_date"] = pd.to_datetime(sched_df["match_date"])
    return sched_df, audit


def build_epl_schedule(
    clean_epl_df: pd.DataFrame,
    include_2627: bool = True,
    audit_path: Path | str = REST_2627_AUDIT_PATH,
) -> pd.DataFrame:
    """Return EPL-only fixture calendar (match_date, HomeTeam, AwayTeam) combining historical + 26/27 schedule."""
    base = clean_epl_df[["match_date", "HomeTeam", "AwayTeam"]].copy()
    base["match_date"] = pd.to_datetime(base["match_date"]).dt.normalize()
    frames = [base]
    if include_2627:
        sched_2627, _ = fetch_2627_epl_schedule(audit_path=audit_path)
        if len(sched_2627) > 0:
            frames.append(sched_2627[["match_date", "HomeTeam", "AwayTeam"]].copy())
    sched = pd.concat(frames, ignore_index=True)
    sched["HomeTeam"] = sched["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    sched["AwayTeam"] = sched["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    sched = sched.drop_duplicates(subset=["match_date", "HomeTeam", "AwayTeam"], keep="first")
    sched = sched.sort_values(["match_date", "HomeTeam", "AwayTeam"], kind="mergesort").reset_index(
        drop=True
    )
    assert_no_odds_columns(sched, context="build_epl_schedule")
    return sched


def build_rest_from_inputs(
    epl_schedule_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Pure in-memory builder for EPL-only rest days, short-rest indicators, and 14-day congestion.

    Uses strictly deterministic EPL fixture dates ``(match_date, HomeTeam, AwayTeam)`` strictly
    before ``target_date`` (ignores match outcomes completely).
    """
    _ = lead_days  # Retained in signature for uniform pure-builder contract; schedule is deterministic
    assert_no_odds_columns(epl_schedule_df, context="build_rest_from_inputs:schedule")
    assert_no_odds_columns(target_df, context="build_rest_from_inputs:target")

    if len(target_df) == 0:
        return pd.DataFrame(columns=["match_id", *REST_FEATURE_COLS])

    # Deduplicate schedule fixtures on (match_date, HomeTeam, AwayTeam)
    sched = epl_schedule_df[["match_date", "HomeTeam", "AwayTeam"]].copy()
    sched["sched_day"] = _dates_to_epoch_days(sched["match_date"])
    sched["HomeTeam"] = sched["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    sched["AwayTeam"] = sched["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    sched = sched.drop_duplicates(subset=["sched_day", "HomeTeam", "AwayTeam"], keep="first")

    team_days_map: dict[str, list[int]] = {}
    for d_val, ht, at in zip(
        sched["sched_day"].to_numpy(dtype=np.int64),
        sched["HomeTeam"].to_numpy(),
        sched["AwayTeam"].to_numpy(),
    ):
        d_int = int(d_val)
        team_days_map.setdefault(str(ht), []).append(d_int)
        team_days_map.setdefault(str(at), []).append(d_int)

    team_days_sorted: dict[str, np.ndarray] = {
        team: np.sort(np.unique(np.array(days, dtype=np.int64)))
        for team, days in team_days_map.items()
    }

    tgt_days = _dates_to_epoch_days(target_df["match_date"])
    tgt_homes = [canonicalize_team(str(t), strict=False) for t in target_df["HomeTeam"].to_numpy()]
    tgt_aways = [canonicalize_team(str(t), strict=False) for t in target_df["AwayTeam"].to_numpy()]

    n_tgt = len(target_df)
    rest_h = np.empty(n_tgt, dtype=np.float64)
    rest_a = np.empty(n_tgt, dtype=np.float64)
    cong_h = np.empty(n_tgt, dtype=np.float64)
    cong_a = np.empty(n_tgt, dtype=np.float64)

    def _team_rest_and_cong(team: str, day_val: int) -> tuple[float, float]:
        arr = team_days_sorted.get(team)
        if arr is None or len(arr) == 0:
            return (7.0, 0.0)
        pos = int(np.searchsorted(arr, day_val, side="left"))
        if pos == 0:
            return (7.0, 0.0)
        gap = day_val - int(arr[pos - 1])
        rest = 7.0 if gap > 14 else float(np.clip(gap, 2.0, 14.0))
        lo = int(np.searchsorted(arr, day_val - 14, side="left"))
        cong = float(pos - lo)
        return (rest, cong)

    for i in range(n_tgt):
        d_int = int(tgt_days[i])
        rh, ch = _team_rest_and_cong(tgt_homes[i], d_int)
        ra, ca = _team_rest_and_cong(tgt_aways[i], d_int)
        rest_h[i] = rh
        rest_a[i] = ra
        cong_h[i] = ch
        cong_a[i] = ca

    short_h = (rest_h <= 3.0).astype(np.float64)
    short_a = (rest_a <= 3.0).astype(np.float64)

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "rest_days_home": rest_h,
            "rest_days_away": rest_a,
            "rest_diff": rest_h - rest_a,
            "short_rest_home": short_h,
            "short_rest_away": short_a,
            "short_rest_diff": short_h - short_a,
            "congestion_14d_home": cong_h,
            "congestion_14d_away": cong_a,
            "congestion_14d_diff": cong_h - cong_a,
        }
    )
    assert_no_odds_columns(out, context="build_rest_from_inputs:out")
    return out


def load_or_build_fans_features(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Convenience wrapper loading cached attendance/stadium/travel and building fan features."""
    stadium_df = load_stadium_metadata()
    travel_df = download_travel_matrix(stadium_df=stadium_df)
    attendance_df = download_attendance_data(clean_epl_df=matches_df)
    return build_fans_from_inputs(
        matches_df=matches_df,
        target_df=target_df,
        attendance_df=attendance_df,
        stadium_df=stadium_df,
        travel_df=travel_df,
        lead_days=lead_days,
    )


def load_or_build_rest_features(
    clean_epl_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Convenience wrapper building combined EPL schedule and computing rest features."""
    sched_df = build_epl_schedule(clean_epl_df, include_2627=True)
    return build_rest_from_inputs(
        epl_schedule_df=sched_df,
        target_df=target_df,
        lead_days=lead_days,
    )


if __name__ == "__main__":
    from src.clean import load_clean_data, load_test_data, make_venue_flipped_test

    clean_df = load_clean_data()
    test_df = load_test_data()
    flipped_df = make_venue_flipped_test(test_df)

    att_df = download_attendance_data(clean_epl_df=clean_df)
    att_check = clean_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam", "is_closed_doors"]].copy()
    att_check["date_str"] = att_check["match_date"].dt.strftime("%Y-%m-%d")
    merged = att_check.merge(
        att_df,
        left_on=["date_str", "HomeTeam", "AwayTeam"],
        right_on=["match_date", "HomeTeam", "AwayTeam"],
        how="left",
    )
    print("Attendance coverage by season (2012/13..2025/26):")
    for season, sub in merged[merged["Season"] >= "2012/13"].groupby("Season"):
        n_tot = len(sub)
        n_open = int((sub["is_closed_doors"] == 0).sum())
        n_open_pos = int(((sub["is_closed_doors"] == 0) & (sub["attendance"] > 0)).sum())
        n_cd_zero = int(((sub["is_closed_doors"] == 1) & (sub["attendance"] == 0)).sum())
        pct = 100.0 * n_open_pos / max(n_open, 1)
        print(f"  {season}: total={n_tot}, open={n_open}, open_pos={n_open_pos} ({pct:.1f}%), closed_zero={n_cd_zero}")

    stadium_df = load_stadium_metadata()
    travel_df = download_travel_matrix(stadium_df=stadium_df)
    sched_2627, audit_2627 = fetch_2627_epl_schedule(test_df=test_df)
    print(
        f"2026/27 EPL schedule: source={audit_2627['source']}, "
        f"pre_test_fixtures={audit_2627['n_fixtures_pre_test']}, "
        f"clubs_covered={audit_2627['n_clubs_covered']}"
    )

    all_target = pd.concat(
        [
            clean_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam", "is_closed_doors"]],
            test_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam", "is_closed_doors"]],
            flipped_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam", "is_closed_doors"]],
        ],
        ignore_index=True,
    )

    t0 = time.time()
    fans_df = build_fans_from_inputs(clean_df, all_target, att_df, stadium_df, travel_df, lead_days=LEAD_DAYS)
    epl_sched = build_epl_schedule(clean_df, include_2627=True)
    rest_df = build_rest_from_inputs(epl_sched, all_target, lead_days=LEAD_DAYS)
    print(f"Built fans {fans_df.shape} & rest {rest_df.shape} in {time.time() - t0:.2f}s")
    print("Fans NaNs:", int(fans_df.isna().sum().sum()))
    print("Rest NaNs:", int(rest_df.isna().sum().sum()))

    # Verify COVID OOD z-score check on 2019/20 (using pre-2019/20 open-doors distribution)
    eval_fans = all_target[["match_id", "Season"]].merge(fans_df, on="match_id")
    train_pre = eval_fans[(eval_fans["Season"] >= "2012/13") & (eval_fans["Season"] < "2019/20")]
    s1920 = eval_fans[eval_fans["Season"] == "2019/20"]
    print("COVID 2019/20 max abs z-scores (standardized on 2012/13..2018/19):")
    for col in ("decoupled_cap_util", "decoupled_log_att", "decoupled_away_share", "decoupled_away_share_x_dist"):
        mu = float(train_pre[col].mean())
        sd = float(train_pre[col].std(ddof=0))
        max_z = float(np.max(np.abs((s1920[col].to_numpy() - mu) / max(sd, 1e-9))))
        print(f"  {col}: mean={mu:.4f}, std={sd:.4f}, 2019/20 max|z|={max_z:.3f}")

    print("Sample test fans:\n", fans_df[fans_df["match_id"].between(-10, -1)][["match_id", "home_stadium", "home_capacity", "fc_cap_util_trend", "fc_est_attendance", "fc_est_away_share"]].head(5).to_string(index=False))
    print("Sample test rest:\n", rest_df[rest_df["match_id"].between(-10, -1)].head(5).to_string(index=False))
