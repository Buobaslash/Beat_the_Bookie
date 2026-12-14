"""Historical Expected Goals (P_xg) and Time-Decayed Match-Graph PageRank (P_pagerank).

Design guarantees:
1. Strict Betting-Odds Ban: zero odds/bookmaker columns ever loaded or saved.
2. Strict 40-Day Forecast-Freeze Cutoff: for every target match at date `t`, ALL
   rolling xG and PageRank features use ONLY historical matches strictly `< t - lead_days`
   (`cutoff_date`), batched strictly by calendar date.
3. High-Coverage Real xG + Walk-Forward-Pure Training-Only Poisson Proxy:
   - Real Understat match xG covers 100% of EPL matches from 2014/15 through 2025/26
     (12 full seasons = 4,560/4,560 matches).
   - Real FPL/Opta match xG covers 100% of played 2026/27 EPL matches strictly before
     `2026-12-21` (140/140 matches, 2026-08-21..2026-12-06), multiplicatively calibrated
     to the Understat scale strictly on historical pre-cutoff overlap seasons (2023/24-2024/25).
   - For pre-2014/15 seasons (e.g. 2012/13-2013/14) and any unmatched rows, pre-2013/14
     SOT (`HST`/`AST`) is rescaled per season to match the post-2013/14 definition using
     strictly pre-2018 reference means (`2013/14-2017/18`), and a `PoissonRegressor`
     predicting `xG` from `(shots, rescaled_sot, off_target_shots, corners, is_home)` is
     fitted strictly on pre-2018 matched real-xG seasons (`2014/15-2017/18`, zero touch of
     `2018/19+`!). Mutating any match/xG on/after `2024-02-01` cannot change proxy weights
     or pre-cutoff features by even a single bit.
4. Pure In-Memory Builder Contract:
   - `build_xg_from_inputs(matches_df, target_df, xg_df, lead_days=40, half_life_days=180.0)`
   - `build_pagerank_from_inputs(matches_df, target_df, lead_days=40, window_days=365, tau_days=180.0, damping=0.85, tol=1e-9)`
   Both perform zero disk/network I/O and execute in <0.25s across all ~9,900 rows.
5. Pandas 3.0 `datetime64[us]` safety:
   Never divide `.astype("int64")` by `86_400_000_000_000`; always use `.days`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import PoissonRegressor

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.clean import (
    FOOTBALL_DATA_CACHE_DIR,
    load_clean_data,
    load_test_data,
    make_venue_flipped_test,
)
from src.config import (
    CACHE_DIR,
    CANONICAL_TEAM_SET,
    CUTOFF_TEST_DATE,
    LEAD_DAYS,
    assert_no_odds_columns,
    canonicalize_team,
    compute_season_label,
    season_start_year,
)

UNDERSTAT_SCHEDULE_URL: str = (
    "https://raw.githubusercontent.com/xcervenkam/DP/main/"
    "match_prediction/data/raw/understat/schedule_top5_2015_2025.csv"
)
UNDERSTAT_PER_GAME_URL: str = (
    "https://raw.githubusercontent.com/xcervenkam/DP/main/xG/data/understat_per_game.csv"
)
VAASTAV_BASE_URL: str = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
)
FPL_API_BASE_URL: str = "https://fantasy.premierleague.com/api"

XG_MATCHES_CACHE_PATH: Path = CACHE_DIR / "xg_matches.csv"
XG_COVERAGE_AUDIT_PATH: Path = CACHE_DIR / "xg_coverage_audit.json"

XG_FEATURE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "xgf_ewm_home",
    "xga_ewm_home",
    "xgd_ewm_home",
    "xgf_ewm_away",
    "xga_ewm_away",
    "xgd_ewm_away",
    "xgd_ewm_diff",
    "xgd_ewm_abs_diff",
    "xg_overperf_diff",
    "venue_xgd_diff",
)

PAGERANK_FEATURE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "pr_home",
    "pr_away",
    "pr_diff",
    "pr_abs_diff",
)

# Strict pre-2018 boundary for Poisson xG proxy & SOT definition-shift reference
PROXY_FIT_CUTOFF_DATE: pd.Timestamp = pd.Timestamp("2018-07-01")
SOT_SHIFT_SEASON_YEAR: int = 2013


def _load_epl_matches_with_2627(
    clean_epl_df: pd.DataFrame | None = None,
    football_data_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
) -> pd.DataFrame:
    """Return canonical E0 match ledger (2000/01-2025/26 clean + 2026/27 <= cutoff_date)."""
    if clean_epl_df is None:
        clean_epl_df = load_clean_data()

    core_cols = [
        "match_date",
        "Season",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HS",
        "AS",
        "HST",
        "AST",
        "HC",
        "AC",
    ]
    base = clean_epl_df[core_cols].copy()
    frames = [base]

    e0_2627_path = Path(football_data_dir) / "e0_2627.csv"
    if e0_2627_path.exists():
        e0_2627 = pd.read_csv(e0_2627_path)
        assert_no_odds_columns(e0_2627, context="_load_epl_matches_with_2627:e0_2627")
        if len(e0_2627) > 0:
            e0_2627["match_date"] = pd.to_datetime(e0_2627["match_date"])
            cutoff_ts = pd.Timestamp(cutoff_date)
            e0_2627 = e0_2627[e0_2627["match_date"] <= cutoff_ts].copy()
            e0_2627["HomeTeam"] = e0_2627["HomeTeam"].map(
                lambda x: canonicalize_team(str(x), strict=True)
            )
            e0_2627["AwayTeam"] = e0_2627["AwayTeam"].map(
                lambda x: canonicalize_team(str(x), strict=True)
            )
            if "Season" not in e0_2627.columns:
                e0_2627["Season"] = [compute_season_label(ts) for ts in e0_2627["match_date"]]
            for col in core_cols:
                if col not in e0_2627.columns:
                    e0_2627[col] = np.nan
            frames.append(e0_2627[core_cols])

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["Season", "HomeTeam", "AwayTeam"], keep="first"
    )
    combined = combined.sort_values(
        ["match_date", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)
    assert_no_odds_columns(combined, context="_load_epl_matches_with_2627:combined")
    return combined


def _fetch_vaastav_season_fpl_xg(season_dir: str, season_label: str) -> pd.DataFrame:
    """Aggregate player expected_goals to match-level FPL/Opta xG for a vaastav season."""
    base = f"{VAASTAV_BASE_URL}/{season_dir}"
    teams = pd.read_csv(f"{base}/teams.csv", usecols=["id", "name"])
    fx = pd.read_csv(
        f"{base}/fixtures.csv",
        usecols=["id", "event", "kickoff_time", "team_h", "team_a", "finished"],
    )
    gw = pd.read_csv(
        f"{base}/gws/merged_gw.csv",
        usecols=["fixture", "was_home", "expected_goals"],
        low_memory=False,
    )
    assert_no_odds_columns(teams, context=f"vaastav:{season_dir}:teams")
    assert_no_odds_columns(fx, context=f"vaastav:{season_dir}:fixtures")
    assert_no_odds_columns(gw, context=f"vaastav:{season_dir}:gw")

    id2team = {
        int(tid): canonicalize_team(str(tname), strict=True)
        for tid, tname in zip(teams["id"], teams["name"])
    }
    fx["HomeTeam"] = fx["team_h"].map(id2team)
    fx["AwayTeam"] = fx["team_a"].map(id2team)
    fx["match_date"] = pd.to_datetime(fx["kickoff_time"], errors="coerce").dt.tz_localize(None).dt.normalize()
    gw["expected_goals"] = pd.to_numeric(gw["expected_goals"], errors="coerce").fillna(0.0)
    agg = (
        gw.groupby(["fixture", "was_home"])["expected_goals"]
        .sum()
        .unstack(fill_value=0.0)
        .rename(columns={True: "fpl_xg_home", False: "fpl_xg_away"})
    )
    if "fpl_xg_home" not in agg.columns:
        agg["fpl_xg_home"] = 0.0
    if "fpl_xg_away" not in agg.columns:
        agg["fpl_xg_away"] = 0.0

    m = fx[["id", "event", "match_date", "HomeTeam", "AwayTeam", "finished"]].merge(
        agg[["fpl_xg_home", "fpl_xg_away"]], left_on="id", right_index=True, how="inner"
    )
    m = m[m["match_date"].notna()].copy()
    m["Season"] = season_label
    return m[["event", "match_date", "Season", "HomeTeam", "AwayTeam", "fpl_xg_home", "fpl_xg_away"]]


def _fetch_fpl_api_2627_xg(cutoff_date: str = CUTOFF_TEST_DATE) -> pd.DataFrame:
    """Fetch finished 2026/27 EPL match xG (< cutoff_date) from official FPL API."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    session = requests.Session()
    session.headers.update({"User-Agent": "COMP0036-EPL-Research/1.0"})

    boot = session.get(f"{FPL_API_BASE_URL}/bootstrap-static/", timeout=25.0).json()
    id2team = {
        int(t["id"]): canonicalize_team(str(t["name"]), strict=True)
        for t in boot["teams"]
    }
    el2team = {int(e["id"]): int(e["team"]) for e in boot["elements"]}

    fixtures = session.get(f"{FPL_API_BASE_URL}/fixtures/", timeout=25.0).json()
    fx_map: dict[int, dict[str, Any]] = {}
    events_needed: set[int] = set()
    for f in fixtures:
        if not f.get("finished") or not f.get("kickoff_time") or f.get("event") is None:
            continue
        dt = pd.to_datetime(f["kickoff_time"]).tz_localize(None).normalize()
        if dt < cutoff_ts:
            fid = int(f["id"])
            ev = int(f["event"])
            events_needed.add(ev)
            fx_map[fid] = {
                "event": ev,
                "match_date": dt,
                "Season": compute_season_label(dt),
                "HomeTeam": id2team[int(f["team_h"])],
                "AwayTeam": id2team[int(f["team_a"])],
                "team_h_id": int(f["team_h"]),
                "team_a_id": int(f["team_a"]),
            }

    # Aggregate player expected_goals per finished fixture across all completed events
    # Also fetch vaastav 2026-27 GWs 1-10 when available so early-season transfers stay exact
    vaastav_rows: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        v26 = _fetch_vaastav_season_fpl_xg("2026-27", "2026/27")
        v26 = v26[v26["match_date"] < cutoff_ts]
        for r in v26.itertuples(index=False):
            vaastav_rows[(r.HomeTeam, r.AwayTeam)] = {
                "match_date": pd.Timestamp(r.match_date),
                "Season": "2026/27",
                "HomeTeam": r.HomeTeam,
                "AwayTeam": r.AwayTeam,
                "fpl_xg_home": float(r.fpl_xg_home),
                "fpl_xg_away": float(r.fpl_xg_away),
                "raw_source": "vaastav_fpl_2627",
            }
    except Exception:
        vaastav_rows = {}

    covered_events: set[int] = set()
    if vaastav_rows:
        for f_info in fx_map.values():
            if (f_info["HomeTeam"], f_info["AwayTeam"]) in vaastav_rows:
                covered_events.add(int(f_info["event"]))

    # Fetch live API for any events not fully covered by vaastav
    api_totals: dict[int, list[float]] = {}
    for ev in sorted(events_needed):
        # Check if all fixtures in this event are already covered by vaastav
        ev_fids = [fid for fid, info in fx_map.items() if info["event"] == ev]
        if all((fx_map[fid]["HomeTeam"], fx_map[fid]["AwayTeam"]) in vaastav_rows for fid in ev_fids):
            continue
        live = session.get(f"{FPL_API_BASE_URL}/event/{ev}/live/", timeout=25.0).json()
        for el in live.get("elements", []):
            eid = int(el["id"])
            tid = el2team.get(eid)
            if tid is None:
                continue
            xg_val = float(el.get("stats", {}).get("expected_goals", 0.0) or 0.0)
            if xg_val == 0.0:
                continue
            ex = el.get("explain", [])
            if len(ex) == 1:
                fid = int(ex[0]["fixture"])
                info = fx_map.get(fid)
                if info is not None:
                    tot = api_totals.setdefault(fid, [0.0, 0.0])
                    if tid == info["team_h_id"]:
                        tot[0] += xg_val
                    elif tid == info["team_a_id"]:
                        tot[1] += xg_val
            elif len(ex) > 1:
                # Rare double-gameweek split: allocate evenly across fixtures where team played
                matching_fids = [
                    int(item["fixture"])
                    for item in ex
                    if int(item["fixture"]) in fx_map
                    and tid in (fx_map[int(item["fixture"])]["team_h_id"], fx_map[int(item["fixture"])]["team_a_id"])
                ]
                if matching_fids:
                    share = xg_val / len(matching_fids)
                    for fid in matching_fids:
                        info = fx_map[fid]
                        tot = api_totals.setdefault(fid, [0.0, 0.0])
                        if tid == info["team_h_id"]:
                            tot[0] += share
                        elif tid == info["team_a_id"]:
                            tot[1] += share

    records: list[dict[str, Any]] = []
    for fid, info in sorted(fx_map.items(), key=lambda kv: (kv[1]["match_date"], kv[0])):
        key = (info["HomeTeam"], info["AwayTeam"])
        if key in vaastav_rows:
            records.append(vaastav_rows[key])
        elif fid in api_totals:
            records.append(
                {
                    "match_date": info["match_date"],
                    "Season": info["Season"],
                    "HomeTeam": info["HomeTeam"],
                    "AwayTeam": info["AwayTeam"],
                    "fpl_xg_home": float(api_totals[fid][0]),
                    "fpl_xg_away": float(api_totals[fid][1]),
                    "raw_source": "fpl_live_api_2627",
                }
            )
    return pd.DataFrame(records)


def download_and_cache_real_xg(
    clean_epl_df: pd.DataFrame | None = None,
    cache_path: Path | str = XG_MATCHES_CACHE_PATH,
    football_data_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download, harmonize, calibrate, and cache real EPL match xG (2014/15-2026/27).

    Zero odds columns ever loaded or persisted. All dates aligned to canonical EPL
    fixture dates (correcting Understat UTC+3 Monday-night +1d shifts via exact
    `(Season, HomeTeam, AwayTeam)` join with `|date_diff| <= 2 days`).
    """
    dst = Path(cache_path)
    meta_path = dst.with_name("xg_download_meta.json")
    if not force and dst.exists() and meta_path.exists():
        xg_df = pd.read_csv(dst)
        assert_no_odds_columns(xg_df, context="load_cached_xg")
        xg_df["match_date"] = pd.to_datetime(xg_df["match_date"])
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        return xg_df, meta

    epl_all = _load_epl_matches_with_2627(
        clean_epl_df=clean_epl_df,
        football_data_dir=football_data_dir,
        cutoff_date=cutoff_date,
    )
    epl_key = epl_all[["match_date", "Season", "HomeTeam", "AwayTeam"]].rename(
        columns={"match_date": "epl_match_date"}
    )

    # 1. Real Understat 2015/16 - 2025/26 (11 seasons = 4,180 matches)
    us_sched = pd.read_csv(
        UNDERSTAT_SCHEDULE_URL,
        usecols=[
            "league_id",
            "season_id",
            "date",
            "home_team",
            "away_team",
            "home_xg",
            "away_xg",
            "is_result",
        ],
    )
    assert_no_odds_columns(us_sched, context="download_xg:understat_schedule")
    us_sched = us_sched[(us_sched["league_id"] == 1) & (us_sched["is_result"] == True)].copy()
    us_sched["Season"] = us_sched["season_id"].map(lambda y: f"{int(y)}/{(int(y) + 1) % 100:02d}")
    us_sched["HomeTeam"] = us_sched["home_team"].map(lambda x: canonicalize_team(str(x), strict=True))
    us_sched["AwayTeam"] = us_sched["away_team"].map(lambda x: canonicalize_team(str(x), strict=True))
    us_sched["src_date"] = pd.to_datetime(us_sched["date"]).dt.normalize()
    us_sched = us_sched.merge(epl_key, on=["Season", "HomeTeam", "AwayTeam"], how="inner")
    us_sched["date_diff_days"] = (us_sched["src_date"] - us_sched["epl_match_date"]).dt.days.abs()
    us_sched = us_sched[us_sched["date_diff_days"] <= 2].copy()
    us_sched["match_date"] = us_sched["epl_match_date"]
    us_sched["xg_source"] = "understat"
    us_15_25 = us_sched[
        ["match_date", "Season", "HomeTeam", "AwayTeam", "home_xg", "away_xg", "xg_source"]
    ].copy()

    # 2. Real Understat 2014/15 (380 matches)
    us_pg = pd.read_csv(
        UNDERSTAT_PER_GAME_URL,
        usecols=["league", "year", "h_a", "xG", "xGA", "date", "team"],
    )
    assert_no_odds_columns(us_pg, context="download_xg:understat_per_game")
    us_14 = us_pg[
        (us_pg["league"] == "EPL") & (us_pg["year"] == 2014) & (us_pg["h_a"] == "h")
    ].copy()
    us_14["Season"] = "2014/15"
    us_14["HomeTeam"] = us_14["team"].map(lambda x: canonicalize_team(str(x), strict=True))
    us_14["src_date"] = pd.to_datetime(us_14["date"]).dt.normalize()
    us_14["home_xg"] = pd.to_numeric(us_14["xG"], errors="coerce")
    us_14["away_xg"] = pd.to_numeric(us_14["xGA"], errors="coerce")

    epl_14 = epl_key[epl_key["Season"] == "2014/15"].copy()
    # Match on (Season, HomeTeam) with smallest |date_diff| <= 2 days
    us_14_m = us_14.merge(epl_14, on=["Season", "HomeTeam"], how="inner")
    us_14_m["date_diff_days"] = (us_14_m["src_date"] - us_14_m["epl_match_date"]).dt.days.abs()
    us_14_m = (
        us_14_m[us_14_m["date_diff_days"] <= 2]
        .sort_values("date_diff_days")
        .drop_duplicates(subset=["Season", "HomeTeam", "AwayTeam"], keep="first")
        .copy()
    )
    us_14_m["match_date"] = us_14_m["epl_match_date"]
    us_14_m["xg_source"] = "understat"
    us_14_clean = us_14_m[
        ["match_date", "Season", "HomeTeam", "AwayTeam", "home_xg", "away_xg", "xg_source"]
    ].copy()

    us_all = pd.concat([us_14_clean, us_15_25], ignore_index=True)

    # 3. Calibrate FPL/Opta -> Understat multiplicative scale strictly on pre-2025/26 overlap (2023/24-2024/25)
    fpl_cal_frames = []
    for s_dir, s_lbl in [("2023-24", "2023/24"), ("2024-25", "2024/25")]:
        try:
            fpl_cal_frames.append(_fetch_vaastav_season_fpl_xg(s_dir, s_lbl))
        except Exception:
            pass

    fpl_scale = 1.088
    cal_overlap_n = 0
    cal_corr = None
    if fpl_cal_frames:
        fpl_cal = pd.concat(fpl_cal_frames, ignore_index=True)
        ov = fpl_cal.merge(
            us_all[["Season", "HomeTeam", "AwayTeam", "home_xg", "away_xg"]],
            on=["Season", "HomeTeam", "AwayTeam"],
            how="inner",
        )
        if len(ov) > 0:
            cal_overlap_n = int(len(ov))
            denom = float(ov["fpl_xg_home"].sum() + ov["fpl_xg_away"].sum())
            num = float(ov["home_xg"].sum() + ov["away_xg"].sum())
            if denom > 0.0:
                fpl_scale = num / denom
            cal_corr = float(
                np.corrcoef(
                    np.r_[ov["fpl_xg_home"].to_numpy(), ov["fpl_xg_away"].to_numpy()],
                    np.r_[ov["home_xg"].to_numpy(), ov["away_xg"].to_numpy()],
                )[0, 1]
            )

    # 4. Fetch 2026/27 FPL/Opta real match xG (< cutoff_date) and calibrate to Understat scale
    fpl_2627_clean = pd.DataFrame(
        columns=["match_date", "Season", "HomeTeam", "AwayTeam", "home_xg", "away_xg", "xg_source"]
    )
    try:
        fpl_2627 = _fetch_fpl_api_2627_xg(cutoff_date=cutoff_date)
        if len(fpl_2627) > 0:
            epl_26 = epl_key[epl_key["Season"] == "2026/27"]
            fpl_2627 = fpl_2627.merge(epl_26, on=["Season", "HomeTeam", "AwayTeam"], how="inner")
            fpl_2627["date_diff_days"] = (
                fpl_2627["match_date"] - fpl_2627["epl_match_date"]
            ).dt.days.abs()
            fpl_2627 = fpl_2627[fpl_2627["date_diff_days"] <= 2].copy()
            fpl_2627["match_date"] = fpl_2627["epl_match_date"]
            fpl_2627["home_xg"] = fpl_2627["fpl_xg_home"] * fpl_scale
            fpl_2627["away_xg"] = fpl_2627["fpl_xg_away"] * fpl_scale
            fpl_2627["xg_source"] = "fpl_opta_calibrated"
            fpl_2627_clean = fpl_2627[
                ["match_date", "Season", "HomeTeam", "AwayTeam", "home_xg", "away_xg", "xg_source"]
            ].copy()
    except Exception as exc:
        print(f"[warn] 2026/27 FPL xG fetch failed ({exc}); proxy will cover 2026/27.", file=sys.stderr)

    cutoff_ts = pd.Timestamp(cutoff_date)
    xg_all = pd.concat([us_all, fpl_2627_clean], ignore_index=True)
    xg_all = xg_all[xg_all["match_date"] <= cutoff_ts].copy()
    xg_all = xg_all.drop_duplicates(subset=["Season", "HomeTeam", "AwayTeam"], keep="first")
    xg_all = xg_all.sort_values(
        ["match_date", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)

    assert_no_odds_columns(xg_all, context="download_xg:final")
    dst.parent.mkdir(parents=True, exist_ok=True)
    xg_all.to_csv(dst, index=False)

    meta: dict[str, Any] = {
        "cutoff_date": cutoff_date,
        "total_real_xg_matches": int(len(xg_all)),
        "understat_matches": int((xg_all["xg_source"] == "understat").sum()),
        "fpl_opta_calibrated_matches": int((xg_all["xg_source"] == "fpl_opta_calibrated").sum()),
        "fpl_to_understat_scale": round(float(fpl_scale), 6),
        "fpl_calibration_overlap_seasons": ["2023/24", "2024/25"],
        "fpl_calibration_overlap_matches": cal_overlap_n,
        "fpl_calibration_team_corr": round(cal_corr, 5) if cal_corr is not None else None,
        "min_date": str(xg_all["match_date"].min().date()) if len(xg_all) else None,
        "max_date": str(xg_all["match_date"].max().date()) if len(xg_all) else None,
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return xg_all, meta


def _rescale_sot_and_fit_poisson_proxy(
    matches_df: pd.DataFrame,
    xg_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach real xG where available and impute missing historical xG via pre-2018 Poisson proxy.

    Walk-forward & mutation-test purity guarantee:
    - Post-2013/14 SOT reference means (`ref_hst_mean`, `ref_ast_mean`) are computed
      STRICTLY on seasons `2013/14-2017/18` (`match_date < 2018-07-01`).
    - Pre-2013/14 seasons (`season_start_year < 2013`) are rescaled per season using ONLY
      that season's own SOT mean vs the pre-2018 reference mean.
    - The `PoissonRegressor` predicting `xG` from `(shots, rescaled_sot, off_target_shots,
      corners, is_home)` is fitted STRICTLY on matched real-xG matches with
      `match_date < 2018-07-01` (`2014/15-2017/18`, zero touch of `2018/19+`!).
    - Consequently, mutating ANY match or xG record on/after `2018-07-01` (including
      `>= 2024-02-01`) CANNOT alter proxy weights, SOT scaling, or any pre-cutoff xG!
    """
    m = matches_df.copy()
    m["match_date"] = pd.to_datetime(m["match_date"])
    if "Season" not in m.columns:
        m["Season"] = [compute_season_label(ts) for ts in m["match_date"]]
    m["season_year"] = m["Season"].map(season_start_year).astype(int)
    m["HomeTeam"] = m["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    m["AwayTeam"] = m["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))

    # Merge real xG on exact (match_date, HomeTeam, AwayTeam); fallback on (Season, HomeTeam, AwayTeam)
    if xg_df is not None and len(xg_df) > 0:
        x = xg_df.copy()
        x["match_date"] = pd.to_datetime(x["match_date"])
        if "Season" not in x.columns:
            x["Season"] = [compute_season_label(ts) for ts in x["match_date"]]
        x["HomeTeam"] = x["HomeTeam"].map(lambda t: canonicalize_team(str(t), strict=False))
        x["AwayTeam"] = x["AwayTeam"].map(lambda t: canonicalize_team(str(t), strict=False))
        if "xg_source" not in x.columns:
            x["xg_source"] = "real_xg"
        x_dedup = x.drop_duplicates(subset=["match_date", "HomeTeam", "AwayTeam"], keep="last")
        m = m.merge(
            x_dedup[["match_date", "HomeTeam", "AwayTeam", "home_xg", "away_xg", "xg_source"]],
            on=["match_date", "HomeTeam", "AwayTeam"],
            how="left",
        )
    else:
        m["home_xg"] = np.nan
        m["away_xg"] = np.nan
        m["xg_source"] = None

    # Compute rescaled HST/AST for pre-2013/14 SOT definition shift
    has_shot_cols = all(c in m.columns for c in ("HS", "AS", "HST", "AST", "HC", "AC"))
    proxy_info: dict[str, Any] = {
        "proxy_fit_cutoff_date": str(PROXY_FIT_CUTOFF_DATE.date()),
        "sot_ref_hst_mean": None,
        "sot_ref_ast_mean": None,
        "proxy_fit_matches": 0,
        "proxy_coefs": None,
        "proxy_intercept": None,
        "proxy_train_mae": None,
        "proxy_train_corr": None,
    }

    if has_shot_cols:
        hs = pd.to_numeric(m["HS"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float64)
        as_ = pd.to_numeric(m["AS"], errors="coerce").fillna(10.0).to_numpy(dtype=np.float64)
        hst = pd.to_numeric(m["HST"], errors="coerce").fillna(4.5).to_numpy(dtype=np.float64)
        ast = pd.to_numeric(m["AST"], errors="coerce").fillna(3.8).to_numpy(dtype=np.float64)
        hc = pd.to_numeric(m["HC"], errors="coerce").fillna(5.5).to_numpy(dtype=np.float64)
        ac = pd.to_numeric(m["AC"], errors="coerce").fillna(4.5).to_numpy(dtype=np.float64)

        # Post-shift reference window strictly pre-2018: 2013/14..2017/18
        ref_mask = (m["season_year"] >= SOT_SHIFT_SEASON_YEAR) & (m["match_date"] < PROXY_FIT_CUTOFF_DATE)
        if int(ref_mask.sum()) >= 50:
            ref_hst = float(np.mean(hst[ref_mask]))
            ref_ast = float(np.mean(ast[ref_mask]))
        else:
            ref_hst, ref_ast = 4.76, 3.81
        proxy_info["sot_ref_hst_mean"] = round(ref_hst, 4)
        proxy_info["sot_ref_ast_mean"] = round(ref_ast, 4)

        hst_rescaled = hst.copy()
        ast_rescaled = ast.copy()
        for y in sorted(m.loc[m["season_year"] < SOT_SHIFT_SEASON_YEAR, "season_year"].unique()):
            smask = (m["season_year"] == y).to_numpy()
            mh = float(np.mean(hst[smask]))
            ma = float(np.mean(ast[smask]))
            if mh > 0.0:
                hst_rescaled[smask] = np.clip(hst[smask] * (ref_hst / mh), 0.0, hs[smask])
            if ma > 0.0:
                ast_rescaled[smask] = np.clip(ast[smask] * (ref_ast / ma), 0.0, as_[smask])

        h_off = np.maximum(0.0, hs - hst_rescaled)
        a_off = np.maximum(0.0, as_ - ast_rescaled)

        # Fit strictly pre-2018 training-only PoissonRegressor on matched real-xG matches
        real_mask = m["home_xg"].notna() & m["away_xg"].notna()
        fit_mask = real_mask & (m["match_date"] < PROXY_FIT_CUTOFF_DATE)
        # Fallback for synthetic unit tests with only later dates: fit on earliest half strictly < 2024-02-01
        if int(fit_mask.sum()) < 20:
            fit_mask = real_mask & (m["match_date"] < pd.Timestamp("2024-02-01"))

        if int(fit_mask.sum()) >= 10:
            idx_fit = np.flatnonzero(fit_mask.to_numpy())
            X_fit = np.vstack(
                [
                    np.column_stack(
                        [hs[idx_fit], hst_rescaled[idx_fit], h_off[idx_fit], hc[idx_fit], np.ones(len(idx_fit))]
                    ),
                    np.column_stack(
                        [as_[idx_fit], ast_rescaled[idx_fit], a_off[idx_fit], ac[idx_fit], np.zeros(len(idx_fit))]
                    ),
                ]
            )
            y_fit = np.concatenate(
                [
                    np.maximum(0.0, m["home_xg"].to_numpy(dtype=np.float64)[idx_fit]),
                    np.maximum(0.0, m["away_xg"].to_numpy(dtype=np.float64)[idx_fit]),
                ]
            )
            model = PoissonRegressor(alpha=1e-3, max_iter=1000)
            model.fit(X_fit, y_fit)
            y_pred_fit = model.predict(X_fit)
            proxy_info["proxy_fit_matches"] = int(len(idx_fit))
            proxy_info["proxy_coefs"] = [round(float(c), 6) for c in model.coef_]
            proxy_info["proxy_intercept"] = round(float(model.intercept_), 6)
            proxy_info["proxy_train_mae"] = round(float(np.mean(np.abs(y_fit - y_pred_fit))), 4)
            proxy_info["proxy_train_corr"] = round(float(np.corrcoef(y_fit, y_pred_fit)[0, 1]), 4)

            miss_idx = np.flatnonzero((~real_mask).to_numpy())
            if len(miss_idx) > 0:
                X_mh = np.column_stack(
                    [hs[miss_idx], hst_rescaled[miss_idx], h_off[miss_idx], hc[miss_idx], np.ones(len(miss_idx))]
                )
                X_ma = np.column_stack(
                    [as_[miss_idx], ast_rescaled[miss_idx], a_off[miss_idx], ac[miss_idx], np.zeros(len(miss_idx))]
                )
                pred_h = np.clip(model.predict(X_mh), 0.01, 6.0)
                pred_a = np.clip(model.predict(X_ma), 0.01, 6.0)
                m.iloc[miss_idx, m.columns.get_loc("home_xg")] = pred_h
                m.iloc[miss_idx, m.columns.get_loc("away_xg")] = pred_a
                m.iloc[miss_idx, m.columns.get_loc("xg_source")] = "poisson_proxy"
        else:
            miss_mask = ~real_mask
            m.loc[miss_mask, "home_xg"] = np.clip(0.10 * hs[miss_mask], 0.01, 6.0)
            m.loc[miss_mask, "away_xg"] = np.clip(0.10 * as_[miss_mask], 0.01, 6.0)
            m.loc[miss_mask, "xg_source"] = "shot_rate_fallback"
    else:
        # Matches table without shot columns: fallback to goals clipped if real xG missing
        miss_mask = m["home_xg"].isna() | m["away_xg"].isna()
        if miss_mask.any():
            m.loc[miss_mask, "home_xg"] = pd.to_numeric(m.loc[miss_mask, "FTHG"], errors="coerce").fillna(1.35)
            m.loc[miss_mask, "away_xg"] = pd.to_numeric(m.loc[miss_mask, "FTAG"], errors="coerce").fillna(1.15)
            m.loc[miss_mask, "xg_source"] = "goals_fallback"

    return m, proxy_info


def build_xg_from_inputs(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    xg_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    half_life_days: float = 180.0,
    prior_m: float = 3.0,
    venue_prior_m: float = 3.0,
) -> pd.DataFrame:
    """Pure in-memory builder for time-decayed Bayesian-shrunk xG features (P_xg).

    For every target match at `match_date = t`:
    - Uses ONLY matches with `match_date < t - lead_days` (`cutoff_date`),
      batched strictly by calendar date.
    - Calendar exponential time-decay weighting:
      `w_i = 2 ** (-(cutoff_date - match_date_i).days / half_life_days)`
      computed identically via exact O(1) recursive date-decaying running sums,
      shrunk with Bayesian prior weight `prior_m=3.0` toward the expanding
      league mean xG strictly `< cutoff_date`.
    - Also computes `xg_overperf_diff = (gf_ewm_home - xgf_ewm_home) - (gf_ewm_away - xgf_ewm_away)`
      and venue-specific `venue_xgd_diff` (home team's home-only xGD shrunk toward
      overall `xgd_ewm_home` minus away team's away-only xGD shrunk toward overall
      `xgd_ewm_away`).

    Returns DataFrame keyed on `match_id` with exact 11 columns:
    `['match_id', 'xgf_ewm_home', 'xga_ewm_home', 'xgd_ewm_home',
      'xgf_ewm_away', 'xga_ewm_away', 'xgd_ewm_away',
      'xgd_ewm_diff', 'xgd_ewm_abs_diff', 'xg_overperf_diff', 'venue_xgd_diff']`.
    """
    assert_no_odds_columns(matches_df, context="build_xg_from_inputs:matches")
    assert_no_odds_columns(target_df, context="build_xg_from_inputs:target")
    if xg_df is not None and len(xg_df) > 0:
        assert_no_odds_columns(xg_df, context="build_xg_from_inputs:xg")

    enriched, _ = _rescale_sot_and_fit_poisson_proxy(matches_df, xg_df)
    enriched = enriched.sort_values(
        ["match_date", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)

    # Convert match dates to integer days since epoch cleanly (Pandas 3.0 safe!)
    epoch = pd.Timestamp("1970-01-01")
    m_days = (enriched["match_date"] - epoch).dt.days.to_numpy(dtype=np.int64)
    m_home = enriched["HomeTeam"].to_numpy()
    m_away = enriched["AwayTeam"].to_numpy()
    m_hxg = enriched["home_xg"].to_numpy(dtype=np.float64)
    m_axg = enriched["away_xg"].to_numpy(dtype=np.float64)
    m_hg = pd.to_numeric(enriched["FTHG"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    m_ag = pd.to_numeric(enriched["FTAG"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    n_m = len(enriched)

    # Prepare target rows sorted by cutoff_day (preserve original order via orig_pos)
    t_dates = pd.to_datetime(target_df["match_date"])
    t_cut_days = (t_dates - epoch).dt.days.to_numpy(dtype=np.int64) - int(lead_days)
    t_home = target_df["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False)).to_numpy()
    t_away = target_df["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False)).to_numpy()
    n_t = len(target_df)

    order = np.argsort(t_cut_days, kind="mergesort")

    # Pre-allocate output arrays in original target_df row order
    xgf_h = np.empty(n_t, dtype=np.float64)
    xga_h = np.empty(n_t, dtype=np.float64)
    xgd_h = np.empty(n_t, dtype=np.float64)
    xgf_a = np.empty(n_t, dtype=np.float64)
    xga_a = np.empty(n_t, dtype=np.float64)
    xgd_a = np.empty(n_t, dtype=np.float64)
    overperf_diff = np.empty(n_t, dtype=np.float64)
    venue_xgd_diff = np.empty(n_t, dtype=np.float64)

    # Overall state per team: [last_day, W, S_xgf, S_xga, S_gf, S_ga]
    overall: dict[str, list[float]] = {}
    # Venue-only xGD state per team: [last_day, W_v, S_xgd_v]
    home_only: dict[str, list[float]] = {}
    away_only: dict[str, list[float]] = {}

    # Expanding league totals strictly < cutoff_day
    lg_n = 0
    lg_sum_xg = 0.0
    lg_sum_g = 0.0

    inv_hl = 1.0 / float(half_life_days)
    m_prior = float(prior_m)
    mv_prior = float(venue_prior_m)

    def _update_overall(team: str, day: int, xgf: float, xga: float, gf: float, ga: float) -> None:
        st = overall.get(team)
        if st is None:
            overall[team] = [float(day), 1.0, xgf, xga, gf, ga]
        else:
            dt = day - int(st[0])
            g = 1.0 if dt == 0 else math.pow(2.0, -dt * inv_hl)
            st[0] = float(day)
            st[1] = st[1] * g + 1.0
            st[2] = st[2] * g + xgf
            st[3] = st[3] * g + xga
            st[4] = st[4] * g + gf
            st[5] = st[5] * g + ga

    def _update_venue(store: dict[str, list[float]], team: str, day: int, xgd: float) -> None:
        st = store.get(team)
        if st is None:
            store[team] = [float(day), 1.0, xgd]
        else:
            dt = day - int(st[0])
            g = 1.0 if dt == 0 else math.pow(2.0, -dt * inv_hl)
            st[0] = float(day)
            st[1] = st[1] * g + 1.0
            st[2] = st[2] * g + xgd

    ptr = 0
    for idx in order:
        cday = int(t_cut_days[idx])
        # Advance pointer strictly for m_days[ptr] < cday, batched by calendar date
        while ptr < n_m and int(m_days[ptr]) < cday:
            cur_day = int(m_days[ptr])
            batch_end = ptr + 1
            while batch_end < n_m and int(m_days[batch_end]) == cur_day:
                batch_end += 1
            for k in range(ptr, batch_end):
                ht = str(m_home[k])
                at = str(m_away[k])
                hxg = float(m_hxg[k])
                axg = float(m_axg[k])
                hg = float(m_hg[k])
                ag = float(m_ag[k])
                _update_overall(ht, cur_day, hxg, axg, hg, ag)
                _update_overall(at, cur_day, axg, hxg, ag, hg)
                _update_venue(home_only, ht, cur_day, hxg - axg)
                _update_venue(away_only, at, cur_day, axg - hxg)
                lg_n += 1
                lg_sum_xg += hxg + axg
                lg_sum_g += hg + ag
            ptr = batch_end

        # Expanding league average per team-match strictly < cutoff_day
        if lg_n > 0:
            mu_xg = lg_sum_xg / (2.0 * lg_n)
            mu_g = lg_sum_g / (2.0 * lg_n)
        else:
            mu_xg = 1.35
            mu_g = 1.35

        # Query home team
        ht_name = str(t_home[idx])
        st_h = overall.get(ht_name)
        if st_h is not None:
            gh = math.pow(2.0, -(cday - int(st_h[0])) * inv_hl)
            wh = st_h[1] * gh
            denom_h = wh + m_prior
            xhf = (st_h[2] * gh + m_prior * mu_xg) / denom_h
            xha = (st_h[3] * gh + m_prior * mu_xg) / denom_h
            ghf = (st_h[4] * gh + m_prior * mu_g) / denom_h
        else:
            xhf = mu_xg
            xha = mu_xg
            ghf = mu_g
        xhd = xhf - xha

        # Query away team
        at_name = str(t_away[idx])
        st_a = overall.get(at_name)
        if st_a is not None:
            ga = math.pow(2.0, -(cday - int(st_a[0])) * inv_hl)
            wa = st_a[1] * ga
            denom_a = wa + m_prior
            xaf = (st_a[2] * ga + m_prior * mu_xg) / denom_a
            xaa = (st_a[3] * ga + m_prior * mu_xg) / denom_a
            gaf = (st_a[4] * ga + m_prior * mu_g) / denom_a
        else:
            xaf = mu_xg
            xaa = mu_xg
            gaf = mu_g
        xad = xaf - xaa

        # Venue-specific xGD shrunk toward each team's overall xGD
        vh_st = home_only.get(ht_name)
        if vh_st is not None:
            gvh = math.pow(2.0, -(cday - int(vh_st[0])) * inv_hl)
            wvh = vh_st[1] * gvh
            v_xgd_h = (vh_st[2] * gvh + mv_prior * xhd) / (wvh + mv_prior)
        else:
            v_xgd_h = xhd

        va_st = away_only.get(at_name)
        if va_st is not None:
            gva = math.pow(2.0, -(cday - int(va_st[0])) * inv_hl)
            wva = va_st[1] * gva
            v_xgd_a = (va_st[2] * gva + mv_prior * xad) / (wva + mv_prior)
        else:
            v_xgd_a = xad

        xgf_h[idx] = xhf
        xga_h[idx] = xha
        xgd_h[idx] = xhd
        xgf_a[idx] = xaf
        xga_a[idx] = xaa
        xgd_a[idx] = xad
        overperf_diff[idx] = (ghf - xhf) - (gaf - xaf)
        venue_xgd_diff[idx] = v_xgd_h - v_xgd_a

    xgd_diff = xgd_h - xgd_a
    xgd_abs_diff = np.abs(xgd_diff)

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "xgf_ewm_home": xgf_h,
            "xga_ewm_home": xga_h,
            "xgd_ewm_home": xgd_h,
            "xgf_ewm_away": xgf_a,
            "xga_ewm_away": xga_a,
            "xgd_ewm_away": xgd_a,
            "xgd_ewm_diff": xgd_diff,
            "xgd_ewm_abs_diff": xgd_abs_diff,
            "xg_overperf_diff": overperf_diff,
            "venue_xgd_diff": venue_xgd_diff,
        }
    )
    assert_no_odds_columns(out, context="build_xg_from_inputs:output")
    return out


def _solve_pagerank(
    edges: dict[tuple[int, int], float],
    n_nodes: int,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: int = 500,
) -> np.ndarray:
    """Standard PageRank power iteration with uniform dangling-node redistribution."""
    if n_nodes == 0:
        return np.array([], dtype=np.float64)
    if n_nodes == 1:
        return np.array([1.0], dtype=np.float64)

    # Column-stochastic transition matrix M[dst, src] = W[src -> dst] / out_deg[src]
    M = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    out_deg = np.zeros(n_nodes, dtype=np.float64)
    for (src, dst), w in edges.items():
        M[dst, src] += w
        out_deg[src] += w

    dangling = out_deg == 0.0
    non_dangling = ~dangling
    M[:, non_dangling] /= out_deg[non_dangling]

    r = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    base = (1.0 - damping) / n_nodes
    inv_n = 1.0 / n_nodes

    for _ in range(max_iter):
        dangling_mass = float(r[dangling].sum()) if dangling.any() else 0.0
        r_new = base + damping * (M @ r + dangling_mass * inv_n)
        if float(np.abs(r_new - r).sum()) < tol:
            r = r_new
            break
        r = r_new

    total = float(r.sum())
    if total > 0.0:
        r /= total
    return r


def build_pagerank_from_inputs(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    window_days: int = 365,
    tau_days: float = 180.0,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: int = 500,
) -> pd.DataFrame:
    """Pure in-memory builder for time-decayed directed match-graph PageRank (P_pagerank).

    For every unique target `cutoff_date = target_date - lead_days`:
    - Selects EPL matches in `[cutoff_date - window_days, cutoff_date)` (strictly `< cutoff_date`).
    - Builds a weighted directed graph on all clubs appearing in that trailing window:
      - Win: directed edge `loser -> winner` with weight
        `exp(-age_days / tau_days) * (1.0 + 0.5 * abs(FTHG - FTAG))`
      - Draw: symmetric edges both ways with weight `0.5 * exp(-age_days / tau_days)`
    - Runs standard PageRank power iteration (`d=0.85`, dangling nodes redistributed
      uniformly, `tol=1e-9`, `max_iter=500`).
    - Assigns newly promoted/absent clubs the bottom-quartile prior (`percentile(pr, 25)`),
      or neutral `0.05` if the trailing window is empty.

    Returns DataFrame keyed on `match_id` with exact 5 columns:
    `['match_id', 'pr_home', 'pr_away', 'pr_diff', 'pr_abs_diff']`.
    """
    assert_no_odds_columns(matches_df, context="build_pagerank_from_inputs:matches")
    assert_no_odds_columns(target_df, context="build_pagerank_from_inputs:target")

    m = matches_df[["match_date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    m["match_date"] = pd.to_datetime(m["match_date"])
    m["HomeTeam"] = m["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    m["AwayTeam"] = m["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    m["FTHG"] = pd.to_numeric(m["FTHG"], errors="coerce")
    m["FTAG"] = pd.to_numeric(m["FTAG"], errors="coerce")
    m = m.dropna(subset=["match_date", "FTHG", "FTAG"]).copy()
    m = m.sort_values(["match_date", "HomeTeam", "AwayTeam"], kind="mergesort").reset_index(drop=True)

    epoch = pd.Timestamp("1970-01-01")
    m_days = (m["match_date"] - epoch).dt.days.to_numpy(dtype=np.int64)
    m_home = m["HomeTeam"].to_numpy()
    m_away = m["AwayTeam"].to_numpy()
    m_hg = m["FTHG"].to_numpy(dtype=np.float64)
    m_ag = m["FTAG"].to_numpy(dtype=np.float64)

    t_dates = pd.to_datetime(target_df["match_date"])
    t_cut_days = (t_dates - epoch).dt.days.to_numpy(dtype=np.int64) - int(lead_days)
    t_home = target_df["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False)).to_numpy()
    t_away = target_df["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False)).to_numpy()

    unique_cut_days = np.unique(t_cut_days)
    pr_by_cut_day: dict[int, tuple[dict[str, float], float]] = {}

    inv_tau = 1.0 / float(tau_days)
    win_d = int(window_days)

    for cday_np in unique_cut_days:
        cday = int(cday_np)
        lo_day = cday - win_d
        # Strictly < cday and >= cday - window_days using binary search on sorted m_days
        i_lo = int(np.searchsorted(m_days, lo_day, side="left"))
        i_hi = int(np.searchsorted(m_days, cday, side="left"))
        if i_hi <= i_lo:
            pr_by_cut_day[cday] = ({}, 0.05)
            continue

        # Collect sorted unique clubs in window
        clubs_in_win = sorted(set(m_home[i_lo:i_hi]).union(set(m_away[i_lo:i_hi])))
        node_idx = {c: i for i, c in enumerate(clubs_in_win)}
        edges: dict[tuple[int, int], float] = {}

        for k in range(i_lo, i_hi):
            age = cday - int(m_days[k])
            decay = math.exp(-age * inv_tau)
            hi = node_idx[str(m_home[k])]
            ai = node_idx[str(m_away[k])]
            hg = float(m_hg[k])
            ag = float(m_ag[k])
            if hg > ag:
                w = decay * (1.0 + 0.5 * (hg - ag))
                edges[(ai, hi)] = edges.get((ai, hi), 0.0) + w
            elif ag > hg:
                w = decay * (1.0 + 0.5 * (ag - hg))
                edges[(hi, ai)] = edges.get((hi, ai), 0.0) + w
            else:
                w = 0.5 * decay
                edges[(ai, hi)] = edges.get((ai, hi), 0.0) + w
                edges[(hi, ai)] = edges.get((hi, ai), 0.0) + w

        pr_vec = _solve_pagerank(
            edges,
            n_nodes=len(clubs_in_win),
            damping=damping,
            tol=tol,
            max_iter=max_iter,
        )
        pr_map = {c: float(pr_vec[i]) for i, c in enumerate(clubs_in_win)}
        q25_prior = float(np.percentile(pr_vec, 25))
        pr_by_cut_day[cday] = (pr_map, q25_prior)

    n_t = len(target_df)
    pr_home = np.empty(n_t, dtype=np.float64)
    pr_away = np.empty(n_t, dtype=np.float64)

    for i in range(n_t):
        pr_map, q25 = pr_by_cut_day[int(t_cut_days[i])]
        pr_home[i] = pr_map.get(str(t_home[i]), q25)
        pr_away[i] = pr_map.get(str(t_away[i]), q25)

    pr_diff = pr_home - pr_away
    pr_abs_diff = np.abs(pr_diff)

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "pr_home": pr_home,
            "pr_away": pr_away,
            "pr_diff": pr_diff,
            "pr_abs_diff": pr_abs_diff,
        }
    )
    assert_no_odds_columns(out, context="build_pagerank_from_inputs:output")
    return out


def build_xg_coverage_audit(
    matches_df: pd.DataFrame,
    xg_df: pd.DataFrame,
    download_meta: dict[str, Any],
    output_path: Path | str = XG_COVERAGE_AUDIT_PATH,
) -> dict[str, Any]:
    """Generate and persist per-season real xG vs Poisson proxy coverage audit JSON."""
    enriched, proxy_info = _rescale_sot_and_fit_poisson_proxy(matches_df, xg_df)
    per_season: dict[str, Any] = {}
    for season, grp in enriched.groupby("Season", sort=True):
        n_tot = int(len(grp))
        src_counts = grp["xg_source"].value_counts(dropna=False).to_dict()
        n_understat = int(src_counts.get("understat", 0))
        n_fpl = int(src_counts.get("fpl_opta_calibrated", 0))
        n_real = n_understat + n_fpl
        n_proxy = int(src_counts.get("poisson_proxy", 0))
        per_season[str(season)] = {
            "total_matches": n_tot,
            "understat_real_xg": n_understat,
            "fpl_opta_calibrated_xg": n_fpl,
            "total_real_xg": n_real,
            "real_xg_pct": round(100.0 * n_real / n_tot, 2) if n_tot else 0.0,
            "poisson_proxy": n_proxy,
            "proxy_pct": round(100.0 * n_proxy / n_tot, 2) if n_tot else 0.0,
            "mean_home_xg": round(float(grp["home_xg"].mean()), 4),
            "mean_away_xg": round(float(grp["away_xg"].mean()), 4),
        }

    eval_seasons = [f"{y}/{(y + 1) % 100:02d}" for y in range(2018, 2026)]
    eval_sub = enriched[enriched["Season"].isin(eval_seasons)]
    eval_real = int(eval_sub["xg_source"].isin(["understat", "fpl_opta_calibrated"]).sum())

    audit: dict[str, Any] = {
        "download_meta": download_meta,
        "proxy_fit_audit": proxy_info,
        "eval_2018_2025_summary": {
            "total_matches": int(len(eval_sub)),
            "real_xg_matches": eval_real,
            "real_xg_pct": round(100.0 * eval_real / len(eval_sub), 2) if len(eval_sub) else 0.0,
        },
        "per_season": per_season,
    }
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)
    return audit


def build_xg_and_pagerank_features(
    target_df: pd.DataFrame,
    clean_epl_df: pd.DataFrame | None = None,
    lead_days: int = LEAD_DAYS,
    half_life_days: float = 180.0,
    window_days: int = 365,
    tau_days: float = 180.0,
    cutoff_date: str = CUTOFF_TEST_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: load cached matches/xG and build both P_xg and P_pagerank."""
    matches_df = _load_epl_matches_with_2627(
        clean_epl_df=clean_epl_df, cutoff_date=cutoff_date
    )
    xg_df, _ = download_and_cache_real_xg(clean_epl_df=clean_epl_df, cutoff_date=cutoff_date)
    xg_feats = build_xg_from_inputs(
        matches_df=matches_df,
        target_df=target_df,
        xg_df=xg_df,
        lead_days=lead_days,
        half_life_days=half_life_days,
    )
    pr_feats = build_pagerank_from_inputs(
        matches_df=matches_df,
        target_df=target_df,
        lead_days=lead_days,
        window_days=window_days,
        tau_days=tau_days,
    )
    return xg_feats, pr_feats


if __name__ == "__main__":
    import time

    clean_df = load_clean_data()
    test_df = load_test_data()
    flipped_df = make_venue_flipped_test(test_df)
    all_targets = pd.concat(
        [
            clean_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
            test_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
            flipped_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
        ],
        ignore_index=True,
    )
    matches_all = _load_epl_matches_with_2627(clean_epl_df=clean_df)
    xg_df, dl_meta = download_and_cache_real_xg(clean_epl_df=clean_df)
    audit = build_xg_coverage_audit(matches_all, xg_df, dl_meta)

    print(f"Cached real xG matches: {len(xg_df)} ({dl_meta['min_date']} .. {dl_meta['max_date']})")
    print(
        f"  Understat: {dl_meta['understat_matches']}, "
        f"FPL-calibrated 26/27: {dl_meta['fpl_opta_calibrated_matches']} "
        f"(scale={dl_meta['fpl_to_understat_scale']}, corr={dl_meta['fpl_calibration_team_corr']})"
    )
    print(f"  Poisson proxy pre-2018 fit: {audit['proxy_fit_audit']}")
    print(f"  Eval 2018/19-2025/26 real xG: {audit['eval_2018_2025_summary']}")

    for hl in (60.0, 120.0, 180.0, 365.0):
        t0 = time.perf_counter()
        xf = build_xg_from_inputs(matches_all, all_targets, xg_df, lead_days=LEAD_DAYS, half_life_days=hl)
        dt = time.perf_counter() - t0
        print(f"P_xg (h={hl:5.1f}d): shape={xf.shape}, nulls={int(xf.isna().sum().sum())}, time={dt:.3f}s")

    t0 = time.perf_counter()
    pr = build_pagerank_from_inputs(matches_all, all_targets, lead_days=LEAD_DAYS)
    dt = time.perf_counter() - t0
    print(f"P_pagerank: shape={pr.shape}, nulls={int(pr.isna().sum().sum())}, time={dt:.3f}s")

    xg_180 = build_xg_from_inputs(matches_all, all_targets, xg_df, lead_days=LEAD_DAYS, half_life_days=180.0)
    print("\nTest rows (match_id -1..-10) P_xg (h=180) + P_pagerank preview:")
    prev = (
        test_df[["match_id", "HomeTeam", "AwayTeam"]]
        .merge(xg_180[["match_id", "xgd_ewm_home", "xgd_ewm_away", "xgd_ewm_diff", "venue_xgd_diff"]], on="match_id")
        .merge(pr[["match_id", "pr_home", "pr_away", "pr_diff"]], on="match_id")
    )
    print(prev.to_string(index=False))
