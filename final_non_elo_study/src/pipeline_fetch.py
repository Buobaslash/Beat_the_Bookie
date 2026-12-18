"""Unified orchestrator for external data acquisition, cache management, and zero-odds auditing.

Replaces ad-hoc wrapper scripts with one clean, deterministic entrypoint:
    fetch_all_external_data(cache_dir=CACHE_DIR, force_refresh=False, cutoff_date="2026-12-21")

Execution order respects all inter-module dependencies:
  1. Clean base EPL training & 30 Jan 2027 test tables (Data_Files/, read-only)
  2. football-data.co.uk non-odds E0 (2026/27) & E1 (2000/01-2026/27) -> data_cache/football_data/
  3. Curated 46-club stadium eras -> data_cache/stadium_metadata.csv
  4. NASA POWER daily meteorology + FAO-56 ET0 -> data_cache/stadium_weather_daily.csv
  5. OSRM 46x45 road travel matrix -> data_cache/travel_matrix.csv
  6. Match attendance (Transfermarkt R2 + RezaGooner allow-list) -> data_cache/attendance.csv
  7. Published 2026/27 EPL schedule (FPL API) -> data_cache/rest_2627_audit.json
  8. Transfermarkt R2 archives + Wikipedia 2026/27 managers + snapshot_2627_audit.json
  9. Real xG (Understat + calibrated FPL/Opta) + xg_coverage_audit.json
 10. Strict Betting-Odds Ban audit across all cached CSV/CSV.GZ/Parquet files
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.clean import (
    download_football_data_extra,
    load_clean_data,
    load_test_data,
)
from src.config import (
    CACHE_DIR,
    CUTOFF_TEST_DATE,
    DATA_DIR,
    assert_no_odds_columns,
)
from src.data_fans_rest import (
    download_attendance_data,
    fetch_2627_epl_schedule,
)
from src.data_squad_manager import (
    build_snapshot_2627_audit,
    download_transfermarkt_data,
    fetch_or_load_wiki_2627_managers,
    load_manager_games,
    load_tm_valuations_and_clubs,
)
from src.data_weather_travel import (
    build_stadium_metadata,
    download_travel_matrix,
    download_weather_data,
    load_stadium_metadata,
)
from src.data_xg_pagerank import (
    _load_epl_matches_with_2627,
    build_xg_coverage_audit,
    download_and_cache_real_xg,
)


def clear_data_cache(cache_dir: Path | str = CACHE_DIR) -> Path:
    """Delete and recreate ``cache_dir`` for a completely fresh external data download."""
    cache_path = Path(cache_dir)
    if cache_path.exists():
        shutil.rmtree(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


def _audit_cache_zero_odds(cache_path: Path) -> int:
    """Verify zero betting-odds columns across every tabular file in ``cache_path``."""
    scanned = 0
    for path in sorted(cache_path.rglob("*")):
        if not path.is_file():
            continue
        nl = path.name.lower()
        if nl.endswith(".csv") or nl.endswith(".csv.gz"):
            cols = list(pd.read_csv(path, nrows=0).columns)
        elif nl.endswith(".parquet"):
            cols = list(pd.read_parquet(path).columns)
        else:
            continue
        assert_no_odds_columns(cols, context=f"cache_audit:{path.relative_to(cache_path)}")
        scanned += 1
    return scanned


def fetch_all_external_data(
    cache_dir: Path | str = CACHE_DIR,
    force_refresh: bool = False,
    cutoff_date: str = CUTOFF_TEST_DATE,
    data_dir: Path | str = DATA_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Ensure all external data caches and audit JSONs exist (or wipe and re-download all).

    Parameters
    ----------
    cache_dir:
        Target cache directory (defaults to ``final_non_elo_study/data_cache``).
    force_refresh:
        If True, wipes ``cache_dir`` completely and re-downloads all external sources
        from scratch in dependency order. If False, reuses valid cached files and
        only fetches/builds missing files.
    cutoff_date:
        Strict forecast-freeze cutoff date (default ``"2026-12-21"``).
    data_dir:
        Read-only directory containing ``epl-training.csv`` and ``epl-test.csv``.
    verbose:
        Print step-by-step status and timing logs.

    Returns
    -------
    dict[str, Any]
        Structured audit summary of all fetched/verified data sources.
    """
    t0 = time.perf_counter()
    cache_path = Path(cache_dir)

    if force_refresh:
        if verbose:
            print(f"[pipeline_fetch] force_refresh=True -> wiping {cache_path} ...")
        clear_data_cache(cache_path)
    else:
        cache_path.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"[pipeline_fetch] force_refresh=False -> verifying cached external data in {cache_path} ...")

    # 1. Load canonical read-only base tables
    clean_df = load_clean_data(data_dir)
    test_df = load_test_data(data_dir)

    # 2. football-data.co.uk E0 (2026/27) & E1 (2000/01-2026/27) — must precede managers & xG
    fd_dir = cache_path / "football_data"
    fd_audit = download_football_data_extra(
        cache_dir=fd_dir,
        cutoff_date=cutoff_date,
        force=force_refresh,
    )
    if verbose:
        print(
            f"  [1/7] football-data E0/E1 : E0 26/27={fd_audit['e0_2627']['rows_post_cutoff']} rows, "
            f"E1={fd_audit['e1_total_rows']:,} rows ({fd_audit['e1_seasons_count']} seasons)"
        )

    # 3. Curated stadium eras + NASA POWER daily weather + OSRM travel matrix
    stadium_path = cache_path / "stadium_metadata.csv"
    if force_refresh or not stadium_path.exists():
        stadium_df = build_stadium_metadata(cache_path=stadium_path, save=True)
    else:
        stadium_df = load_stadium_metadata(cache_path=stadium_path)

    weather_path = cache_path / "stadium_weather_daily.csv"
    weather_df = download_weather_data(
        stadium_df=stadium_df,
        cache_path=weather_path,
        force=force_refresh,
    )
    if verbose:
        print(
            f"  [2/7] NASA POWER weather  : {len(weather_df):,} daily rows "
            f"({weather_df['location_id'].nunique()} coords)"
        )

    travel_path = cache_path / "travel_matrix.csv"
    travel_df = download_travel_matrix(
        stadium_df=stadium_df,
        cache_path=travel_path,
        force=force_refresh,
    )
    if verbose:
        print(
            f"  [3/7] OSRM travel matrix  : {len(travel_df):,} directed pairs "
            f"({int((travel_df['source'] == 'osrm').sum()):,} OSRM)"
        )

    # 4. Attendance & 2026/27 EPL schedule
    att_path = cache_path / "attendance.csv"
    att_df = download_attendance_data(
        clean_epl_df=clean_df,
        cache_path=att_path,
        force=force_refresh,
    )
    rest_audit_path = cache_path / "rest_2627_audit.json"
    _, rest_audit = fetch_2627_epl_schedule(
        test_df=test_df,
        audit_path=rest_audit_path,
        force=force_refresh,
    )
    if verbose:
        print(
            f"  [4/7] Attendance & rest   : {len(att_df):,} attendance rows; "
            f"{rest_audit['n_fixtures_pre_test']} pre-test 26/27 fixtures ({rest_audit['source']})"
        )

    # 5. Transfermarkt R2 archives + Wikipedia 2026/27 managers + snapshot_2627_audit.json
    tm_dir = cache_path / "transfermarkt"
    tm_paths = download_transfermarkt_data(cache_dir=tm_dir, force=force_refresh)
    wiki_path = tm_dir / "wiki_2627_managers.json"
    wiki_meta = fetch_or_load_wiki_2627_managers(
        cache_path=wiki_path,
        cutoff_date=cutoff_date,
        force=force_refresh,
    )
    snap_path = cache_path / "snapshot_2627_audit.json"
    if force_refresh or not snap_path.exists():
        pv_df, clubs_df = load_tm_valuations_and_clubs(cache_dir=tm_dir, download_if_missing=False)
        mg_df, mg_meta = load_manager_games(
            cache_dir=tm_dir,
            football_data_dir=fd_dir,
            cutoff_date=cutoff_date,
            include_2627_snapshot=True,
            download_if_missing=False,
        )
        snap_audit = build_snapshot_2627_audit(
            test_df=test_df,
            pv_df=pv_df,
            clubs_df=clubs_df,
            manager_games_df=mg_df,
            manager_meta=mg_meta,
            cutoff_date=cutoff_date,
            output_path=snap_path,
        )
    else:
        snap_audit = json.loads(snap_path.read_text(encoding="utf-8"))
    if verbose:
        print(
            f"  [5/7] Transfermarkt & mgr : {len(tm_paths)} archives; "
            f"TM 26/27={snap_audit['tm_clubs_covered_2627']}/{snap_audit['tm_total_clubs_2627']} clubs; "
            f"wiki={wiki_meta.get('status')}"
        )

    # 6. Real xG (Understat + calibrated 2026/27 FPL/Opta) + xg_coverage_audit.json
    xg_path = cache_path / "xg_matches.csv"
    xg_df, xg_meta = download_and_cache_real_xg(
        clean_epl_df=clean_df,
        cache_path=xg_path,
        football_data_dir=fd_dir,
        cutoff_date=cutoff_date,
        force=force_refresh,
    )
    xg_audit_path = cache_path / "xg_coverage_audit.json"
    if force_refresh or not xg_audit_path.exists():
        matches_all = _load_epl_matches_with_2627(
            clean_epl_df=clean_df,
            football_data_dir=fd_dir,
            cutoff_date=cutoff_date,
        )
        xg_audit = build_xg_coverage_audit(
            matches_df=matches_all,
            xg_df=xg_df,
            download_meta=xg_meta,
            output_path=xg_audit_path,
        )
    else:
        xg_audit = json.loads(xg_audit_path.read_text(encoding="utf-8"))
    if verbose:
        print(
            f"  [6/7] Real xG (Understat) : {len(xg_df):,} matches "
            f"({xg_meta['understat_matches']:,} Understat + {xg_meta['fpl_opta_calibrated_matches']} FPL/Opta)"
        )

    # 7. Strict Betting-Odds Ban check across all cached tabular files
    n_audited = _audit_cache_zero_odds(cache_path)
    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"  [7/7] Zero-odds audit     : {n_audited} cached tabular files verified (0 violations) "
            f"in {elapsed:.1f}s."
        )

    return {
        "cache_dir": str(cache_path),
        "force_refresh": bool(force_refresh),
        "cutoff_date": cutoff_date,
        "elapsed_seconds": round(elapsed, 2),
        "n_tabular_files_audited": n_audited,
        "football_data_audit": fd_audit,
        "rest_2627_audit": rest_audit,
        "snapshot_2627_audit": snap_audit,
        "xg_coverage_audit": xg_audit,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and verify all external non-odds datasets into data_cache/."
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Wipe data_cache/ completely and re-download all external data from scratch.",
    )
    parser.add_argument(
        "--cutoff-date",
        default=CUTOFF_TEST_DATE,
        help=f"Strict forecast-freeze cutoff date (default: {CUTOFF_TEST_DATE}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    fetch_all_external_data(
        cache_dir=CACHE_DIR,
        force_refresh=args.force_refresh,
        cutoff_date=args.cutoff_date,
        data_dir=DATA_DIR,
        verbose=True,
    )
