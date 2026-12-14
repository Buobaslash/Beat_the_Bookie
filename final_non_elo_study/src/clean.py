"""Data hygiene, canonical loading, test-set construction, and football-data E0/E1 caching."""

from __future__ import annotations

import io
import json
import sys
import time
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
    DATA_DIR,
    LEDGER_CORE_COLUMNS,
    NUMERIC_STAT_COLUMNS,
    TEST_MATCH_DATE,
    TEST_SEASON,
    TRAINING_ALLOWLIST_COLUMNS,
    assert_no_odds_columns,
    canonicalize_team,
    compute_season_label,
)

# Exact raw 0-based indices in Data_Files/epl-training.csv
BLANK_ROW_RAW_IDX: int = 5700
CORNER_FOUL_SWAP_START_RAW_IDX: int = 8841
CORNER_FOUL_SWAP_END_RAW_IDX: int = 9980  # inclusive (1,140 rows: 2023/24-2025/26)

FOOTBALL_DATA_BASE_URL: str = "https://www.football-data.co.uk/mmz4281"
FOOTBALL_DATA_CACHE_DIR: Path = CACHE_DIR / "football_data"


def _parse_dates_column(series: pd.Series) -> pd.Series:
    """Parse DD/MM/YY or DD/MM/YYYY date strings robustly into datetime64[us/ns]."""
    cleaned = series.astype(str).str.strip()
    parsed = pd.to_datetime(cleaned, dayfirst=True, format="mixed", errors="coerce")
    return parsed


def load_clean_data(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load and clean Data_Files/epl-training.csv with full hygiene assertions.

    Cleaning steps (order matters):
    1. Read only the 22 non-odds match columns via explicit ``usecols`` allow-list.
    2. Assert raw 0-based index 5700 is all-null and drop it.
    3. BEFORE resetting index or deduplicating, un-swap ``HC <-> HF`` and
       ``AC <-> AF`` on raw index range ``8841..9980`` (inclusive).
    4. Parse ``Date`` into ``match_date`` (dayfirst).
    5. Deduplicate the 100 repeated 2023/24 fixtures via
       ``drop_duplicates(subset=["match_date", "HomeTeam", "AwayTeam"], keep="last")``
       (retaining Referee ``C Kavanagh`` on 2023-10-29 Liverpool vs Nott'm Forest).
    6. Canonicalize ``HomeTeam`` and ``AwayTeam`` (assert 46 unique EPL clubs).
    7. Clip ``HST <= HS`` and ``AST <= AS``.
    8. Cast all 16 numeric stats to ``int64``.
    9. Sort chronologically by ``match_date`` (stable mergesort preserving order),
       reset index, and assign ``match_id = 0..9879`` (int64).
    10. Add ``Season`` and ``is_closed_doors`` (2020-06-17 to 2021-05-23 inclusive).
    11. Run strict integrity assertions on shape, nulls, monotonicity, and stat means.
    """
    csv_path = Path(data_dir) / "epl-training.csv"
    df = pd.read_csv(csv_path, usecols=list(TRAINING_ALLOWLIST_COLUMNS))
    assert_no_odds_columns(df, context="load_clean_data:raw")

    # 1. Verify and drop blank separator row at raw 0-based index 5700
    if BLANK_ROW_RAW_IDX not in df.index or not bool(df.loc[BLANK_ROW_RAW_IDX].isna().all()):
        raise AssertionError(
            f"Expected raw index {BLANK_ROW_RAW_IDX} in epl-training.csv to be all-null."
        )
    df = df.drop(index=BLANK_ROW_RAW_IDX).copy()

    # 2. Un-swap HC <-> HF and AC <-> AF on raw index range 8841..9980 BEFORE dedup/reset
    swap_mask = (df.index >= CORNER_FOUL_SWAP_START_RAW_IDX) & (
        df.index <= CORNER_FOUL_SWAP_END_RAW_IDX
    )
    if int(swap_mask.sum()) != 1140:
        raise AssertionError(
            f"Expected 1140 swapped rows in raw index range "
            f"{CORNER_FOUL_SWAP_START_RAW_IDX}..{CORNER_FOUL_SWAP_END_RAW_IDX}, "
            f"found {int(swap_mask.sum())}."
        )
    hc_orig = df.loc[swap_mask, "HC"].copy()
    hf_orig = df.loc[swap_mask, "HF"].copy()
    ac_orig = df.loc[swap_mask, "AC"].copy()
    af_orig = df.loc[swap_mask, "AF"].copy()
    df.loc[swap_mask, "HC"] = hf_orig
    df.loc[swap_mask, "HF"] = hc_orig
    df.loc[swap_mask, "AC"] = af_orig
    df.loc[swap_mask, "AF"] = ac_orig

    # 3. Parse Date -> match_date
    df["match_date"] = _parse_dates_column(df["Date"])
    if df["match_date"].isna().any():
        raise AssertionError("Failed to parse one or more Date values in epl-training.csv.")

    # 4. Canonicalize team names before deduplication
    df["HomeTeam"] = df["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=True))
    df["AwayTeam"] = df["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=True))

    # 5. Deduplicate 100 repeated 2023/24 fixtures keeping last
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["match_date", "HomeTeam", "AwayTeam"], keep="last").copy()
    if n_before_dedup - len(df) != 100:
        raise AssertionError(
            f"Expected 100 duplicate fixtures dropped, actually dropped {n_before_dedup - len(df)}."
        )

    # Verify canonical referee on 2023-10-29 Liverpool vs Nott'm Forest
    liv_check = df[
        (df["match_date"] == pd.Timestamp("2023-10-29"))
        & (df["HomeTeam"] == "Liverpool")
        & (df["AwayTeam"] == "Nott'm Forest")
    ]
    if len(liv_check) != 1 or str(liv_check["Referee"].iloc[0]).strip() != "C Kavanagh":
        raise AssertionError(
            f"Expected single 2023-10-29 Liverpool vs Nott'm Forest row with Referee 'C Kavanagh', "
            f"got {liv_check[['Referee', 'HC', 'HF']].to_dict('records')}."
        )

    # 6. Clip impossible shots-on-target > total shots
    df["HST"] = np.minimum(df["HST"].to_numpy(), df["HS"].to_numpy())
    df["AST"] = np.minimum(df["AST"].to_numpy(), df["AS"].to_numpy())

    # 7. Cast all 16 numeric stats to int64
    for col in NUMERIC_STAT_COLUMNS:
        df[col] = df[col].round().astype(np.int64)

    # 8. Sort chronologically (stable sort preserving original order on ties), assign match_id
    df = df.sort_values("match_date", kind="mergesort").reset_index(drop=True)
    df.insert(0, "match_id", np.arange(len(df), dtype=np.int64))

    # 9. Compute Season and is_closed_doors
    df["Season"] = [compute_season_label(ts) for ts in df["match_date"]]
    df["is_closed_doors"] = (
        (df["match_date"] >= pd.Timestamp("2020-06-17"))
        & (df["match_date"] <= pd.Timestamp("2021-05-23"))
    ).astype(np.int64)

    # 10. Final hygiene assertions
    assert_no_odds_columns(df, context="load_clean_data:clean")
    if len(df) != 9880:
        raise AssertionError(f"Expected 9880 clean matches, got {len(df)}.")
    if int(df.isna().sum().sum()) != 0:
        raise AssertionError(f"Unexpected nulls in clean data: {df.isna().sum().to_dict()}")
    if not bool(df["match_date"].is_monotonic_increasing):
        raise AssertionError("match_date is not monotonically increasing after sort.")

    unique_teams = set(df["HomeTeam"]).union(set(df["AwayTeam"]))
    if unique_teams != CANONICAL_TEAM_SET or len(unique_teams) != 46:
        raise AssertionError(
            f"Expected exact 46 canonical teams, got {len(unique_teams)}: "
            f"diff={unique_teams.symmetric_difference(CANONICAL_TEAM_SET)}"
        )

    df_recent = df[df["Season"].isin(["2023/24", "2024/25", "2025/26"])]
    hc_mean = float(df_recent["HC"].mean())
    hf_mean = float(df_recent["HF"].mean())
    if not (4.0 <= hc_mean <= 7.5):
        raise AssertionError(f"Recent 3-season HC mean out of bounds [4.0, 7.5]: {hc_mean:.3f}")
    if not (8.0 <= hf_mean <= 14.0):
        raise AssertionError(f"Recent 3-season HF mean out of bounds [8.0, 14.0]: {hf_mean:.3f}")

    # Sanity check FTR consistency with goals
    expected_ftr = np.where(
        df["FTHG"] > df["FTAG"], "H", np.where(df["FTHG"] < df["FTAG"], "A", "D")
    )
    if not bool((df["FTR"].to_numpy() == expected_ftr).all()):
        raise AssertionError("FTR does not match FTHG vs FTAG in epl-training.csv.")

    return df


def load_test_data(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Load Data_Files/epl-test.csv with canonical names and negative match_ids -1..-10."""
    csv_path = Path(data_dir) / "epl-test.csv"
    raw = pd.read_csv(csv_path, usecols=["Date", "HomeTeam", "AwayTeam"])
    assert_no_odds_columns(raw, context="load_test_data:raw")

    if len(raw) != 10:
        raise AssertionError(f"Expected 10 test rows in epl-test.csv, got {len(raw)}.")

    df = pd.DataFrame(
        {
            "match_id": np.arange(-1, -1 - len(raw), -1, dtype=np.int64),
            "raw_Date": raw["Date"].astype(str),
            "raw_HomeTeam": raw["HomeTeam"].astype(str),
            "raw_AwayTeam": raw["AwayTeam"].astype(str),
            "Date": raw["Date"].astype(str),
            "match_date": pd.Timestamp(TEST_MATCH_DATE),
            "Season": TEST_SEASON,
            "HomeTeam": raw["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=True)),
            "AwayTeam": raw["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=True)),
            "is_closed_doors": np.zeros(len(raw), dtype=np.int64),
        }
    )
    assert_no_odds_columns(df, context="load_test_data:clean")
    return df


def make_venue_flipped_test(test_df: pd.DataFrame) -> pd.DataFrame:
    """Create venue-flipped test fixtures with match_id = -101..-110."""
    flipped = test_df.copy().reset_index(drop=True)
    flipped["match_id"] = np.arange(-101, -101 - len(flipped), -1, dtype=np.int64)
    flipped["HomeTeam"], flipped["AwayTeam"] = (
        test_df["AwayTeam"].to_numpy().copy(),
        test_df["HomeTeam"].to_numpy().copy(),
    )
    if "raw_HomeTeam" in flipped.columns and "raw_AwayTeam" in flipped.columns:
        flipped["raw_HomeTeam"], flipped["raw_AwayTeam"] = (
            test_df["raw_AwayTeam"].to_numpy().copy(),
            test_df["raw_HomeTeam"].to_numpy().copy(),
        )
    assert_no_odds_columns(flipped, context="make_venue_flipped_test")
    return flipped


def _fetch_football_data_csv_non_odds(
    url: str,
    tier: str,
    season_label: str,
    session: requests.Session,
    timeout: float = 20.0,
    max_retries: int = 2,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Fetch a single football-data.co.uk CSV, reading ONLY allow-listed non-odds columns."""
    meta: dict[str, Any] = {
        "url": url,
        "tier": tier,
        "season": season_label,
        "status": None,
        "rows": 0,
        "error": None,
    }
    allowed_set = set(TRAINING_ALLOWLIST_COLUMNS)

    resp: requests.Response | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            meta["status"] = resp.status_code
            if resp.status_code == 200:
                break
            if resp.status_code == 404:
                meta["error"] = "HTTP 404"
                return None, meta
        except requests.RequestException as exc:
            meta["error"] = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries:
            time.sleep(0.5 * (attempt + 1))

    if resp is None or resp.status_code != 200:
        if meta["error"] is None:
            meta["error"] = f"HTTP {meta['status']}"
        return None, meta

    text = resp.content.decode("utf-8-sig", errors="replace")
    try:
        df = pd.read_csv(
            io.StringIO(text),
            usecols=lambda c: str(c).strip() in allowed_set,
            on_bad_lines="skip",
        )
    except Exception as exc:
        meta["error"] = f"parse_error: {type(exc).__name__}: {exc}"
        return None, meta

    df.columns = [str(c).strip() for c in df.columns]
    assert_no_odds_columns(df, context=f"football_data:{tier}:{season_label}")

    missing_core = [c for c in LEDGER_CORE_COLUMNS if c not in df.columns]
    if missing_core:
        meta["error"] = f"missing_core_cols:{missing_core}"
        return None, meta

    df = df.dropna(subset=list(LEDGER_CORE_COLUMNS)).copy()
    df["match_date"] = _parse_dates_column(df["Date"])
    df = df.dropna(subset=["match_date"]).copy()

    # Coerce goals and filter invalid rows
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"]).copy()
    df["FTHG"] = df["FTHG"].round().astype(np.int64)
    df["FTAG"] = df["FTAG"].round().astype(np.int64)
    df["FTR"] = df["FTR"].astype(str).str.strip().str.upper()
    df = df[df["FTR"].isin(["H", "D", "A"])].copy()

    # Harmonize team names (strict=False preserves Championship clubs cleanly)
    df["HomeTeam"] = df["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    df["AwayTeam"] = df["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))

    # Recompute Season from match_date so June-July fixtures stay in correct season
    df["Season"] = [compute_season_label(ts) for ts in df["match_date"]]
    df["Tier"] = tier

    # Ensure optional stat columns are numeric if present, and assert zero odds
    for col in NUMERIC_STAT_COLUMNS:
        if col in df.columns and col not in ("FTHG", "FTAG"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    assert_no_odds_columns(df, context=f"football_data_clean:{tier}:{season_label}")
    meta["rows"] = int(len(df))
    return df, meta


def download_football_data_extra(
    cache_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
    force: bool = False,
) -> dict[str, Any]:
    """Download and cache non-odds football-data.co.uk E0 (2026/27) and E1 (2000/01-2026/27).

    Strictly filters all rows to ``match_date <= cutoff_date`` and enforces
    ``assert_no_odds_columns`` before writing anything to disk.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    e0_out = cache_path / "e0_2627.csv"
    e1_out = cache_path / "e1_all.csv"
    audit_out = cache_path / "download_audit.json"

    if not force and e0_out.exists() and e1_out.exists() and audit_out.exists():
        with open(audit_out, "r", encoding="utf-8") as fh:
            return json.load(fh)

    cutoff_ts = pd.Timestamp(cutoff_date)
    session = requests.Session()
    session.headers.update({"User-Agent": "COMP0036-EPL-Research/1.0"})

    # 1. Fetch 2026/27 E0 (Premier League) up to cutoff_date
    e0_url = f"{FOOTBALL_DATA_BASE_URL}/2627/E0.csv"
    e0_df, e0_meta = _fetch_football_data_csv_non_odds(
        e0_url, tier="E0", season_label="2026/27", session=session
    )
    e0_keep_cols = [
        "Tier",
        "Season",
        "match_date",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
        "HTHG",
        "HTAG",
        "HTR",
        "Referee",
        "HS",
        "AS",
        "HST",
        "AST",
        "HC",
        "AC",
        "HF",
        "AF",
        "HY",
        "AY",
        "HR",
        "AR",
    ]
    if e0_df is not None and len(e0_df) > 0:
        e0_df = e0_df[e0_df["match_date"] <= cutoff_ts].copy()
        e0_df = e0_df.drop_duplicates(
            subset=["match_date", "HomeTeam", "AwayTeam"], keep="last"
        )
        e0_df = e0_df.sort_values("match_date", kind="mergesort").reset_index(drop=True)
        for col in e0_keep_cols:
            if col not in e0_df.columns:
                e0_df[col] = np.nan
        e0_df = e0_df[e0_keep_cols]
        e0_meta["rows_post_cutoff"] = int(len(e0_df))
        e0_meta["min_date"] = str(e0_df["match_date"].min().date()) if len(e0_df) else None
        e0_meta["max_date"] = str(e0_df["match_date"].max().date()) if len(e0_df) else None
    else:
        e0_df = pd.DataFrame(columns=e0_keep_cols)
        e0_meta["rows_post_cutoff"] = 0
        e0_meta["min_date"] = None
        e0_meta["max_date"] = None

    assert_no_odds_columns(e0_df, context="save:e0_2627")
    e0_df.to_csv(e0_out, index=False)

    # 2. Fetch 2000/01..2026/27 E1 (Championship)
    e1_frames: list[pd.DataFrame] = []
    e1_season_logs: list[dict[str, Any]] = []
    e1_keep_cols = [
        "Tier",
        "Season",
        "match_date",
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR",
    ]

    for start_yr in range(2000, 2027):
        yy1 = f"{start_yr % 100:02d}"
        yy2 = f"{(start_yr + 1) % 100:02d}"
        season_label = f"{start_yr}/{yy2}"
        url = f"{FOOTBALL_DATA_BASE_URL}/{yy1}{yy2}/E1.csv"
        df_s, meta_s = _fetch_football_data_csv_non_odds(
            url, tier="E1", season_label=season_label, session=session
        )
        if df_s is not None and len(df_s) > 0:
            df_s = df_s[df_s["match_date"] <= cutoff_ts].copy()
            meta_s["rows_post_cutoff"] = int(len(df_s))
            if len(df_s) > 0:
                meta_s["min_date"] = str(df_s["match_date"].min().date())
                meta_s["max_date"] = str(df_s["match_date"].max().date())
                e1_frames.append(df_s[e1_keep_cols])
            else:
                meta_s["min_date"] = None
                meta_s["max_date"] = None
        else:
            meta_s["rows_post_cutoff"] = 0
            meta_s["min_date"] = None
            meta_s["max_date"] = None
        e1_season_logs.append(meta_s)

    if e1_frames:
        e1_all = pd.concat(e1_frames, ignore_index=True)
        e1_all = e1_all.drop_duplicates(
            subset=["match_date", "HomeTeam", "AwayTeam"], keep="last"
        )
        e1_all = e1_all.sort_values("match_date", kind="mergesort").reset_index(drop=True)
    else:
        e1_all = pd.DataFrame(columns=e1_keep_cols)

    assert_no_odds_columns(e1_all, context="save:e1_all")
    e1_all.to_csv(e1_out, index=False)

    seasons_covered = sorted(e1_all["Season"].unique().tolist()) if len(e1_all) else []
    audit: dict[str, Any] = {
        "cutoff_date": cutoff_date,
        "e0_2627": e0_meta,
        "e1_total_rows": int(len(e1_all)),
        "e1_seasons_count": len(seasons_covered),
        "e1_seasons_covered": seasons_covered,
        "e1_min_date": str(e1_all["match_date"].min().date()) if len(e1_all) else None,
        "e1_max_date": str(e1_all["match_date"].max().date()) if len(e1_all) else None,
        "e1_season_logs": e1_season_logs,
    }
    with open(audit_out, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    return audit


def load_combined_ledger(
    clean_epl_df: pd.DataFrame | None = None,
    cache_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
    include_e1: bool = True,
    include_e0_2627: bool = True,
) -> pd.DataFrame:
    """Return chronological combined E0 + E1 ledger with zero odds columns.

    Columns returned: ``Tier, match_date, Season, HomeTeam, AwayTeam, FTHG, FTAG, FTR``.
    """
    if clean_epl_df is None:
        clean_epl_df = load_clean_data()

    ledger_cols = ["Tier", "match_date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    cutoff_ts = pd.Timestamp(cutoff_date)

    e0_base = clean_epl_df[
        ["match_date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    ].copy()
    e0_base["Tier"] = "E0"
    frames: list[pd.DataFrame] = [e0_base[ledger_cols]]

    cache_path = Path(cache_dir)
    if include_e0_2627:
        e0_2627_path = cache_path / "e0_2627.csv"
        if e0_2627_path.exists():
            e0_extra = pd.read_csv(e0_2627_path)
            assert_no_odds_columns(e0_extra, context="load_combined_ledger:e0_2627")
            if len(e0_extra) > 0:
                e0_extra["match_date"] = pd.to_datetime(e0_extra["match_date"])
                e0_extra = e0_extra[e0_extra["match_date"] <= cutoff_ts].copy()
                e0_extra["Tier"] = "E0"
                e0_extra["HomeTeam"] = e0_extra["HomeTeam"].map(
                    lambda x: canonicalize_team(str(x), strict=False)
                )
                e0_extra["AwayTeam"] = e0_extra["AwayTeam"].map(
                    lambda x: canonicalize_team(str(x), strict=False)
                )
                e0_extra["FTHG"] = e0_extra["FTHG"].round().astype(np.int64)
                e0_extra["FTAG"] = e0_extra["FTAG"].round().astype(np.int64)
                frames.append(e0_extra[ledger_cols])

    if include_e1:
        e1_path = cache_path / "e1_all.csv"
        if e1_path.exists():
            e1_df = pd.read_csv(e1_path)
            assert_no_odds_columns(e1_df, context="load_combined_ledger:e1_all")
            if len(e1_df) > 0:
                e1_df["match_date"] = pd.to_datetime(e1_df["match_date"])
                e1_df = e1_df[e1_df["match_date"] <= cutoff_ts].copy()
                e1_df["Tier"] = "E1"
                e1_df["HomeTeam"] = e1_df["HomeTeam"].map(
                    lambda x: canonicalize_team(str(x), strict=False)
                )
                e1_df["AwayTeam"] = e1_df["AwayTeam"].map(
                    lambda x: canonicalize_team(str(x), strict=False)
                )
                e1_df["FTHG"] = e1_df["FTHG"].round().astype(np.int64)
                e1_df["FTAG"] = e1_df["FTAG"].round().astype(np.int64)
                frames.append(e1_df[ledger_cols])

    ledger = pd.concat(frames, ignore_index=True)
    ledger = ledger.drop_duplicates(
        subset=["Tier", "match_date", "HomeTeam", "AwayTeam"], keep="first"
    )
    ledger = ledger.sort_values(
        ["match_date", "Tier", "HomeTeam", "AwayTeam"], kind="mergesort"
    ).reset_index(drop=True)
    assert_no_odds_columns(ledger, context="load_combined_ledger:combined")
    return ledger


if __name__ == "__main__":
    clean_df = load_clean_data()
    test_df = load_test_data()
    flipped_df = make_venue_flipped_test(test_df)
    print(f"Clean EPL shape: {clean_df.shape}")
    print(
        f"Date range: {clean_df['match_date'].min().date()} .. "
        f"{clean_df['match_date'].max().date()} ({clean_df['Season'].nunique()} seasons)"
    )
    recent = clean_df[clean_df["Season"].isin(["2023/24", "2024/25", "2025/26"])]
    print(
        f"Recent 3 seasons HC mean={recent['HC'].mean():.3f}, HF mean={recent['HF'].mean():.3f}, "
        f"AC mean={recent['AC'].mean():.3f}, AF mean={recent['AF'].mean():.3f}"
    )
    print(f"Closed-doors matches: {int(clean_df['is_closed_doors'].sum())}")
    print(f"Test rows: {len(test_df)}, Flipped test rows: {len(flipped_df)}")

    audit = download_football_data_extra()
    print("Football-data download audit summary:")
    print(f"  E0 26/27: status={audit['e0_2627']['status']}, rows_post_cutoff={audit['e0_2627']['rows_post_cutoff']}, dates={audit['e0_2627']['min_date']}..{audit['e0_2627']['max_date']}, err={audit['e0_2627']['error']}")
    print(f"  E1 all: rows={audit['e1_total_rows']}, seasons={audit['e1_seasons_count']}, dates={audit['e1_min_date']}..{audit['e1_max_date']}")
    failed_e1 = [x for x in audit["e1_season_logs"] if x["rows_post_cutoff"] == 0]
    if failed_e1:
        print(f"  E1 empty/failed seasons: {[(x['season'], x['status'], x['error']) for x in failed_e1]}")

    ledger = load_combined_ledger(clean_df)
    print(f"Combined ledger rows: {len(ledger)} (Tier counts: {ledger['Tier'].value_counts().to_dict()})")
