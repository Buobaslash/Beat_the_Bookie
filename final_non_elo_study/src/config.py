"""Central configuration, constants, canonical team mapping, and odds-ban guard."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_DIR: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

REPO_ROOT: Path = PROJECT_DIR.parent
DATA_DIR: Path = REPO_ROOT / "Data_Files"
CACHE_DIR: Path = PROJECT_DIR / "data_cache"
OUTPUT_DIR: Path = PROJECT_DIR / "outputs"

# Core study constants
LEAD_DAYS: int = 40
CUTOFF_TEST_DATE: str = "2026-12-21"
TEST_MATCH_DATE: str = "2027-01-30"
TEST_SEASON: str = "2026/27"
COMMON_START_SEASON: str = "2012/13"
EVAL_START_SEASON: str = "2018/19"
RANDOM_SEED: int = 42

# Strict 3-class ordering everywhere: [p_H, p_D, p_A]
CLASSES: tuple[str, str, str] = ("H", "D", "A")
CLASS_TO_IDX: dict[str, int] = {"H": 0, "D": 1, "A": 2}
IDX_TO_CLASS: dict[int, str] = {0: "H", 1: "D", 2: "A"}

# Explicit non-odds allow-list for epl-training.csv and football-data.co.uk match CSVs
TRAINING_ALLOWLIST_COLUMNS: tuple[str, ...] = (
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
)

NUMERIC_STAT_COLUMNS: tuple[str, ...] = (
    "FTHG",
    "FTAG",
    "HTHG",
    "HTAG",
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
)

LEDGER_CORE_COLUMNS: tuple[str, ...] = (
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
)

# Exact 46 canonical EPL club names appearing in epl-training.csv
CANONICAL_TEAMS: tuple[str, ...] = (
    "Arsenal",
    "Aston Villa",
    "Birmingham",
    "Blackburn",
    "Blackpool",
    "Bolton",
    "Bournemouth",
    "Bradford",
    "Brentford",
    "Brighton",
    "Burnley",
    "Cardiff",
    "Charlton",
    "Chelsea",
    "Coventry",
    "Crystal Palace",
    "Derby",
    "Everton",
    "Fulham",
    "Huddersfield",
    "Hull",
    "Ipswich",
    "Leeds",
    "Leicester",
    "Liverpool",
    "Luton",
    "Man City",
    "Man United",
    "Middlesbrough",
    "Newcastle",
    "Norwich",
    "Nott'm Forest",
    "Portsmouth",
    "QPR",
    "Reading",
    "Sheffield United",
    "Southampton",
    "Stoke",
    "Sunderland",
    "Swansea",
    "Tottenham",
    "Watford",
    "West Brom",
    "West Ham",
    "Wigan",
    "Wolves",
)

CANONICAL_TEAM_SET: frozenset[str] = frozenset(CANONICAL_TEAMS)

# Canonical team mapping: maps every canonical name + common external aliases
TEAM_NAME_MAP: dict[str, str] = {
    **{team: team for team in CANONICAL_TEAMS},
    # Required epl-test.csv & common external aliases
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Birmingham City": "Birmingham",
    "Birmingham City FC": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Blackburn Rovers FC": "Blackburn",
    "Blackpool FC": "Blackpool",
    "Bolton Wanderers": "Bolton",
    "Bolton Wanderers FC": "Bolton",
    "AFC Bournemouth": "Bournemouth",
    "Bournemouth AFC": "Bournemouth",
    "Bradford City": "Bradford",
    "Bradford City FC": "Bradford",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Brighton & Hove Albion FC": "Brighton",
    "Brighton and Hove Albion FC": "Brighton",
    "Brighton Hove Albion": "Brighton",
    "Brighton FC": "Brighton",
    "Burnley FC": "Burnley",
    "Cardiff City": "Cardiff",
    "Cardiff City FC": "Cardiff",
    "Charlton Athletic": "Charlton",
    "Charlton Athletic FC": "Charlton",
    "Chelsea FC": "Chelsea",
    "Coventry City": "Coventry",
    "Coventry City FC": "Coventry",
    "Crystal Palace FC": "Crystal Palace",
    "Derby County": "Derby",
    "Derby County FC": "Derby",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Huddersfield Town": "Huddersfield",
    "Huddersfield Town AFC": "Huddersfield",
    "Huddersfield Town FC": "Huddersfield",
    "Hull City": "Hull",
    "Hull City AFC": "Hull",
    "Hull City FC": "Hull",
    "Ipswich Town": "Ipswich",
    "Ipswich Town FC": "Ipswich",
    "Leeds United": "Leeds",
    "Leeds United FC": "Leeds",
    "Leeds Utd": "Leeds",
    "Leicester City": "Leicester",
    "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town": "Luton",
    "Luton Town FC": "Luton",
    "Manchester City": "Man City",
    "Manchester City FC": "Man City",
    "Man. City": "Man City",
    "Manchester United": "Man United",
    "Manchester United FC": "Man United",
    "Man Utd": "Man United",
    "Man. United": "Man United",
    "Manchester Utd": "Man United",
    "Middlesbrough FC": "Middlesbrough",
    "Newcastle United": "Newcastle",
    "Newcastle United FC": "Newcastle",
    "Newcastle Utd": "Newcastle",
    "Norwich City": "Norwich",
    "Norwich City FC": "Norwich",
    "Nottingham Forest": "Nott'm Forest",
    "Nottingham Forest FC": "Nott'm Forest",
    "Nottm Forest": "Nott'm Forest",
    "Nott'm Forest FC": "Nott'm Forest",
    "Notts Forest": "Nott'm Forest",
    "Portsmouth FC": "Portsmouth",
    "Queens Park Rangers": "QPR",
    "Queens Park Rangers FC": "QPR",
    "Q.P.R.": "QPR",
    "QPR FC": "QPR",
    "Reading FC": "Reading",
    "Sheffield Utd": "Sheffield United",
    "Sheffield United FC": "Sheffield United",
    "Sheff Utd": "Sheffield United",
    "Sheff United": "Sheffield United",
    "Sheffield Utd.": "Sheffield United",
    "Southampton FC": "Southampton",
    "Stoke City": "Stoke",
    "Stoke City FC": "Stoke",
    "Sunderland AFC": "Sunderland",
    "Sunderland FC": "Sunderland",
    "Swansea City": "Swansea",
    "Swansea City AFC": "Swansea",
    "Swansea City FC": "Swansea",
    "Tottenham Hotspur": "Tottenham",
    "Tottenham Hotspur FC": "Tottenham",
    "Spurs": "Tottenham",
    "Watford FC": "Watford",
    "West Bromwich Albion": "West Brom",
    "West Bromwich Albion FC": "West Brom",
    "West Bromwich": "West Brom",
    "WBA": "West Brom",
    "West Ham United": "West Ham",
    "West Ham United FC": "West Ham",
    "West Ham Utd": "West Ham",
    "Wigan Athletic": "Wigan",
    "Wigan Athletic FC": "Wigan",
    "Wolverhampton Wanderers": "Wolves",
    "Wolverhampton Wanderers FC": "Wolves",
    "Wolverhampton": "Wolves",
    "Wolves FC": "Wolves",
}

_TEAM_NAME_MAP_LOWER: dict[str, str] = {
    k.strip().lower(): v for k, v in TEAM_NAME_MAP.items()
}

# Strict Betting-Odds Ban regex (case-insensitive; safe for words like "beta")
ODDS_COLUMN_PATTERN: re.Pattern[str] = re.compile(
    r"(?:^|_)(?:odds|betting|bet365|betfair|bookie|pinnacle|implied_prob|"
    r"b365|bw|iw|ps|wh|vc|avg[hda]|max[hda])",
    re.IGNORECASE,
)


def canonicalize_team(name: str, strict: bool = False) -> str:
    """Map a team name to its canonical EPL spelling when known.

    Parameters
    ----------
    name:
        Raw team name string.
    strict:
        If True, raise ValueError if the mapped team is not one of the 46
        canonical EPL teams in ``CANONICAL_TEAMS``.
    """
    if not isinstance(name, str):
        raise TypeError(f"Team name must be str, got {type(name).__name__}: {name!r}")
    cleaned = " ".join(name.strip().split())
    mapped = TEAM_NAME_MAP.get(cleaned)
    if mapped is None:
        mapped = _TEAM_NAME_MAP_LOWER.get(cleaned.lower(), cleaned)
    if strict and mapped not in CANONICAL_TEAM_SET:
        raise ValueError(f"Unknown non-canonical EPL team name: {name!r} -> {mapped!r}")
    return mapped


def compute_season_label(match_date: pd.Timestamp) -> str:
    """Compute EPL season label (e.g., '2019/20') from a match timestamp.

    Matches in August-December belong to ``year/(year+1)``; matches in
    January-July belong to ``(year-1)/year`` (keeping June-July 2020 COVID
    restart fixtures inside ``2019/20``).
    """
    year = int(match_date.year)
    month = int(match_date.month)
    if month >= 8:
        return f"{year}/{(year + 1) % 100:02d}"
    return f"{year - 1}/{year % 100:02d}"


def season_start_year(season: str) -> int:
    """Parse start year (e.g. '2018/19' -> 2018) from a season label."""
    return int(str(season).split("/")[0])


def assert_no_odds_columns(
    df_or_columns: pd.DataFrame | Iterable[str],
    context: str = "",
) -> None:
    """Raise ValueError if any column name matches betting-odds/bookmaker patterns."""
    cols = (
        list(df_or_columns.columns)
        if isinstance(df_or_columns, pd.DataFrame)
        else list(df_or_columns)
    )
    bad = [str(c) for c in cols if ODDS_COLUMN_PATTERN.search(str(c))]
    if bad:
        ctx = f" [{context}]" if context else ""
        raise ValueError(
            f"Betting-odds / bookmaker columns forbidden{ctx}: {bad}"
        )


def ensure_dirs() -> None:
    """Ensure standard cache and output directories exist."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
