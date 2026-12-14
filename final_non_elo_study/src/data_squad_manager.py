"""Transfermarkt squad valuations (P_tm) and manager tenure (P_mgr) feature builders.

Design guarantees:
1. Strict Betting-Odds Ban: zero odds/bookmaker columns ever loaded or saved.
2. Strict 40-Day Forecast-Freeze Cutoff: for every target match at date `t`, ALL
   valuation and manager features use ONLY records with `date < t - lead_days`
   (strictly `< cutoff_date`), batched by calendar date.
3. Zero Club-Attribution Look-Ahead in Transfermarkt Valuations:
   Empirical verification of `dcaribou/transfermarkt-datasets` `player_valuations.csv.gz`
   shows that `current_club_id` stores a player's latest scraped top-league club ID
   (introducing look-ahead for historical transfers), whereas `current_club_name`
   records the player's true historical club at each valuation date (verified on
   multi-club transfer histories such as Declan Rice, Erling Haaland, Harry Kane,
   Tomas Rosicky, and Ashley Cole). Therefore `build_tm_from_inputs` attributes every
   valuation strictly via `current_club_name` mapped through the explicit 46-club
   `TM_TO_CANON` dictionary (achieving 46/46 EPL club coverage and 300/300 non-empty
   `(season, club)` pairs across 2012/13-2026/27).
4. Pure In-Memory Builder Contract:
   `build_tm_from_inputs` and `build_manager_from_inputs` accept DataFrames directly
   and perform zero disk/network I/O so offline temporal-leakage mutation tests can
   verify bit-for-bit invariance under post-cutoff mutations.
5. Pandas 3.0 `datetime64[us]` safety:
   Never divide `.astype("int64")` by `86_400_000_000_000`; always compute day deltas
   via `(dt_a - dt_b).dt.days` or Python `Timestamp` subtraction `.days`.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

from src.clean import FOOTBALL_DATA_CACHE_DIR, load_clean_data, load_test_data, make_venue_flipped_test
from src.config import (
    CACHE_DIR,
    CANONICAL_TEAM_SET,
    CANONICAL_TEAMS,
    CUTOFF_TEST_DATE,
    LEAD_DAYS,
    assert_no_odds_columns,
    canonicalize_team,
    compute_season_label,
    season_start_year,
)

TM_R2_BASE_URL: str = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/"
TM_R2_FILES: tuple[str, ...] = (
    "clubs.csv.gz",
    "player_valuations.csv.gz",
    "games.csv.gz",
    "club_games.csv.gz",
)
TM_CACHE_DIR: Path = CACHE_DIR / "transfermarkt"
WIKI_2627_CACHE_PATH: Path = TM_CACHE_DIR / "wiki_2627_managers.json"
SNAPSHOT_2627_AUDIT_PATH: Path = CACHE_DIR / "snapshot_2627_audit.json"

WIKI_API_URL: str = "https://en.wikipedia.org/w/api.php"
WIKI_2627_TITLE: str = "2026–27 Premier League"

# Explicit 46-club mapping from Transfermarkt club names -> exact 46 canonical EPL names.
TM_TO_CANON: dict[str, str] = {
    "Arsenal FC": "Arsenal",
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Aston Villa FC": "Aston Villa",
    "Birmingham City": "Birmingham",
    "Birmingham City FC": "Birmingham",
    "Birmingham": "Birmingham",
    "Blackburn Rovers": "Blackburn",
    "Blackburn Rovers FC": "Blackburn",
    "Blackburn": "Blackburn",
    "Blackpool FC": "Blackpool",
    "Blackpool": "Blackpool",
    "Bolton Wanderers": "Bolton",
    "Bolton Wanderers FC": "Bolton",
    "Bolton": "Bolton",
    "AFC Bournemouth": "Bournemouth",
    "Bournemouth": "Bournemouth",
    "Bradford City": "Bradford",
    "Bradford City FC": "Bradford",
    "Bradford": "Bradford",
    "Brentford FC": "Brentford",
    "Brentford": "Brentford",
    "Brighton & Hove Albion": "Brighton",
    "Brighton & Hove Albion FC": "Brighton",
    "Brighton and Hove Albion": "Brighton",
    "Brighton": "Brighton",
    "Burnley FC": "Burnley",
    "Burnley": "Burnley",
    "Cardiff City": "Cardiff",
    "Cardiff City FC": "Cardiff",
    "Cardiff": "Cardiff",
    "Charlton Athletic": "Charlton",
    "Charlton Athletic FC": "Charlton",
    "Charlton": "Charlton",
    "Chelsea FC": "Chelsea",
    "Chelsea": "Chelsea",
    "Coventry City": "Coventry",
    "Coventry City FC": "Coventry",
    "Coventry": "Coventry",
    "Crystal Palace": "Crystal Palace",
    "Crystal Palace FC": "Crystal Palace",
    "Derby County": "Derby",
    "Derby County FC": "Derby",
    "Derby": "Derby",
    "Everton FC": "Everton",
    "Everton": "Everton",
    "Fulham FC": "Fulham",
    "Fulham": "Fulham",
    "Huddersfield Town": "Huddersfield",
    "Huddersfield Town AFC": "Huddersfield",
    "Huddersfield": "Huddersfield",
    "Hull City": "Hull",
    "Hull City AFC": "Hull",
    "Hull": "Hull",
    "Ipswich Town": "Ipswich",
    "Ipswich Town FC": "Ipswich",
    "Ipswich": "Ipswich",
    "Leeds United": "Leeds",
    "Leeds United FC": "Leeds",
    "Leeds": "Leeds",
    "Leicester City": "Leicester",
    "Leicester City FC": "Leicester",
    "Leicester": "Leicester",
    "Liverpool FC": "Liverpool",
    "Liverpool": "Liverpool",
    "Luton Town": "Luton",
    "Luton Town FC": "Luton",
    "Luton": "Luton",
    "Manchester City": "Man City",
    "Manchester City FC": "Man City",
    "Man City": "Man City",
    "Manchester United": "Man United",
    "Manchester United FC": "Man United",
    "Man United": "Man United",
    "Middlesbrough FC": "Middlesbrough",
    "Middlesbrough": "Middlesbrough",
    "Newcastle United": "Newcastle",
    "Newcastle United FC": "Newcastle",
    "Newcastle": "Newcastle",
    "Norwich City": "Norwich",
    "Norwich City FC": "Norwich",
    "Norwich": "Norwich",
    "Nottingham Forest": "Nott'm Forest",
    "Nottingham Forest FC": "Nott'm Forest",
    "Nott'm Forest": "Nott'm Forest",
    "Portsmouth FC": "Portsmouth",
    "Portsmouth": "Portsmouth",
    "Queens Park Rangers": "QPR",
    "Queens Park Rangers FC": "QPR",
    "QPR": "QPR",
    "Reading FC": "Reading",
    "Reading": "Reading",
    "Sheffield United": "Sheffield United",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Southampton": "Southampton",
    "Stoke City": "Stoke",
    "Stoke City FC": "Stoke",
    "Stoke": "Stoke",
    "Sunderland AFC": "Sunderland",
    "Sunderland FC": "Sunderland",
    "Sunderland": "Sunderland",
    "Swansea City": "Swansea",
    "Swansea City AFC": "Swansea",
    "Swansea": "Swansea",
    "Tottenham Hotspur": "Tottenham",
    "Tottenham Hotspur FC": "Tottenham",
    "Tottenham": "Tottenham",
    "Watford FC": "Watford",
    "Watford": "Watford",
    "West Bromwich Albion": "West Brom",
    "West Bromwich Albion FC": "West Brom",
    "West Brom": "West Brom",
    "West Ham United": "West Ham",
    "West Ham United FC": "West Ham",
    "West Ham": "West Ham",
    "Wigan Athletic": "Wigan",
    "Wigan Athletic FC": "Wigan",
    "Wigan": "Wigan",
    "Wolverhampton Wanderers": "Wolves",
    "Wolverhampton Wanderers FC": "Wolves",
    "Wolves": "Wolves",
}

# Verified GB1 + English club IDs in Transfermarkt `clubs.csv.gz` / `games.csv.gz`
TM_CLUB_ID_TO_CANON: dict[int, str] = {
    11: "Arsenal",
    405: "Aston Villa",
    337: "Birmingham",
    164: "Blackburn",
    1181: "Blackpool",
    355: "Bolton",
    989: "Bournemouth",
    1027: "Bradford",
    1148: "Brentford",
    1237: "Brighton",
    1132: "Burnley",
    603: "Cardiff",
    358: "Charlton",
    631: "Chelsea",
    990: "Coventry",
    873: "Crystal Palace",
    22: "Derby",
    29: "Everton",
    931: "Fulham",
    1110: "Huddersfield",
    3008: "Hull",
    677: "Ipswich",
    399: "Leeds",
    1003: "Leicester",
    31: "Liverpool",
    1031: "Luton",
    281: "Man City",
    985: "Man United",
    641: "Middlesbrough",
    762: "Newcastle",
    1123: "Norwich",
    703: "Nott'm Forest",
    1020: "Portsmouth",
    1039: "QPR",
    1032: "Reading",
    350: "Sheffield United",
    180: "Southampton",
    512: "Stoke",
    289: "Sunderland",
    2288: "Swansea",
    148: "Tottenham",
    1010: "Watford",
    984: "West Brom",
    379: "West Ham",
    1071: "Wigan",
    543: "Wolves",
}

# Assert TM_TO_CANON covers all 46 canonical EPL clubs exactly
assert set(TM_TO_CANON.values()) == CANONICAL_TEAM_SET, (
    f"TM_TO_CANON mismatch: {set(TM_TO_CANON.values()).symmetric_difference(CANONICAL_TEAM_SET)}"
)

TM_FEATURE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "tm_log_home",
    "tm_log_away",
    "tm_log_diff",
    "tm_abs_log_diff",
)

MGR_FEATURE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "mgr_days_home",
    "mgr_days_away",
    "mgr_log_days_home",
    "mgr_log_days_away",
    "mgr_log_days_diff",
    "mgr_matches_home",
    "mgr_matches_away",
    "is_new_mgr_90d_home",
    "is_new_mgr_90d_away",
)


def map_tm_club_name(name: Any) -> str | None:
    """Map a Transfermarkt club name to one of the 46 canonical EPL clubs, or None."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    cleaned = " ".join(str(name).strip().split())
    if not cleaned:
        return None
    mapped = TM_TO_CANON.get(cleaned)
    if mapped is not None:
        return mapped
    cand = canonicalize_team(cleaned, strict=False)
    return cand if cand in CANONICAL_TEAM_SET else None


def normalize_manager_key(name: Any) -> str:
    """Normalize manager name to a diacritic-free lowercase comparison key."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = " ".join(text.strip().lower().split())
    return text


def download_transfermarkt_data(
    cache_dir: Path | str = TM_CACHE_DIR,
    force: bool = False,
    timeout: float = 120.0,
) -> dict[str, Path]:
    """Download and cache dcaribou/transfermarkt-datasets R2 CSV.gz files."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": "COMP0036-EPL-Research/1.0"})

    for fn in TM_R2_FILES:
        dst = cache_path / fn
        if force or not dst.exists() or dst.stat().st_size == 0:
            url = f"{TM_R2_BASE_URL}{fn}"
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            dst.write_bytes(resp.content)
        paths[fn] = dst
    return paths


def _clean_wikitext_cell(cell: str) -> str:
    """Extract readable text from a Wikipedia table cell."""
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", cell, flags=re.S)
    s = re.sub(r"<ref[^/>]*/>", "", s)
    # Remove data-sort-value="..."| and rowspan/colspan attributes before leading pipe
    s = re.sub(r'^(?:data-sort-value="[^"]*"|rowspan="\d+"|colspan="\d+"|\s)+\|', "", s.strip())
    # Remove flag templates {{#invoke:flag|icon|...}} or {{flagicon|...}}
    s = re.sub(r"\{\{[^}]*\}\}", "", s)
    # Convert wikilinks [[Target|Label]] -> Label, [[Target]] -> Target
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = s.replace("''", "").strip()
    return " ".join(s.split())


def _parse_wiki_2627_managers(wikitext: str, cutoff_date: str = CUTOFF_TEST_DATE) -> dict[str, Any]:
    """Parse Wikipedia 2026-27 Premier League personnel and managerial changes tables."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    personnel: dict[str, str] = {}

    m1 = re.search(r"==\s*Personnel and kits\s*==(.*?)(?===\s*Managerial changes)", wikitext, re.S)
    if m1:
        block = re.sub(r"<ref[^>]*>.*?</ref>", "", m1.group(1), flags=re.S)
        block = re.sub(r"<ref[^/>]*/>", "", block)
        for row in block.split("|-")[1:]:
            cells = [line.strip()[1:] for line in row.strip().splitlines() if line.strip().startswith("|")]
            if len(cells) >= 2:
                club = map_tm_club_name(_clean_wikitext_cell(cells[0]))
                mgr = _clean_wikitext_cell(cells[1])
                if club and mgr:
                    personnel[club] = mgr

    changes: list[dict[str, Any]] = []
    m2 = re.search(r"===\s*Managerial changes\s*===(.*?)(?===[^=])", wikitext, re.S)
    if m2:
        block = re.sub(r"<ref[^>]*>.*?</ref>", "", m2.group(1), flags=re.S)
        block = re.sub(r"<ref[^/>]*/>", "", block)
        # Track active rowspans for date_of_vacancy / position columns if needed
        active_rowspans: dict[int, tuple[int, str]] = {}
        for row in block.split("|-")[1:]:
            raw_lines = [line.strip() for line in row.strip().splitlines() if line.strip().startswith("|") and not line.strip().startswith("|}")]
            if not raw_lines:
                continue
            # Expand rowspans into 7 logical columns:
            # 0: Team, 1: Outgoing, 2: Manner, 3: Date of vacancy, 4: Position, 5: Incoming, 6: Date of appointment
            logical: list[str] = []
            raw_idx = 0
            for col_idx in range(7):
                if col_idx in active_rowspans:
                    rem, val = active_rowspans[col_idx]
                    logical.append(val)
                    if rem <= 1:
                        del active_rowspans[col_idx]
                    else:
                        active_rowspans[col_idx] = (rem - 1, val)
                elif raw_idx < len(raw_lines):
                    cell = raw_lines[raw_idx][1:].strip()
                    raw_idx += 1
                    rs_match = re.search(r'rowspan\s*=\s*"?(\d+)"?', cell)
                    cleaned = _clean_wikitext_cell(cell)
                    logical.append(cleaned)
                    if rs_match:
                        span = int(rs_match.group(1))
                        if span > 1:
                            active_rowspans[col_idx] = (span - 1, cleaned)
                else:
                    logical.append("")

            club = map_tm_club_name(logical[0])
            outgoing = logical[1]
            incoming = logical[5]
            appt_str = logical[6]
            appt_dt = pd.to_datetime(appt_str, errors="coerce")
            if club and incoming and pd.notna(appt_dt):
                if appt_dt < cutoff_ts:
                    changes.append(
                        {
                            "club": club,
                            "outgoing_manager": outgoing,
                            "incoming_manager": incoming,
                            "appointment_date": str(appt_dt.date()),
                        }
                    )

    changes.sort(key=lambda x: (x["club"], x["appointment_date"]))
    return {
        "source": f"wikipedia:{WIKI_2627_TITLE}",
        "cutoff_date": cutoff_date,
        "personnel_count": len(personnel),
        "personnel": personnel,
        "changes_before_cutoff": changes,
    }


def fetch_or_load_wiki_2627_managers(
    cache_path: Path | str = WIKI_2627_CACHE_PATH,
    cutoff_date: str = CUTOFF_TEST_DATE,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch and cache Wikipedia 2026-27 Premier League manager timeline (< cutoff_date)."""
    dst = Path(cache_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not force and dst.exists():
        with open(dst, "r", encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached.get("cutoff_date") == cutoff_date and cached.get("status") == "ok":
            return cached

    try:
        resp = requests.get(
            WIKI_API_URL,
            params={
                "action": "query",
                "titles": WIKI_2627_TITLE,
                "prop": "revisions",
                "rvprop": "content",
                "format": "json",
                "rvslots": "main",
            },
            headers={"User-Agent": "COMP0036-EPL-Research/1.0"},
            timeout=20.0,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        wikitext = ""
        for p in pages.values():
            revs = p.get("revisions", [])
            if revs:
                wikitext = revs[0]["slots"]["main"]["*"]
                break
        if not wikitext:
            raise ValueError("Empty Wikipedia revision content")
        parsed = _parse_wiki_2627_managers(wikitext, cutoff_date=cutoff_date)
        parsed["status"] = "ok"
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump(parsed, fh, indent=2, ensure_ascii=False)
        return parsed
    except Exception as exc:
        fallback = {
            "status": "fallback_carry_forward",
            "error": f"{type(exc).__name__}: {exc}",
            "cutoff_date": cutoff_date,
            "personnel_count": 0,
            "personnel": {},
            "changes_before_cutoff": [],
        }
        if not dst.exists():
            with open(dst, "w", encoding="utf-8") as fh:
                json.dump(fallback, fh, indent=2)
        return fallback


def load_tm_valuations_and_clubs(
    cache_dir: Path | str = TM_CACHE_DIR,
    download_if_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached Transfermarkt player valuations and clubs tables (zero odds)."""
    cache_path = Path(cache_dir)
    if download_if_missing and (
        not (cache_path / "player_valuations.csv.gz").exists()
        or not (cache_path / "clubs.csv.gz").exists()
    ):
        download_transfermarkt_data(cache_path)

    pv = pd.read_csv(
        cache_path / "player_valuations.csv.gz",
        usecols=["player_id", "date", "market_value_in_eur", "current_club_name", "current_club_id"],
    )
    clubs = pd.read_csv(
        cache_path / "clubs.csv.gz",
        usecols=["club_id", "name", "domestic_competition_id", "last_season"],
    )
    assert_no_odds_columns(pv, context="load_tm_valuations")
    assert_no_odds_columns(clubs, context="load_tm_clubs")
    return pv, clubs


def load_manager_games(
    cache_dir: Path | str = TM_CACHE_DIR,
    football_data_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
    include_2627_snapshot: bool = True,
    download_if_missing: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build unified chronological club-manager appearances table from Transfermarkt + 2026/27.

    Returns
    -------
    manager_games_df:
        DataFrame with columns ``['match_date', 'club', 'manager', 'competition_id', 'source']``
        sorted chronologically.
    meta:
        Audit metadata for 2026/27 manager integration.
    """
    cache_path = Path(cache_dir)
    if download_if_missing and (
        not (cache_path / "games.csv.gz").exists()
        or not (cache_path / "club_games.csv.gz").exists()
    ):
        download_transfermarkt_data(cache_path)

    games = pd.read_csv(
        cache_path / "games.csv.gz",
        usecols=[
            "game_id",
            "date",
            "competition_id",
            "home_club_id",
            "away_club_id",
            "home_club_name",
            "away_club_name",
        ],
    )
    cg = pd.read_csv(
        cache_path / "club_games.csv.gz",
        usecols=["game_id", "club_id", "own_manager_name"],
    )
    assert_no_odds_columns(games, context="load_manager_games:games")
    assert_no_odds_columns(cg, context="load_manager_games:club_games")

    merged = cg.merge(games, on="game_id", how="inner")
    raw_club = np.where(
        merged["club_id"] == merged["home_club_id"],
        merged["home_club_name"],
        merged["away_club_name"],
    )
    merged["club"] = pd.Series(raw_club, index=merged.index).map(map_tm_club_name)
    # Fallback via club_id map when home_club_name/away_club_name is null
    missing_club_mask = merged["club"].isna()
    if missing_club_mask.any():
        merged.loc[missing_club_mask, "club"] = merged.loc[missing_club_mask, "club_id"].map(
            TM_CLUB_ID_TO_CANON
        )

    merged = merged[merged["club"].notna() & merged["own_manager_name"].notna()].copy()
    merged["match_date"] = pd.to_datetime(merged["date"], errors="coerce")
    merged = merged.dropna(subset=["match_date"]).copy()
    merged["manager"] = merged["own_manager_name"].astype(str).str.strip()
    merged = merged[merged["manager"] != ""].copy()
    merged["source"] = "transfermarkt"

    base_df = merged[["match_date", "club", "manager", "competition_id", "source"]].copy()
    base_df = base_df.drop_duplicates(subset=["match_date", "club", "manager"], keep="first")

    meta: dict[str, Any] = {
        "tm_rows": int(len(base_df)),
        "tm_min_date": str(base_df["match_date"].min().date()) if len(base_df) else None,
        "tm_max_date": str(base_df["match_date"].max().date()) if len(base_df) else None,
        "snapshot_2627_mode": "disabled",
        "wiki_status": None,
        "e0_2627_club_rows_added": 0,
    }

    if include_2627_snapshot:
        cutoff_ts = pd.Timestamp(cutoff_date)
        wiki = fetch_or_load_wiki_2627_managers(
            cache_path=cache_path / "wiki_2627_managers.json",
            cutoff_date=cutoff_date,
        )
        meta["wiki_status"] = wiki.get("status")

        # Determine each club's latest Transfermarkt incumbent as of end of 2025/26
        tm_sorted = base_df.sort_values("match_date", kind="mergesort")
        tm_incumbent: dict[str, str] = (
            tm_sorted.groupby("club")["manager"].last().to_dict()
        )
        tm_max_ts = tm_sorted["match_date"].max()

        # Group Wikipedia managerial changes strictly before cutoff_date by club
        changes_by_club: dict[str, list[tuple[pd.Timestamp, str]]] = {}
        for ch in wiki.get("changes_before_cutoff", []):
            club = ch["club"]
            appt_ts = pd.Timestamp(ch["appointment_date"])
            if appt_ts < cutoff_ts:
                changes_by_club.setdefault(club, []).append((appt_ts, ch["incoming_manager"]))
        for club in changes_by_club:
            changes_by_club[club].sort(key=lambda x: x[0])

        wiki_personnel: dict[str, str] = wiki.get("personnel", {})

        def _active_manager_on(club: str, match_dt: pd.Timestamp) -> str | None:
            active = tm_incumbent.get(club)
            for appt_dt, incoming_mgr in changes_by_club.get(club, []):
                if appt_dt <= match_dt:
                    active = incoming_mgr
            if active is None:
                active = wiki_personnel.get(club)
            return active

        e0_2627_path = Path(football_data_dir) / "e0_2627.csv"
        extra_rows: list[dict[str, Any]] = []
        if e0_2627_path.exists():
            e0_2627 = pd.read_csv(e0_2627_path)
            assert_no_odds_columns(e0_2627, context="load_manager_games:e0_2627")
            if len(e0_2627) > 0:
                e0_2627["match_date"] = pd.to_datetime(e0_2627["match_date"])
                e0_2627 = e0_2627[
                    (e0_2627["match_date"] > tm_max_ts) & (e0_2627["match_date"] < cutoff_ts)
                ].copy()
                for row in e0_2627.itertuples(index=False):
                    dt = row.match_date
                    for raw_c in (row.HomeTeam, row.AwayTeam):
                        c = canonicalize_team(str(raw_c), strict=False)
                        if c in CANONICAL_TEAM_SET:
                            mgr = _active_manager_on(c, dt)
                            if mgr:
                                extra_rows.append(
                                    {
                                        "match_date": dt,
                                        "club": c,
                                        "manager": mgr,
                                        "competition_id": "GB1",
                                        "source": (
                                            "wiki_2627+e0_2627"
                                            if wiki.get("status") == "ok"
                                            else "tm_carry_forward+e0_2627"
                                        ),
                                    }
                                )

        # Also check if any Wikipedia appointment occurred strictly < cutoff_date AFTER
        # the club's last played 2026/27 match (so a newly appointed Dec manager is reflected)
        if extra_rows:
            extra_df = pd.DataFrame(extra_rows)
            last_game_by_club = extra_df.groupby("club")["match_date"].max().to_dict()
        else:
            extra_df = pd.DataFrame(columns=["match_date", "club", "manager", "competition_id", "source"])
            last_game_by_club = {}

        post_game_appts: list[dict[str, Any]] = []
        for club, ch_list in changes_by_club.items():
            last_dt = last_game_by_club.get(club, tm_max_ts)
            for appt_dt, incoming_mgr in ch_list:
                if appt_dt > last_dt and appt_dt < cutoff_ts:
                    post_game_appts.append(
                        {
                            "match_date": appt_dt,
                            "club": club,
                            "manager": incoming_mgr,
                            "competition_id": "APPT",
                            "source": "wiki_2627_appointment",
                        }
                    )

        if post_game_appts:
            extra_df = pd.concat([extra_df, pd.DataFrame(post_game_appts)], ignore_index=True)

        if len(extra_df) > 0:
            base_df = pd.concat([base_df, extra_df], ignore_index=True)
            meta["e0_2627_club_rows_added"] = int(len(extra_df))
            meta["snapshot_2627_mode"] = (
                "wiki_2627+e0_2627"
                if wiki.get("status") == "ok"
                else "tm_carry_forward+e0_2627"
            )
        else:
            meta["snapshot_2627_mode"] = "tm_carry_forward_only"

    base_df = base_df.sort_values(
        ["match_date", "club", "manager"], kind="mergesort"
    ).reset_index(drop=True)
    assert_no_odds_columns(base_df, context="load_manager_games:final")
    return base_df, meta


def _prepare_tm_valuations_table(
    tm_valuations_df: pd.DataFrame,
    clubs_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Normalize input valuations DataFrame in-memory into ['player_id', 'val_date', 'club', 'val_eur']."""
    assert_no_odds_columns(tm_valuations_df, context="build_tm_from_inputs:valuations")
    df = tm_valuations_df.copy()

    date_col = "date" if "date" in df.columns else "val_date"
    val_col = "market_value_in_eur" if "market_value_in_eur" in df.columns else "val_eur"

    if "club" in df.columns:
        df["club_canon"] = df["club"].map(map_tm_club_name)
    elif "current_club_name" in df.columns:
        # Verified historical club at valuation date (zero look-ahead)
        df["club_canon"] = df["current_club_name"].map(map_tm_club_name)
    elif "current_club_id" in df.columns:
        id_map: dict[int, str] = dict(TM_CLUB_ID_TO_CANON)
        if clubs_df is not None and {"club_id", "name"}.issubset(clubs_df.columns):
            for cid, cname in zip(clubs_df["club_id"], clubs_df["name"]):
                mapped = map_tm_club_name(cname)
                if mapped is not None:
                    id_map[int(cid)] = mapped
        df["club_canon"] = df["current_club_id"].map(id_map)
    else:
        raise ValueError(
            "tm_valuations_df must contain 'current_club_name', 'club', or 'current_club_id'."
        )

    df = df[df["club_canon"].notna()].copy()
    df["val_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["val_eur"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["val_date", "val_eur", "player_id"]).copy()
    df = df[df["val_eur"] >= 0.0].copy()
    df = df.sort_values(["val_date", "player_id"], kind="mergesort").reset_index(drop=True)
    return df[["player_id", "val_date", "club_canon", "val_eur"]]


def _aggregate_top25_window(
    pv_clean: pd.DataFrame,
    start_ts: pd.Timestamp,
    upper_excl_ts: pd.Timestamp,
    top_n: int = 25,
) -> dict[str, float]:
    """Compute top-N squad valuation (EUR millions) per club in [start_ts, upper_excl_ts)."""
    sub = pv_clean[(pv_clean["val_date"] >= start_ts) & (pv_clean["val_date"] < upper_excl_ts)]
    if len(sub) == 0:
        return {}
    # Each player's latest valuation inside the window (avoids double-counting transferred players)
    latest = sub.groupby("player_id", sort=False).last()
    # Sort descending by val_eur within club and sum top_n
    latest_sorted = latest.sort_values("val_eur", ascending=False, kind="mergesort")
    top_vals = latest_sorted.groupby("club_canon", sort=False)["val_eur"].head(top_n)
    sums = top_vals.groupby(latest_sorted.loc[top_vals.index, "club_canon"], sort=False).sum()
    return {str(club): float(val / 1e6) for club, val in sums.items()}


def build_tm_from_inputs(
    target_df: pd.DataFrame,
    tm_valuations_df: pd.DataFrame,
    clubs_df: pd.DataFrame | None = None,
    lead_days: int = LEAD_DAYS,
    top_n: int = 25,
    cold_start_fallback_eur_m: float = 50.0,
) -> pd.DataFrame:
    """Pure in-memory builder for strictly lagged pre-season Transfermarkt squad valuations (P_tm).

    For every target match at `match_date = t` in season `Y/(Y+1)`:
    - Uses ONLY player valuations with `val_date` in `[Y-1-07-01, Y-07-31]` AND
      strictly `< t - lead_days` (`cutoff_date`).
    - Takes each player's latest valuation inside that window and sums the top-25
      highest-valued players per club in EUR millions.
    - Imputes any missing club with the expanding bottom-quartile (25th percentile)
      EPL squad value computed strictly from prior seasons `< Y` (or deterministic
      `cold_start_fallback_eur_m` if no prior seasons exist).

    Returns DataFrame keyed on `match_id` with columns:
    `['match_id', 'tm_log_home', 'tm_log_away', 'tm_log_diff', 'tm_abs_log_diff']`.
    """
    assert_no_odds_columns(target_df, context="build_tm_from_inputs:target")
    pv_clean = _prepare_tm_valuations_table(tm_valuations_df, clubs_df=clubs_df)

    tgt = target_df[["match_id", "match_date", "HomeTeam", "AwayTeam"]].copy()
    tgt["match_date"] = pd.to_datetime(tgt["match_date"])
    if "Season" in target_df.columns:
        tgt["season_year"] = target_df["Season"].map(season_start_year).astype(int)
    else:
        tgt["season_year"] = [season_start_year(compute_season_label(ts)) for ts in tgt["match_date"]]

    tgt["home_canon"] = tgt["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    tgt["away_canon"] = tgt["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False))
    tgt["cutoff_date"] = tgt["match_date"] - pd.Timedelta(days=int(lead_days))

    # Effective exclusive upper bound per row: min(Y-08-01, cutoff_date)
    # Guarantees val_date <= Y-07-31 AND val_date < cutoff_date
    aug1_dates = pd.to_datetime(tgt["season_year"].astype(str) + "-08-01")
    tgt["eff_upper"] = np.minimum(aug1_dates, tgt["cutoff_date"])

    # Pre-compute full prior-season snapshots strictly for expanding bottom-quartile imputation
    min_y = int(tgt["season_year"].min())
    max_y = int(tgt["season_year"].max())
    prior_season_vals: dict[int, list[float]] = {}
    for y in range(min(min_y, 2004), max_y):
        start_ts = pd.Timestamp(f"{y - 1}-07-01")
        end_excl = pd.Timestamp(f"{y}-08-01")
        snap = _aggregate_top25_window(pv_clean, start_ts, end_excl, top_n=top_n)
        if snap:
            prior_season_vals[y] = list(snap.values())

    def _prior_q25(season_yr: int, cutoff_ts: pd.Timestamp) -> float:
        # Strictly seasons < season_yr whose window end (y-08-01) <= cutoff_ts
        vals: list[float] = []
        for y_prev, vlist in prior_season_vals.items():
            if y_prev < season_yr and pd.Timestamp(f"{y_prev}-08-01") <= cutoff_ts:
                vals.extend(vlist)
        if not vals:
            return float(cold_start_fallback_eur_m)
        return float(np.percentile(vals, 25))

    # Cache aggregated window by unique (season_year, eff_upper)
    window_cache: dict[tuple[int, pd.Timestamp], dict[str, float]] = {}
    unique_keys = tgt[["season_year", "eff_upper"]].drop_duplicates()
    for row in unique_keys.itertuples(index=False):
        y = int(row.season_year)
        eff_u = pd.Timestamp(row.eff_upper)
        start_ts = pd.Timestamp(f"{y - 1}-07-01")
        if eff_u <= start_ts:
            window_cache[(y, eff_u)] = {}
        else:
            window_cache[(y, eff_u)] = _aggregate_top25_window(
                pv_clean, start_ts, eff_u, top_n=top_n
            )

    n = len(tgt)
    val_home = np.empty(n, dtype=np.float64)
    val_away = np.empty(n, dtype=np.float64)
    q25_cache: dict[tuple[int, pd.Timestamp], float] = {}

    for i, row in enumerate(tgt.itertuples(index=False)):
        y = int(row.season_year)
        eff_u = pd.Timestamp(row.eff_upper)
        cut = pd.Timestamp(row.cutoff_date)
        snap = window_cache[(y, eff_u)]
        vh = snap.get(row.home_canon)
        va = snap.get(row.away_canon)
        if vh is None or va is None:
            qk = (y, cut)
            if qk not in q25_cache:
                q25_cache[qk] = _prior_q25(y, cut)
            imp = q25_cache[qk]
            if vh is None:
                vh = imp
            if va is None:
                va = imp
        val_home[i] = vh
        val_away[i] = va

    tm_log_home = np.log1p(val_home)
    tm_log_away = np.log1p(val_away)
    tm_log_diff = tm_log_home - tm_log_away
    tm_abs_log_diff = np.abs(tm_log_diff)

    out = pd.DataFrame(
        {
            "match_id": tgt["match_id"].to_numpy(dtype=np.int64),
            "tm_log_home": tm_log_home,
            "tm_log_away": tm_log_away,
            "tm_log_diff": tm_log_diff,
            "tm_abs_log_diff": tm_abs_log_diff,
        }
    )
    assert_no_odds_columns(out, context="build_tm_from_inputs:output")
    return out


def build_manager_from_inputs(
    target_df: pd.DataFrame,
    manager_games_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    default_mgr_days: float = 180.0,
    default_mgr_matches: float = 20.0,
) -> pd.DataFrame:
    """Pure in-memory builder for strictly lagged manager tenure features (P_mgr).

    For every target match at `match_date = t`:
    - Uses ONLY manager game records strictly `< t - lead_days` (`cutoff_date`),
      batched strictly by calendar date.
    - Tracks each club's active incumbent manager, contiguous uninterrupted spell
      start date, and match count strictly `< cutoff_date`.
    - Computes `mgr_days = (cutoff_date - spell_start_date).days`,
      `mgr_log_days = log1p(clip(mgr_days, 0, 730))`, `mgr_matches`, and
      `is_new_mgr_90d = (mgr_days <= 90)`.
    - Clubs with no prior manager record `< cutoff_date` (e.g. pre-2012/13) are
      imputed using the expanding median of active observed clubs strictly
      `< cutoff_date` (or deterministic `default_mgr_days` / `default_mgr_matches`
      before any manager record exists).

    Returns DataFrame keyed on `match_id` with columns:
    `['match_id', 'mgr_days_home', 'mgr_days_away', 'mgr_log_days_home',
      'mgr_log_days_away', 'mgr_log_days_diff', 'mgr_matches_home',
      'mgr_matches_away', 'is_new_mgr_90d_home', 'is_new_mgr_90d_away']`.
    """
    assert_no_odds_columns(target_df, context="build_manager_from_inputs:target")
    assert_no_odds_columns(manager_games_df, context="build_manager_from_inputs:manager_games")

    # Normalize manager_games_df columns
    mg = manager_games_df.copy()
    date_col = "match_date" if "match_date" in mg.columns else "date"
    club_col = "club" if "club" in mg.columns else "team"
    mgr_col = "manager" if "manager" in mg.columns else "own_manager_name"

    mg["ev_date"] = pd.to_datetime(mg[date_col], errors="coerce")
    mg["club_canon"] = mg[club_col].map(map_tm_club_name)
    mg["mgr_key"] = mg[mgr_col].map(normalize_manager_key)
    mg = mg[mg["ev_date"].notna() & mg["club_canon"].notna() & (mg["mgr_key"] != "")].copy()
    mg = mg.sort_values(["ev_date", "club_canon", "mgr_key"], kind="mergesort")
    mg = mg.drop_duplicates(subset=["ev_date", "club_canon", "mgr_key"], keep="first")

    # Identify whether row is a synthetic appointment event (0 matches) vs played game (1 match)
    if "competition_id" in mg.columns:
        mg["match_inc"] = np.where(mg["competition_id"].astype(str) == "APPT", 0, 1)
    else:
        mg["match_inc"] = 1

    # Group manager events by calendar date for strict calendar-date batching
    ev_dates = mg["ev_date"].to_numpy()
    ev_clubs = mg["club_canon"].to_numpy()
    ev_mgrs = mg["mgr_key"].to_numpy()
    ev_incs = mg["match_inc"].to_numpy(dtype=np.int64)
    n_ev = len(mg)

    # Prepare target rows sorted by cutoff_date (preserve original order via orig_pos)
    tgt = pd.DataFrame(
        {
            "orig_pos": np.arange(len(target_df), dtype=np.int64),
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "match_date": pd.to_datetime(target_df["match_date"]),
            "home_canon": target_df["HomeTeam"].map(lambda x: canonicalize_team(str(x), strict=False)),
            "away_canon": target_df["AwayTeam"].map(lambda x: canonicalize_team(str(x), strict=False)),
        }
    )
    tgt["cutoff_date"] = tgt["match_date"] - pd.Timedelta(days=int(lead_days))
    tgt_sorted = tgt.sort_values(["cutoff_date", "orig_pos"], kind="mergesort")

    n_tgt = len(tgt_sorted)
    mgr_days_h = np.empty(n_tgt, dtype=np.float64)
    mgr_days_a = np.empty(n_tgt, dtype=np.float64)
    mgr_matches_h = np.empty(n_tgt, dtype=np.float64)
    mgr_matches_a = np.empty(n_tgt, dtype=np.float64)

    # State per club: club -> [mgr_key, spell_start_ts, spell_matches]
    club_state: dict[str, list[Any]] = {}
    ptr = 0

    for row in tgt_sorted.itertuples(index=False):
        cutoff_ts = pd.Timestamp(row.cutoff_date)
        # Advance pointer strictly for ev_date < cutoff_ts, batched by calendar date
        while ptr < n_ev:
            cur_date = pd.Timestamp(ev_dates[ptr])
            if not (cur_date < cutoff_ts):
                break
            # Process entire calendar day cur_date as one batch
            batch_end = ptr + 1
            while batch_end < n_ev and pd.Timestamp(ev_dates[batch_end]) == cur_date:
                batch_end += 1
            for k in range(ptr, batch_end):
                c = str(ev_clubs[k])
                mkey = str(ev_mgrs[k])
                inc = int(ev_incs[k])
                st = club_state.get(c)
                if st is None or st[0] != mkey:
                    club_state[c] = [mkey, cur_date, inc]
                else:
                    st[2] += inc
            ptr = batch_end

        # Compute expanding fallback medians strictly from observed clubs < cutoff_ts
        def _lookup(club_name: str) -> tuple[float, float]:
            st = club_state.get(club_name)
            if st is not None:
                days_val = float(max(0, (cutoff_ts - st[1]).days))
                matches_val = float(st[2])
                return days_val, matches_val
            if club_state:
                obs_days = [max(0, (cutoff_ts - s[1]).days) for s in club_state.values()]
                obs_matches = [s[2] for s in club_state.values()]
                return float(np.median(obs_days)), float(np.median(obs_matches))
            return float(default_mgr_days), float(default_mgr_matches)

        dh, mh = _lookup(row.home_canon)
        da, ma = _lookup(row.away_canon)
        pos = int(row.orig_pos)
        mgr_days_h[pos] = dh
        mgr_days_a[pos] = da
        mgr_matches_h[pos] = mh
        mgr_matches_a[pos] = ma

    mgr_log_days_h = np.log1p(np.clip(mgr_days_h, 0.0, 730.0))
    mgr_log_days_a = np.log1p(np.clip(mgr_days_a, 0.0, 730.0))
    mgr_log_days_diff = mgr_log_days_h - mgr_log_days_a
    is_new_h = (mgr_days_h <= 90.0).astype(np.int64)
    is_new_a = (mgr_days_a <= 90.0).astype(np.int64)

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "mgr_days_home": mgr_days_h,
            "mgr_days_away": mgr_days_a,
            "mgr_log_days_home": mgr_log_days_h,
            "mgr_log_days_away": mgr_log_days_a,
            "mgr_log_days_diff": mgr_log_days_diff,
            "mgr_matches_home": mgr_matches_h,
            "mgr_matches_away": mgr_matches_a,
            "is_new_mgr_90d_home": is_new_h,
            "is_new_mgr_90d_away": is_new_a,
        }
    )
    assert_no_odds_columns(out, context="build_manager_from_inputs:output")
    return out


def build_snapshot_2627_audit(
    test_df: pd.DataFrame,
    pv_df: pd.DataFrame,
    clubs_df: pd.DataFrame,
    manager_games_df: pd.DataFrame,
    manager_meta: dict[str, Any],
    cutoff_date: str = CUTOFF_TEST_DATE,
    output_path: Path | str = SNAPSHOT_2627_AUDIT_PATH,
) -> dict[str, Any]:
    """Generate and persist 2026/27 squad valuation & manager snapshot audit JSON."""
    pv_clean = _prepare_tm_valuations_table(pv_df, clubs_df=clubs_df)
    start_2627 = pd.Timestamp("2025-07-01")
    end_2627_excl = min(pd.Timestamp("2026-08-01"), pd.Timestamp(cutoff_date))
    sub26 = pv_clean[
        (pv_clean["val_date"] >= start_2627) & (pv_clean["val_date"] < end_2627_excl)
    ]
    latest26 = sub26.groupby("player_id", sort=False).last()

    test_clubs = sorted(set(test_df["HomeTeam"]).union(set(test_df["AwayTeam"])))
    cutoff_ts = pd.Timestamp(cutoff_date)

    mg_pre = manager_games_df[
        pd.to_datetime(manager_games_df["match_date"]) < cutoff_ts
    ].sort_values("match_date", kind="mergesort")

    club_records: dict[str, Any] = {}
    for club in test_clubs:
        # Valuation stats
        csub = latest26[latest26["club_canon"] == club].sort_values("val_eur", ascending=False)
        n_players = int(len(csub))
        top25_eur_m = float(csub.head(25)["val_eur"].sum() / 1e6) if n_players else None

        # Manager stats strictly < cutoff_date
        msub = mg_pre[mg_pre["club"] == club]
        if len(msub) > 0:
            last_row = msub.iloc[-1]
            inc_mgr = str(last_row["manager"])
            inc_key = normalize_manager_key(inc_mgr)
            spell_start = pd.Timestamp(last_row["match_date"])
            spell_matches = 0
            for dt_val, mn_val, comp_val in zip(
                msub["match_date"].iloc[::-1],
                msub["manager"].iloc[::-1],
                msub["competition_id"].iloc[::-1],
            ):
                if normalize_manager_key(mn_val) == inc_key:
                    spell_start = pd.Timestamp(dt_val)
                    spell_matches += 0 if str(comp_val) == "APPT" else 1
                else:
                    break
            mgr_days = int(max(0, (cutoff_ts - spell_start).days))
            mgr_info = {
                "manager": inc_mgr,
                "spell_start_date": str(spell_start.date()),
                "last_observed_date": str(pd.Timestamp(last_row["match_date"]).date()),
                "mgr_days_at_cutoff": mgr_days,
                "mgr_matches_at_cutoff": int(spell_matches),
                "is_new_mgr_90d": int(mgr_days <= 90),
                "source": str(last_row["source"]),
            }
        else:
            mgr_info = {
                "manager": None,
                "spell_start_date": None,
                "last_observed_date": None,
                "mgr_days_at_cutoff": None,
                "mgr_matches_at_cutoff": None,
                "is_new_mgr_90d": None,
                "source": "missing",
            }

        club_records[club] = {
            "tm_players_valued_2526_window": n_players,
            "tm_top25_eur_m": round(top25_eur_m, 2) if top25_eur_m is not None else None,
            "manager_2627": mgr_info,
        }

    audit: dict[str, Any] = {
        "cutoff_date": cutoff_date,
        "tm_valuation_window_2627": [str(start_2627.date()), str((end_2627_excl - pd.Timedelta(days=1)).date())],
        "tm_max_valuation_date_in_cache": str(pv_clean["val_date"].max().date()) if len(pv_clean) else None,
        "tm_club_attribution_note": (
            "Verified empirically: player_valuations.csv.gz 'current_club_name' records true historical "
            "club at valuation date (zero look-ahead), whereas 'current_club_id' stores latest top-league club ID. "
            "All valuations are attributed strictly via 'current_club_name' -> TM_TO_CANON."
        ),
        "tm_clubs_covered_2627": int(sum(1 for r in club_records.values() if r["tm_players_valued_2526_window"] > 0)),
        "tm_total_clubs_2627": len(test_clubs),
        "manager_meta": manager_meta,
        "manager_clubs_covered_2627": int(sum(1 for r in club_records.values() if r["manager_2627"]["manager"] is not None)),
        "clubs": club_records,
    }

    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)
    return audit


def build_squad_and_manager_features(
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
    cache_dir: Path | str = TM_CACHE_DIR,
    football_data_dir: Path | str = FOOTBALL_DATA_CACHE_DIR,
    cutoff_date: str = CUTOFF_TEST_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper: load cached TM/manager inputs and build both P_tm and P_mgr."""
    pv_df, clubs_df = load_tm_valuations_and_clubs(cache_dir=cache_dir)
    mg_df, _ = load_manager_games(
        cache_dir=cache_dir,
        football_data_dir=football_data_dir,
        cutoff_date=cutoff_date,
    )
    tm_feats = build_tm_from_inputs(target_df, pv_df, clubs_df=clubs_df, lead_days=lead_days)
    mgr_feats = build_manager_from_inputs(target_df, mg_df, lead_days=lead_days)
    return tm_feats, mgr_feats


if __name__ == "__main__":
    download_transfermarkt_data()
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

    pv_df, clubs_df = load_tm_valuations_and_clubs()
    mg_df, mg_meta = load_manager_games()

    tm_feats = build_tm_from_inputs(all_targets, pv_df, clubs_df=clubs_df, lead_days=LEAD_DAYS)
    mgr_feats = build_manager_from_inputs(all_targets, mg_df, lead_days=LEAD_DAYS)
    audit = build_snapshot_2627_audit(test_df, pv_df, clubs_df, mg_df, mg_meta)

    print(f"P_tm shape: {tm_feats.shape}, nulls: {int(tm_feats.isna().sum().sum())}")
    print(f"  cols: {list(tm_feats.columns)}")
    print(f"P_mgr shape: {mgr_feats.shape}, nulls: {int(mgr_feats.isna().sum().sum())}")
    print(f"  cols: {list(mgr_feats.columns)}")
    print(f"26/27 snapshot audit saved to {SNAPSHOT_2627_AUDIT_PATH}")
    print(
        f"  TM 26/27 clubs covered: {audit['tm_clubs_covered_2627']}/{audit['tm_total_clubs_2627']}, "
        f"Mgr mode: {audit['manager_meta']['snapshot_2627_mode']}, "
        f"Mgr clubs covered: {audit['manager_clubs_covered_2627']}/{audit['tm_total_clubs_2627']}"
    )
    print("\nTest rows (match_id -1..-10) P_tm + P_mgr preview:")
    test_preview = test_df[["match_id", "HomeTeam", "AwayTeam"]].merge(
        tm_feats, on="match_id"
    ).merge(mgr_feats[["match_id", "mgr_days_home", "mgr_days_away", "is_new_mgr_90d_home", "is_new_mgr_90d_away"]], on="match_id")
    print(test_preview.to_string(index=False))
