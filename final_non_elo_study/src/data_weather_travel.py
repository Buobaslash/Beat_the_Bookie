"""Stadium eras, NASA POWER daily weather, FAO-56 ET0, OSRM travel matrix, and pure feature builders."""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    CANONICAL_TEAMS,
    CANONICAL_TEAM_SET,
    LEAD_DAYS,
    assert_no_odds_columns,
    canonicalize_team,
)

STADIUM_METADATA_PATH: Path = CACHE_DIR / "stadium_metadata.csv"
WEATHER_DAILY_PATH: Path = CACHE_DIR / "stadium_weather_daily.csv"
TRAVEL_MATRIX_PATH: Path = CACHE_DIR / "travel_matrix.csv"

NASA_POWER_URL: str = "https://power.larc.nasa.gov/api/temporal/daily/point"
NASA_POWER_PARAMS: str = (
    "PRECTOTCORR,T2M_MIN,T2M_MAX,WS10M_MAX,RH2M,ALLSKY_SFC_SW_DWN,WS2M"
)
OSRM_TABLE_URL: str = "http://router.project-osrm.org/table/v1/driving"

WEATHER_FEATURE_COLS: tuple[str, ...] = (
    "clim_rain_72h",
    "clim_wind_max_t",
    "clim_frost_risk",
    "clim_heavy_pitch_prob",
    "wet_resil_home",
    "wet_resil_away",
    "wet_resil_diff",
)

TRAVEL_FEATURE_COLS: tuple[str, ...] = (
    "travel_dist_km",
    "log_travel_dist",
    "travel_duration_hrs",
    "long_haul_flag",
    "local_derby_flag",
    "away_cum_travel_14d",
)

# Neutral UK seasonal climatology fallbacks used only when zero prior years exist (e.g. year 2000)
_DEFAULT_CLIM: dict[str, float] = {
    "clim_rain_72h": 6.0,
    "clim_wind_max_t": 25.0,
    "clim_frost_risk": 0.05,
    "clim_heavy_pitch_prob": 0.10,
}

# Curated stadium era table covering all 46 canonical EPL clubs, historical moves,
# and major capacity expansions across 2000/01..2026/27+.
# Tuple schema: (club, stadium_name, start_date, end_date, lat, lon, capacity)
STADIUM_ERAS: tuple[tuple[str, str, str, str, float, float, int], ...] = (
    # Arsenal
    ("Arsenal", "Highbury", "2000-01-01", "2006-06-30", 51.5577, -0.1029, 38419),
    ("Arsenal", "Emirates Stadium", "2006-07-01", "2019-06-30", 51.5549, -0.1084, 60355),
    ("Arsenal", "Emirates Stadium", "2019-07-01", "2099-12-31", 51.5549, -0.1084, 60704),
    # Aston Villa
    ("Aston Villa", "Villa Park", "2000-01-01", "2001-06-30", 52.5092, -1.8848, 39399),
    ("Aston Villa", "Villa Park", "2001-07-01", "2099-12-31", 52.5092, -1.8848, 42657),
    # Birmingham
    ("Birmingham", "St Andrew's", "2000-01-01", "2099-12-31", 52.4757, -1.8682, 30016),
    # Blackburn
    ("Blackburn", "Ewood Park", "2000-01-01", "2099-12-31", 53.7286, -2.4892, 31367),
    # Blackpool
    ("Blackpool", "Bloomfield Road", "2000-01-01", "2099-12-31", 53.8047, -3.0481, 16220),
    # Bolton
    ("Bolton", "Reebok Stadium", "2000-01-01", "2099-12-31", 53.5806, -2.5356, 28723),
    # Bournemouth
    ("Bournemouth", "Vitality Stadium", "2000-01-01", "2099-12-31", 50.7352, -1.8383, 11307),
    # Bradford
    ("Bradford", "Valley Parade", "2000-01-01", "2099-12-31", 53.8042, -1.7590, 25136),
    # Brentford
    ("Brentford", "Griffin Park", "2000-01-01", "2020-07-31", 51.4882, -0.3026, 12763),
    ("Brentford", "Gtech Community Stadium", "2020-08-01", "2099-12-31", 51.4907, -0.2886, 17250),
    # Brighton
    ("Brighton", "Withdean Stadium", "2000-01-01", "2011-06-30", 50.8544, -0.1530, 8850),
    ("Brighton", "Amex Stadium", "2011-07-01", "2020-06-30", 50.8616, -0.0837, 30750),
    ("Brighton", "Amex Stadium", "2020-07-01", "2099-12-31", 50.8616, -0.0837, 31876),
    # Burnley
    ("Burnley", "Turf Moor", "2000-01-01", "2099-12-31", 53.7890, -2.2302, 21944),
    # Cardiff
    ("Cardiff", "Ninian Park", "2000-01-01", "2009-06-30", 51.4748, -3.2000, 21508),
    ("Cardiff", "Cardiff City Stadium", "2009-07-01", "2014-06-30", 51.4728, -3.2031, 27978),
    ("Cardiff", "Cardiff City Stadium", "2014-07-01", "2099-12-31", 51.4728, -3.2031, 33280),
    # Charlton
    ("Charlton", "The Valley", "2000-01-01", "2001-12-31", 51.4864, 0.0365, 20043),
    ("Charlton", "The Valley", "2002-01-01", "2099-12-31", 51.4864, 0.0365, 27111),
    # Chelsea
    ("Chelsea", "Stamford Bridge", "2000-01-01", "2001-06-30", 51.4817, -0.1910, 35000),
    ("Chelsea", "Stamford Bridge", "2001-07-01", "2019-06-30", 51.4817, -0.1910, 41837),
    ("Chelsea", "Stamford Bridge", "2019-07-01", "2099-12-31", 51.4817, -0.1910, 40343),
    # Coventry
    ("Coventry", "Highfield Road", "2000-01-01", "2005-06-30", 52.4119, -1.4910, 23489),
    ("Coventry", "Coventry Building Society Arena", "2005-07-01", "2099-12-31", 52.4481, -1.4956, 32609),
    # Crystal Palace
    ("Crystal Palace", "Selhurst Park", "2000-01-01", "2099-12-31", 51.3983, -0.0855, 25486),
    # Derby
    ("Derby", "Pride Park Stadium", "2000-01-01", "2099-12-31", 52.9150, -1.4472, 33597),
    # Everton
    ("Everton", "Goodison Park", "2000-01-01", "2025-06-30", 53.4388, -2.9663, 39572),
    ("Everton", "Hill Dickinson Stadium", "2025-07-01", "2099-12-31", 53.4281, -3.0014, 52769),
    # Fulham
    ("Fulham", "Craven Cottage", "2000-01-01", "2002-06-30", 51.4749, -0.2217, 21159),
    ("Fulham", "Loftus Road", "2002-07-01", "2004-06-30", 51.5093, -0.2321, 19148),
    ("Fulham", "Craven Cottage", "2004-07-01", "2019-06-30", 51.4749, -0.2217, 25700),
    ("Fulham", "Craven Cottage", "2019-07-01", "2022-06-30", 51.4749, -0.2217, 19359),
    ("Fulham", "Craven Cottage", "2022-07-01", "2024-06-30", 51.4749, -0.2217, 24500),
    ("Fulham", "Craven Cottage", "2024-07-01", "2099-12-31", 51.4749, -0.2217, 28500),
    # Huddersfield
    ("Huddersfield", "John Smith's Stadium", "2000-01-01", "2099-12-31", 53.6543, -1.7682, 24500),
    # Hull
    ("Hull", "Boothferry Park", "2000-01-01", "2002-12-17", 53.7433, -0.3886, 15160),
    ("Hull", "MKM Stadium", "2002-12-18", "2099-12-31", 53.7462, -0.3678, 25586),
    # Ipswich
    ("Ipswich", "Portman Road", "2000-01-01", "2002-06-30", 52.0545, 1.1448, 25400),
    ("Ipswich", "Portman Road", "2002-07-01", "2099-12-31", 52.0545, 1.1448, 30056),
    # Leeds
    ("Leeds", "Elland Road", "2000-01-01", "2017-06-30", 53.7778, -1.5722, 40242),
    ("Leeds", "Elland Road", "2017-07-01", "2099-12-31", 53.7778, -1.5722, 37645),
    # Leicester
    ("Leicester", "Filbert Street", "2000-01-01", "2002-06-30", 52.6231, -1.1408, 22000),
    ("Leicester", "King Power Stadium", "2002-07-01", "2099-12-31", 52.6204, -1.1422, 32261),
    # Liverpool
    ("Liverpool", "Anfield", "2000-01-01", "2016-06-30", 53.4308, -2.9608, 45276),
    ("Liverpool", "Anfield", "2016-07-01", "2023-12-14", 53.4308, -2.9608, 54074),
    ("Liverpool", "Anfield", "2023-12-15", "2099-12-31", 53.4308, -2.9608, 61276),
    # Luton
    ("Luton", "Kenilworth Road", "2000-01-01", "2099-12-31", 51.8842, -0.4316, 12056),
    # Man City
    ("Man City", "Maine Road", "2000-01-01", "2003-06-30", 53.4510, -2.2351, 35150),
    ("Man City", "Etihad Stadium", "2003-07-01", "2015-06-30", 53.4831, -2.2004, 47405),
    ("Man City", "Etihad Stadium", "2015-07-01", "2025-12-31", 53.4831, -2.2004, 55097),
    ("Man City", "Etihad Stadium", "2026-01-01", "2099-12-31", 53.4831, -2.2004, 61470),
    # Man United
    ("Man United", "Old Trafford", "2000-01-01", "2006-06-30", 53.4631, -2.2913, 68217),
    ("Man United", "Old Trafford", "2006-07-01", "2019-06-30", 53.4631, -2.2913, 75653),
    ("Man United", "Old Trafford", "2019-07-01", "2099-12-31", 53.4631, -2.2913, 74310),
    # Middlesbrough
    ("Middlesbrough", "Riverside Stadium", "2000-01-01", "2099-12-31", 54.5783, -1.2169, 34742),
    # Newcastle
    ("Newcastle", "St James' Park", "2000-01-01", "2099-12-31", 54.9756, -1.6217, 52305),
    # Norwich
    ("Norwich", "Carrow Road", "2000-01-01", "2004-01-31", 52.6221, 1.3091, 21300),
    ("Norwich", "Carrow Road", "2004-02-01", "2099-12-31", 52.6221, 1.3091, 27244),
    # Nott'm Forest
    ("Nott'm Forest", "City Ground", "2000-01-01", "2099-12-31", 52.9400, -1.1328, 30404),
    # Portsmouth
    ("Portsmouth", "Fratton Park", "2000-01-01", "2099-12-31", 50.7964, -1.0639, 20688),
    # QPR
    ("QPR", "Loftus Road", "2000-01-01", "2099-12-31", 51.5093, -0.2321, 18439),
    # Reading
    ("Reading", "Madejski Stadium", "2000-01-01", "2099-12-31", 51.4222, -0.9828, 24161),
    # Sheffield United
    ("Sheffield United", "Bramall Lane", "2000-01-01", "2099-12-31", 53.3703, -1.4709, 32050),
    # Southampton
    ("Southampton", "The Dell", "2000-01-01", "2001-06-30", 50.9144, -1.4130, 15248),
    ("Southampton", "St Mary's Stadium", "2001-07-01", "2099-12-31", 50.9058, -1.3910, 32384),
    # Stoke
    ("Stoke", "bet365 Stadium", "2000-01-01", "2017-06-30", 52.9884, -2.1755, 27902),
    ("Stoke", "bet365 Stadium", "2017-07-01", "2099-12-31", 52.9884, -2.1755, 30089),
    # Sunderland
    ("Sunderland", "Stadium of Light", "2000-01-01", "2099-12-31", 54.9144, -1.3883, 48707),
    # Swansea
    ("Swansea", "Vetch Field", "2000-01-01", "2005-06-30", 51.6152, -3.9539, 11475),
    ("Swansea", "Swansea.com Stadium", "2005-07-01", "2099-12-31", 51.6428, -3.9347, 21088),
    # Tottenham
    ("Tottenham", "White Hart Lane", "2000-01-01", "2016-06-30", 51.6033, -0.0658, 36284),
    ("Tottenham", "White Hart Lane", "2016-07-01", "2017-06-30", 51.6033, -0.0658, 31826),
    ("Tottenham", "Wembley Stadium", "2017-07-01", "2019-03-31", 51.5560, -0.2795, 90000),
    ("Tottenham", "Tottenham Hotspur Stadium", "2019-04-01", "2099-12-31", 51.6043, -0.0664, 62850),
    # Watford
    ("Watford", "Vicarage Road", "2000-01-01", "2014-12-31", 51.6499, -0.4015, 19920),
    ("Watford", "Vicarage Road", "2015-01-01", "2099-12-31", 51.6499, -0.4015, 22200),
    # West Brom
    ("West Brom", "The Hawthorns", "2000-01-01", "2099-12-31", 52.5090, -1.9639, 26850),
    # West Ham
    ("West Ham", "Boleyn Ground", "2000-01-01", "2016-06-30", 51.5319, 0.0394, 35016),
    ("West Ham", "London Stadium", "2016-07-01", "2018-12-31", 51.5387, -0.0166, 57000),
    ("West Ham", "London Stadium", "2019-01-01", "2022-06-30", 51.5387, -0.0166, 60000),
    ("West Ham", "London Stadium", "2022-07-01", "2099-12-31", 51.5387, -0.0166, 62500),
    # Wigan
    ("Wigan", "DW Stadium", "2000-01-01", "2099-12-31", 53.5477, -2.6540, 25138),
    # Wolves
    ("Wolves", "Molineux Stadium", "2000-01-01", "2012-06-30", 52.5903, -2.1304, 28525),
    ("Wolves", "Molineux Stadium", "2012-07-01", "2099-12-31", 52.5903, -2.1304, 31750),
)


def _dates_to_epoch_days(series: pd.Series) -> np.ndarray:
    """Convert datetime-like Series to int64 days since 1970-01-01 (Pandas 3.0 safe)."""
    dt = pd.to_datetime(series)
    return (dt - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)


def make_location_id(lat: float, lon: float) -> str:
    """Deterministic coordinate key rounded to 0.05 deg (~5 km, well inside NASA POWER 0.5 deg grid)."""
    lat_r = round(float(lat) * 20.0) / 20.0
    lon_r = round(float(lon) * 20.0) / 20.0
    return f"{lat_r:.2f}_{lon_r:.2f}"


def build_stadium_metadata(
    cache_path: Path | str = STADIUM_METADATA_PATH,
    save: bool = True,
) -> pd.DataFrame:
    """Construct curated stadium era table for all 46 canonical EPL clubs."""
    df = pd.DataFrame(
        STADIUM_ERAS,
        columns=["club", "stadium_name", "start_date", "end_date", "lat", "lon", "capacity"],
    )
    df["club"] = df["club"].map(lambda x: canonicalize_team(str(x), strict=True))
    df["start_date"] = pd.to_datetime(df["start_date"]).dt.strftime("%Y-%m-%d")
    df["end_date"] = pd.to_datetime(df["end_date"]).dt.strftime("%Y-%m-%d")
    df["lat"] = df["lat"].astype(np.float64)
    df["lon"] = df["lon"].astype(np.float64)
    df["capacity"] = df["capacity"].astype(np.int64)
    df["location_id"] = [make_location_id(la, lo) for la, lo in zip(df["lat"], df["lon"])]

    covered = set(df["club"].unique())
    if covered != CANONICAL_TEAM_SET:
        missing = sorted(CANONICAL_TEAM_SET - covered)
        raise AssertionError(f"STADIUM_ERAS missing canonical clubs: {missing}")

    assert_no_odds_columns(df, context="build_stadium_metadata")
    if save:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df


def load_stadium_metadata(cache_path: Path | str = STADIUM_METADATA_PATH) -> pd.DataFrame:
    """Load cached stadium metadata or build it if missing."""
    path = Path(cache_path)
    if path.exists():
        df = pd.read_csv(path)
        assert_no_odds_columns(df, context="load_stadium_metadata")
        if "location_id" not in df.columns:
            df["location_id"] = [make_location_id(la, lo) for la, lo in zip(df["lat"], df["lon"])]
        return df
    return build_stadium_metadata(cache_path=path, save=True)


def resolve_stadium_for_matches(
    matches_df: pd.DataFrame,
    stadium_df: pd.DataFrame,
) -> pd.DataFrame:
    """Map each match's (HomeTeam, match_date) to (stadium_name, lat, lon, capacity, location_id).

    Returns a DataFrame aligned 1:1 with ``matches_df`` index.
    """
    st = stadium_df.copy()
    if "location_id" not in st.columns:
        st["location_id"] = [make_location_id(la, lo) for la, lo in zip(st["lat"], st["lon"])]
    st["club"] = st["club"].map(lambda x: canonicalize_team(str(x), strict=False))
    st_start = _dates_to_epoch_days(st["start_date"])
    st_end = _dates_to_epoch_days(st["end_date"])

    # Pre-group eras per club for fast O(1) lookup
    club_eras: dict[str, list[tuple[int, int, str, float, float, int, str]]] = {}
    for club, name, s_d, e_d, lat, lon, cap, loc_id in zip(
        st["club"].to_numpy(),
        st["stadium_name"].to_numpy(),
        st_start,
        st_end,
        st["lat"].to_numpy(dtype=np.float64),
        st["lon"].to_numpy(dtype=np.float64),
        st["capacity"].to_numpy(dtype=np.int64),
        st["location_id"].to_numpy(),
    ):
        club_eras.setdefault(str(club), []).append(
            (int(s_d), int(e_d), str(name), float(lat), float(lon), int(cap), str(loc_id))
        )

    for eras in club_eras.values():
        eras.sort(key=lambda x: x[0])

    match_days = _dates_to_epoch_days(matches_df["match_date"])
    home_teams = [canonicalize_team(str(t), strict=False) for t in matches_df["HomeTeam"].to_numpy()]

    n = len(matches_df)
    out_name = np.empty(n, dtype=object)
    out_lat = np.empty(n, dtype=np.float64)
    out_lon = np.empty(n, dtype=np.float64)
    out_cap = np.empty(n, dtype=np.int64)
    out_loc = np.empty(n, dtype=object)

    for i in range(n):
        club = home_teams[i]
        d = int(match_days[i])
        eras = club_eras.get(club)
        if not eras:
            raise KeyError(f"Club {club!r} not found in stadium_df")
        chosen = None
        for era in eras:
            if era[0] <= d <= era[1]:
                chosen = era
                break
        if chosen is None:
            # Fallback to nearest era (earliest if before start, latest if after end)
            chosen = eras[0] if d < eras[0][0] else eras[-1]
        out_name[i] = chosen[2]
        out_lat[i] = chosen[3]
        out_lon[i] = chosen[4]
        out_cap[i] = chosen[5]
        out_loc[i] = chosen[6]

    return pd.DataFrame(
        {
            "stadium_name": out_name,
            "lat": out_lat,
            "lon": out_lon,
            "capacity": out_cap,
            "location_id": out_loc,
        },
        index=matches_df.index,
    )


def compute_fao56_et0(
    t_min: np.ndarray,
    t_max: np.ndarray,
    rh_mean: np.ndarray,
    rs_mj: np.ndarray,
    ws2m: np.ndarray,
    lat_deg: np.ndarray | float,
    doy: np.ndarray,
) -> np.ndarray:
    """Compute FAO-56 Penman-Monteith daily reference evapotranspiration ET0 (mm/day)."""
    t_min = np.asarray(t_min, dtype=np.float64)
    t_max = np.asarray(t_max, dtype=np.float64)
    rh_mean = np.clip(np.asarray(rh_mean, dtype=np.float64), 1.0, 100.0)
    rs = np.maximum(np.asarray(rs_mj, dtype=np.float64), 0.0)
    u2 = np.maximum(np.asarray(ws2m, dtype=np.float64), 0.5)
    phi = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    j = np.asarray(doy, dtype=np.float64)

    t_mean = 0.5 * (t_max + t_min)

    # Saturation vapour pressure (kPa)
    e0_tmax = 0.6108 * np.exp((17.27 * t_max) / (t_max + 237.3))
    e0_tmin = 0.6108 * np.exp((17.27 * t_min) / (t_min + 237.3))
    e0_tmean = 0.6108 * np.exp((17.27 * t_mean) / (t_mean + 237.3))
    es = 0.5 * (e0_tmax + e0_tmin)
    ea = np.clip(es * (rh_mean / 100.0), 0.0, es)

    # Slope of saturation vapour pressure curve (kPa/C)
    delta = (4098.0 * e0_tmean) / np.square(t_mean + 237.3)
    # Psychrometric constant near sea level (101.3 kPa)
    gamma = 0.0665

    # Extraterrestrial radiation Ra (MJ m^-2 day^-1), FAO-56 Eq. 21-25
    dr = 1.0 + 0.033 * np.cos((2.0 * np.pi / 365.0) * j)
    sol_dec = 0.409 * np.sin((2.0 * np.pi / 365.0) * j - 1.39)
    ws_arg = np.clip(-np.tan(phi) * np.tan(sol_dec), -1.0, 1.0)
    omega_s = np.arccos(ws_arg)
    g_sc = 0.0820
    ra = (
        (24.0 * 60.0 / np.pi)
        * g_sc
        * dr
        * (
            omega_s * np.sin(phi) * np.sin(sol_dec)
            + np.cos(phi) * np.cos(sol_dec) * np.sin(omega_s)
        )
    )
    ra = np.maximum(ra, 0.1)
    rso = 0.75 * ra

    # Net shortwave and longwave radiation (MJ m^-2 day^-1)
    rns = (1.0 - 0.23) * rs
    rs_ratio = np.clip(rs / rso, 0.3, 1.0)
    sigma = 4.903e-9
    tmax_k4 = np.power(t_max + 273.16, 4.0)
    tmin_k4 = np.power(t_min + 273.16, 4.0)
    rnl = (
        sigma
        * (0.5 * (tmax_k4 + tmin_k4))
        * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0)))
        * (1.35 * rs_ratio - 0.35)
    )
    rn = rns - rnl

    num = 0.408 * delta * rn + gamma * (900.0 / (t_mean + 273.0)) * u2 * (es - ea)
    den = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.where(np.isfinite(num) & np.isfinite(den) & (den > 0.0), num / den, np.nan)
    return np.maximum(et0, 0.0)


def _fetch_nasa_power_point(
    loc_id: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    max_retries: int = 3,
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Fetch NASA POWER daily reanalysis for a single (lat, lon) coordinate."""
    params = {
        "parameters": NASA_POWER_PARAMS,
        "community": "AG",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": start_date,
        "end": end_date,
        "format": "JSON",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                NASA_POWER_URL,
                params=params,
                headers={"User-Agent": "COMP0036-EPL-Research/1.0"},
                timeout=timeout,
            )
            if resp.status_code == 200:
                payload = resp.json()["properties"]["parameter"]
                dates = sorted(payload["PRECTOTCORR"].keys())
                df = pd.DataFrame(
                    {
                        "location_id": loc_id,
                        "date": pd.to_datetime(dates, format="%Y%m%d"),
                        "lat": float(lat),
                        "lon": float(lon),
                        "rain_mm": [payload["PRECTOTCORR"].get(d, -999.0) for d in dates],
                        "t2m_min": [payload["T2M_MIN"].get(d, -999.0) for d in dates],
                        "t2m_max": [payload["T2M_MAX"].get(d, -999.0) for d in dates],
                        "ws10m_max_ms": [payload["WS10M_MAX"].get(d, -999.0) for d in dates],
                        "rh2m": [payload["RH2M"].get(d, -999.0) for d in dates],
                        "rad_mj": [payload["ALLSKY_SFC_SW_DWN"].get(d, -999.0) for d in dates],
                        "ws2m_ms": [payload["WS2M"].get(d, -999.0) for d in dates],
                    }
                )
                num_cols = [
                    "rain_mm",
                    "t2m_min",
                    "t2m_max",
                    "ws10m_max_ms",
                    "rh2m",
                    "rad_mj",
                    "ws2m_ms",
                ]
                for c in num_cols:
                    vals = pd.to_numeric(df[c], errors="coerce")
                    df[c] = vals.where(vals > -900.0, np.nan)

                # Drop trailing post-lag rows where core meteorology is missing
                core_valid = df[["rain_mm", "t2m_min", "t2m_max", "ws10m_max_ms"]].notna().all(axis=1)
                if core_valid.any():
                    last_valid_idx = df.index[core_valid][-1]
                    df = df.loc[:last_valid_idx].copy()

                # Strictly causal forward-fill for any rare internal -999 gaps
                for c in num_cols:
                    df[c] = df[c].ffill()

                df["wind_max_kmh"] = df["ws10m_max_ms"] * 3.6
                doy = df["date"].dt.dayofyear.to_numpy(dtype=np.float64)
                df["et0_mm"] = compute_fao56_et0(
                    df["t2m_min"].to_numpy(),
                    df["t2m_max"].to_numpy(),
                    df["rh2m"].fillna(80.0).to_numpy(),
                    df["rad_mj"].fillna(8.0).to_numpy(),
                    df["ws2m_ms"].fillna(3.0).to_numpy(),
                    float(lat),
                    doy,
                )
                df["date"] = df["date"].dt.strftime("%Y-%m-%d")
                keep = [
                    "location_id",
                    "date",
                    "rain_mm",
                    "t2m_min",
                    "t2m_max",
                    "wind_max_kmh",
                    "rh2m",
                    "rad_mj",
                    "ws2m_ms",
                    "et0_mm",
                ]
                return df[keep]
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        except Exception as exc:
            last_err = exc
        time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"NASA POWER fetch failed for {loc_id} ({lat}, {lon}): {last_err}")


def download_weather_data(
    stadium_df: pd.DataFrame | None = None,
    cache_path: Path | str = WEATHER_DAILY_PATH,
    start_date: str = "20000815",
    end_date: str = "20261213",
    force: bool = False,
    max_workers: int = 5,
) -> pd.DataFrame:
    """Download and cache NASA POWER daily weather for all unique stadium locations."""
    out = Path(cache_path)
    gz_out = Path(f"{out}.gz")
    if out.exists() and not force:
        df = pd.read_csv(out)
        assert_no_odds_columns(df, context="download_weather_data:cached")
        return df
    elif gz_out.exists() and not force:
        df = pd.read_csv(gz_out)
        assert_no_odds_columns(df, context="download_weather_data:cached_gz")
        return df

    if stadium_df is None:
        stadium_df = load_stadium_metadata()

    st = stadium_df.copy()
    if "location_id" not in st.columns:
        st["location_id"] = [make_location_id(la, lo) for la, lo in zip(st["lat"], st["lon"])]

    # Deduplicate to unique location_ids (mean lat/lon within each ~5 km cluster)
    unique_locs = (
        st.groupby("location_id", as_index=False)[["lat", "lon"]]
        .mean()
        .sort_values("location_id")
        .reset_index(drop=True)
    )

    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _fetch_nasa_power_point,
                str(loc_id),
                float(lat),
                float(lon),
                start_date,
                end_date,
            ): str(loc_id)
            for loc_id, lat, lon in zip(
                unique_locs["location_id"], unique_locs["lat"], unique_locs["lon"]
            )
        }
        for fut in as_completed(futures):
            frames.append(fut.result())

    weather_df = pd.concat(frames, ignore_index=True)
    weather_df = weather_df.sort_values(["location_id", "date"], kind="mergesort").reset_index(drop=True)
    assert_no_odds_columns(weather_df, context="download_weather_data:save")
    out.parent.mkdir(parents=True, exist_ok=True)
    weather_df.to_csv(out, index=False)
    return weather_df


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle Haversine distance in kilometers."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def download_travel_matrix(
    stadium_df: pd.DataFrame | None = None,
    cache_path: Path | str = TRAVEL_MATRIX_PATH,
    force: bool = False,
) -> pd.DataFrame:
    """Build 46x45 directed club travel matrix via OSRM Table API with Haversine fallback."""
    out = Path(cache_path)
    if out.exists() and not force:
        df = pd.read_csv(out)
        assert_no_odds_columns(df, context="download_travel_matrix:cached")
        return df

    if stadium_df is None:
        stadium_df = load_stadium_metadata()

    # Use each club's primary/current (latest) stadium coordinates
    st = stadium_df.sort_values(["club", "start_date"]).groupby("club", as_index=False).last()
    st = st[st["club"].isin(CANONICAL_TEAM_SET)].sort_values("club").reset_index(drop=True)
    if len(st) != len(CANONICAL_TEAMS):
        raise AssertionError(f"Expected 46 clubs for travel matrix, found {len(st)}")

    clubs = st["club"].tolist()
    lats = st["lat"].to_numpy(dtype=np.float64)
    lons = st["lon"].to_numpy(dtype=np.float64)

    distances_m: list[list[float | None]] | None = None
    durations_s: list[list[float | None]] | None = None
    source_tag = "osrm"

    coords_str = ";".join(f"{lon:.5f},{lat:.5f}" for lat, lon in zip(lats, lons))
    url = f"{OSRM_TABLE_URL}/{coords_str}?annotations=distance,duration"
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "COMP0036-EPL-Research/1.0"},
            timeout=45.0,
        )
        if resp.status_code == 200:
            j = resp.json()
            if j.get("code") == "Ok" and "distances" in j and "durations" in j:
                distances_m = j["distances"]
                durations_s = j["durations"]
            else:
                source_tag = "haversine_fallback"
        else:
            source_tag = "haversine_fallback"
    except Exception:
        source_tag = "haversine_fallback"

    rows: list[dict[str, Any]] = []
    n = len(clubs)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d_km: float | None = None
            t_hrs: float | None = None
            row_src = source_tag
            if distances_m is not None and durations_s is not None:
                dm = distances_m[i][j]
                ds = durations_s[i][j]
                if dm is not None and ds is not None and dm >= 0 and ds >= 0:
                    d_km = float(dm) / 1000.0
                    t_hrs = float(ds) / 3600.0
            if d_km is None or t_hrs is None:
                hav = _haversine_km(float(lats[i]), float(lons[i]), float(lats[j]), float(lons[j]))
                d_km = hav * 1.22
                t_hrs = d_km / 75.0
                row_src = "haversine_fallback"
            rows.append(
                {
                    "from_club": clubs[i],
                    "to_club": clubs[j],
                    "dist_km": round(d_km, 3),
                    "duration_hrs": round(t_hrs, 4),
                    "source": row_src,
                }
            )

    travel_df = pd.DataFrame(rows)
    assert_no_odds_columns(travel_df, context="download_travel_matrix:save")
    out.parent.mkdir(parents=True, exist_ok=True)
    travel_df.to_csv(out, index=False)
    return travel_df


def build_weather_from_inputs(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    stadium_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Pure in-memory builder for stadium climatology and team wet-pitch resilience.

    Leakage guarantees:
    - Rolling 72h precipitation/ET0 uses strictly causal backward 3-day windows.
    - Forecastable stadium climatology uses strictly prior years (weather_year < target_year)
      AND strictly pre-cutoff dates (weather_date < target_date - lead_days) in a circular +/-7d DOY window.
    - Team wet-pitch resilience uses strictly pre-cutoff historical matches (hist_date < target_date - lead_days),
      batched by calendar date, exponentially decayed (half-life = 1095.75 days) with Bayesian shrinkage m=3.
    """
    assert_no_odds_columns(matches_df, context="build_weather_from_inputs:matches")
    assert_no_odds_columns(target_df, context="build_weather_from_inputs:target")
    assert_no_odds_columns(weather_df, context="build_weather_from_inputs:weather")

    if len(target_df) == 0:
        return pd.DataFrame(columns=["match_id", *WEATHER_FEATURE_COLS])

    # 1. Prepare strictly causal daily weather arrays per location_id
    w = weather_df.copy()
    date_col = "date" if "date" in w.columns else "weather_date"
    w["w_date"] = pd.to_datetime(w[date_col])
    w = w.sort_values(["location_id", "w_date"], kind="mergesort").reset_index(drop=True)

    # Ensure strictly causal forward-fill only within each location
    for col in ("rain_mm", "t2m_min", "wind_max_kmh", "et0_mm"):
        if col in w.columns:
            w[col] = pd.to_numeric(w[col], errors="coerce")
            w[col] = w.groupby("location_id", sort=False)[col].ffill()

    # Strictly causal 3-day rolling sums (day d uses d-2, d-1, d)
    grp = w.groupby("location_id", sort=False)
    w["rain_72h"] = grp["rain_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["et0_72h"] = grp["et0_mm"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["water_bal_72h"] = w["rain_72h"] - w["et0_72h"]
    w["frost_flag"] = (w["t2m_min"] <= 0.0).astype(np.float64)
    w["heavy_pitch_clim_flag"] = (
        (w["water_bal_72h"] >= 12.0) | (w["rain_72h"] >= 15.0)
    ).astype(np.float64)
    w["wet_match_flag"] = (
        (w["rain_72h"] >= 10.0) | (w["water_bal_72h"] >= 8.0)
    ).astype(np.int8)

    w["epoch_day"] = _dates_to_epoch_days(w["w_date"])
    w["year"] = w["w_date"].dt.year.to_numpy(dtype=np.int32)
    w["doy"] = w["w_date"].dt.dayofyear.to_numpy(dtype=np.int16)

    # Index per-location arrays for fast vectorized lookup
    loc_arrays: dict[str, dict[str, np.ndarray]] = {}
    wet_day_lookup: dict[tuple[str, int], int] = {}
    for loc_id, sub in w.groupby("location_id", sort=False):
        loc_key = str(loc_id)
        days_arr = sub["epoch_day"].to_numpy(dtype=np.int64)
        wet_arr = sub["wet_match_flag"].to_numpy(dtype=np.int8)
        loc_arrays[loc_key] = {
            "epoch_day": days_arr,
            "year": sub["year"].to_numpy(dtype=np.int32),
            "doy": sub["doy"].to_numpy(dtype=np.int16),
            "rain_72h": sub["rain_72h"].to_numpy(dtype=np.float64),
            "wind_max_kmh": sub["wind_max_kmh"].to_numpy(dtype=np.float64),
            "frost_flag": sub["frost_flag"].to_numpy(dtype=np.float64),
            "heavy_pitch_clim_flag": sub["heavy_pitch_clim_flag"].to_numpy(dtype=np.float64),
        }
        for d_val, wf in zip(days_arr, wet_arr):
            wet_day_lookup[(loc_key, int(d_val))] = int(wf)

    # 2. Resolve stadiums for target_df and compute forecastable climatology
    tgt_stad = resolve_stadium_for_matches(target_df, stadium_df)
    tgt_dates = pd.to_datetime(target_df["match_date"])
    tgt_days = _dates_to_epoch_days(tgt_dates)
    tgt_cutoff_days = tgt_days - int(lead_days)
    tgt_years = tgt_dates.dt.year.to_numpy(dtype=np.int32)
    tgt_doys = tgt_dates.dt.dayofyear.to_numpy(dtype=np.int16)
    tgt_locs = tgt_stad["location_id"].to_numpy()
    tgt_homes = [canonicalize_team(str(t), strict=False) for t in target_df["HomeTeam"].to_numpy()]
    tgt_aways = [canonicalize_team(str(t), strict=False) for t in target_df["AwayTeam"].to_numpy()]

    n_tgt = len(target_df)
    clim_rain = np.empty(n_tgt, dtype=np.float64)
    clim_wind = np.empty(n_tgt, dtype=np.float64)
    clim_frost = np.empty(n_tgt, dtype=np.float64)
    clim_heavy = np.empty(n_tgt, dtype=np.float64)

    clim_cache: dict[tuple[str, int, int, int], tuple[float, float, float, float]] = {}
    for i in range(n_tgt):
        loc_key = str(tgt_locs[i])
        yr = int(tgt_years[i])
        doy_i = int(tgt_doys[i])
        cut_d = int(tgt_cutoff_days[i])
        ckey = (loc_key, yr, doy_i, cut_d)
        cached = clim_cache.get(ckey)
        if cached is None:
            arrs = loc_arrays.get(loc_key)
            if arrs is None:
                cached = (
                    _DEFAULT_CLIM["clim_rain_72h"],
                    _DEFAULT_CLIM["clim_wind_max_t"],
                    _DEFAULT_CLIM["clim_frost_risk"],
                    _DEFAULT_CLIM["clim_heavy_pitch_prob"],
                )
            else:
                # Strictly weather_date < cutoff_date AND weather_year < target_year
                end_pos = int(np.searchsorted(arrs["epoch_day"], cut_d, side="left"))
                if end_pos == 0:
                    cached = (
                        _DEFAULT_CLIM["clim_rain_72h"],
                        _DEFAULT_CLIM["clim_wind_max_t"],
                        _DEFAULT_CLIM["clim_frost_risk"],
                        _DEFAULT_CLIM["clim_heavy_pitch_prob"],
                    )
                else:
                    yr_slice = arrs["year"][:end_pos]
                    doy_slice = arrs["doy"][:end_pos]
                    diff = np.abs(doy_slice.astype(np.int32) - doy_i)
                    circ = np.minimum(diff, 366 - diff)
                    mask = (yr_slice < yr) & (circ <= 7)
                    if not np.any(mask):
                        cached = (
                            _DEFAULT_CLIM["clim_rain_72h"],
                            _DEFAULT_CLIM["clim_wind_max_t"],
                            _DEFAULT_CLIM["clim_frost_risk"],
                            _DEFAULT_CLIM["clim_heavy_pitch_prob"],
                        )
                    else:
                        r_vals = arrs["rain_72h"][:end_pos][mask]
                        w_vals = arrs["wind_max_kmh"][:end_pos][mask]
                        f_vals = arrs["frost_flag"][:end_pos][mask]
                        h_vals = arrs["heavy_pitch_clim_flag"][:end_pos][mask]
                        cached = (
                            float(np.nanmean(r_vals)) if np.isfinite(r_vals).any() else _DEFAULT_CLIM["clim_rain_72h"],
                            float(np.nanmean(w_vals)) if np.isfinite(w_vals).any() else _DEFAULT_CLIM["clim_wind_max_t"],
                            float(np.nanmean(f_vals)) if np.isfinite(f_vals).any() else _DEFAULT_CLIM["clim_frost_risk"],
                            float(np.nanmean(h_vals)) if np.isfinite(h_vals).any() else _DEFAULT_CLIM["clim_heavy_pitch_prob"],
                        )
            clim_cache[ckey] = cached
        clim_rain[i], clim_wind[i], clim_frost[i], clim_heavy[i] = cached

    # 3. Historical matches -> strictly pre-cutoff wet-pitch resilience (batched by calendar date)
    hist = matches_df.copy()
    hist["h_date"] = pd.to_datetime(hist["match_date"])
    hist = hist.sort_values("h_date", kind="mergesort").reset_index(drop=True)
    hist_stad = resolve_stadium_for_matches(hist, stadium_df)
    hist_days = _dates_to_epoch_days(hist["h_date"])
    hist_locs = hist_stad["location_id"].to_numpy()
    hist_homes = [canonicalize_team(str(t), strict=False) for t in hist["HomeTeam"].to_numpy()]
    hist_aways = [canonicalize_team(str(t), strict=False) for t in hist["AwayTeam"].to_numpy()]

    # Derive points strictly from FTR or goals
    if "FTR" in hist.columns:
        ftr = hist["FTR"].astype(str).str.strip().str.upper().to_numpy()
        hist_hpts = np.where(ftr == "H", 3.0, np.where(ftr == "D", 1.0, 0.0))
        hist_apts = np.where(ftr == "A", 3.0, np.where(ftr == "D", 1.0, 0.0))
    else:
        hg = pd.to_numeric(hist["FTHG"], errors="coerce").to_numpy(dtype=np.float64)
        ag = pd.to_numeric(hist["FTAG"], errors="coerce").to_numpy(dtype=np.float64)
        hist_hpts = np.where(hg > ag, 3.0, np.where(hg == ag, 1.0, 0.0))
        hist_apts = np.where(ag > hg, 3.0, np.where(hg == ag, 1.0, 0.0))

    hist_is_wet = np.array(
        [wet_day_lookup.get((str(loc), int(d)), -1) for loc, d in zip(hist_locs, hist_days)],
        dtype=np.int8,
    )

    # Half-life = 3 years (1095.75 days), shrinkage m = 3.0 toward 0.0
    decay_lambda = math.log(2.0) / 1095.75
    shrink_m = 3.0

    # Per-team state: [last_day, wet_w, wet_pts_w, dry_w, dry_pts_w]
    team_state: dict[str, list[float]] = {}

    def _update_team(team: str, day_val: int, pts: float, is_wet: int) -> None:
        if is_wet < 0:
            return
        st_rec = team_state.get(team)
        if st_rec is None:
            if is_wet == 1:
                team_state[team] = [float(day_val), 1.0, pts, 0.0, 0.0]
            else:
                team_state[team] = [float(day_val), 0.0, 0.0, 1.0, pts]
            return
        dt_days = float(day_val) - st_rec[0]
        if dt_days > 0.0:
            factor = math.exp(-decay_lambda * dt_days)
            st_rec[1] *= factor
            st_rec[2] *= factor
            st_rec[3] *= factor
            st_rec[4] *= factor
            st_rec[0] = float(day_val)
        if is_wet == 1:
            st_rec[1] += 1.0
            st_rec[2] += pts
        else:
            st_rec[3] += 1.0
            st_rec[4] += pts

    def _query_resil(team: str, cutoff_day: int) -> float:
        st_rec = team_state.get(team)
        if st_rec is None:
            return 0.0
        dt_days = float(cutoff_day) - st_rec[0]
        factor = math.exp(-decay_lambda * dt_days) if dt_days > 0.0 else 1.0
        wet_w = st_rec[1] * factor
        wet_pts = st_rec[2] * factor
        dry_w = st_rec[3] * factor
        dry_pts = st_rec[4] * factor
        if wet_w <= 1e-9 or dry_w <= 1e-9:
            return 0.0
        wet_ppg = wet_pts / wet_w
        dry_ppg = dry_pts / dry_w
        return (wet_w / (wet_w + shrink_m)) * (wet_ppg - dry_ppg)

    # Process target queries in sorted order of cutoff_day (strictly batching historical updates by calendar date)
    order = np.argsort(tgt_cutoff_days, kind="mergesort")
    wet_resil_home = np.empty(n_tgt, dtype=np.float64)
    wet_resil_away = np.empty(n_tgt, dtype=np.float64)

    n_hist = len(hist)
    h_ptr = 0
    for idx in order:
        cut_d = int(tgt_cutoff_days[idx])
        # Ingest all historical matches strictly before cut_d, batched by calendar date
        while h_ptr < n_hist and int(hist_days[h_ptr]) < cut_d:
            cur_day = int(hist_days[h_ptr])
            batch_end = h_ptr
            while batch_end < n_hist and int(hist_days[batch_end]) == cur_day:
                batch_end += 1
            for k in range(h_ptr, batch_end):
                wf = int(hist_is_wet[k])
                _update_team(hist_homes[k], cur_day, float(hist_hpts[k]), wf)
                _update_team(hist_aways[k], cur_day, float(hist_apts[k]), wf)
            h_ptr = batch_end

        wet_resil_home[idx] = _query_resil(tgt_homes[idx], cut_d)
        wet_resil_away[idx] = _query_resil(tgt_aways[idx], cut_d)

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "clim_rain_72h": clim_rain,
            "clim_wind_max_t": clim_wind,
            "clim_frost_risk": clim_frost,
            "clim_heavy_pitch_prob": clim_heavy,
            "wet_resil_home": wet_resil_home,
            "wet_resil_away": wet_resil_away,
            "wet_resil_diff": wet_resil_home - wet_resil_away,
        }
    )
    assert_no_odds_columns(out, context="build_weather_from_inputs:out")
    return out


def build_travel_from_inputs(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    travel_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Pure in-memory builder for away travel distance, duration, flags, and pre-cutoff 14d travel load.

    Leakage guarantee:
    - ``away_cum_travel_14d`` sums away travel km for ``AwayTeam`` strictly over EPL matches
      in ``[cutoff_date - 14d, cutoff_date)`` where ``cutoff_date = target_date - lead_days``.
    """
    assert_no_odds_columns(matches_df, context="build_travel_from_inputs:matches")
    assert_no_odds_columns(target_df, context="build_travel_from_inputs:target")
    assert_no_odds_columns(travel_df, context="build_travel_from_inputs:travel")

    if len(target_df) == 0:
        return pd.DataFrame(columns=["match_id", *TRAVEL_FEATURE_COLS])

    # Build O(1) lookup dictionary (from_club, to_club) -> (dist_km, duration_hrs)
    pair_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    for fc, tc, dk, dh in zip(
        travel_df["from_club"].to_numpy(),
        travel_df["to_club"].to_numpy(),
        travel_df["dist_km"].to_numpy(dtype=np.float64),
        travel_df["duration_hrs"].to_numpy(dtype=np.float64),
    ):
        pair_lookup[
            (canonicalize_team(str(fc), strict=False), canonicalize_team(str(tc), strict=False))
        ] = (float(dk), float(dh))

    def _lookup_pair(away_club: str, home_club: str) -> tuple[float, float]:
        if away_club == home_club:
            return (0.0, 0.0)
        val = pair_lookup.get((away_club, home_club))
        if val is not None:
            return val
        rev = pair_lookup.get((home_club, away_club))
        if rev is not None:
            return rev
        raise KeyError(f"Travel pair not found in travel_df: ({away_club!r}, {home_club!r})")

    # Index historical away matches per club: sorted (epoch_day, dist_km)
    hist_days = _dates_to_epoch_days(matches_df["match_date"])
    hist_homes = [canonicalize_team(str(t), strict=False) for t in matches_df["HomeTeam"].to_numpy()]
    hist_aways = [canonicalize_team(str(t), strict=False) for t in matches_df["AwayTeam"].to_numpy()]

    away_events: dict[str, list[tuple[int, float]]] = {}
    for d_val, h_team, a_team in zip(hist_days, hist_homes, hist_aways):
        dist_km, _ = _lookup_pair(a_team, h_team)
        away_events.setdefault(a_team, []).append((int(d_val), dist_km))

    away_index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for team, evs in away_events.items():
        evs.sort(key=lambda x: x[0])
        days_arr = np.array([e[0] for e in evs], dtype=np.int64)
        dists_arr = np.array([e[1] for e in evs], dtype=np.float64)
        # Prefix sums for O(log N) range sum queries
        prefix = np.zeros(len(dists_arr) + 1, dtype=np.float64)
        prefix[1:] = np.cumsum(dists_arr)
        away_index[team] = (days_arr, prefix)

    tgt_days = _dates_to_epoch_days(target_df["match_date"])
    tgt_cutoff_days = tgt_days - int(lead_days)
    tgt_homes = [canonicalize_team(str(t), strict=False) for t in target_df["HomeTeam"].to_numpy()]
    tgt_aways = [canonicalize_team(str(t), strict=False) for t in target_df["AwayTeam"].to_numpy()]

    n_tgt = len(target_df)
    dist_arr = np.empty(n_tgt, dtype=np.float64)
    dur_arr = np.empty(n_tgt, dtype=np.float64)
    cum14_arr = np.zeros(n_tgt, dtype=np.float64)

    for i in range(n_tgt):
        h_team = tgt_homes[i]
        a_team = tgt_aways[i]
        d_km, d_hr = _lookup_pair(a_team, h_team)
        dist_arr[i] = d_km
        dur_arr[i] = d_hr

        cut_d = int(tgt_cutoff_days[i])
        win_start = cut_d - 14
        idx_entry = away_index.get(a_team)
        if idx_entry is not None:
            days_arr, prefix = idx_entry
            lo = int(np.searchsorted(days_arr, win_start, side="left"))
            hi = int(np.searchsorted(days_arr, cut_d, side="left"))
            if hi > lo:
                cum14_arr[i] = float(prefix[hi] - prefix[lo])

    out = pd.DataFrame(
        {
            "match_id": target_df["match_id"].to_numpy(dtype=np.int64),
            "travel_dist_km": dist_arr,
            "log_travel_dist": np.log1p(dist_arr),
            "travel_duration_hrs": dur_arr,
            "long_haul_flag": (dist_arr >= 250.0).astype(np.float64),
            "local_derby_flag": (dist_arr <= 15.0).astype(np.float64),
            "away_cum_travel_14d": cum14_arr,
        }
    )
    assert_no_odds_columns(out, context="build_travel_from_inputs:out")
    return out


def load_or_build_weather_features(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Convenience wrapper loading cached stadium/weather data and building weather features."""
    stadium_df = load_stadium_metadata()
    weather_df = download_weather_data(stadium_df=stadium_df)
    return build_weather_from_inputs(
        matches_df=matches_df,
        target_df=target_df,
        weather_df=weather_df,
        stadium_df=stadium_df,
        lead_days=lead_days,
    )


def load_or_build_travel_features(
    matches_df: pd.DataFrame,
    target_df: pd.DataFrame,
    lead_days: int = LEAD_DAYS,
) -> pd.DataFrame:
    """Convenience wrapper loading cached travel matrix and building travel features."""
    stadium_df = load_stadium_metadata()
    travel_df = download_travel_matrix(stadium_df=stadium_df)
    return build_travel_from_inputs(
        matches_df=matches_df,
        target_df=target_df,
        travel_df=travel_df,
        lead_days=lead_days,
    )


if __name__ == "__main__":
    from src.clean import load_clean_data, load_test_data, make_venue_flipped_test

    stadium_df = build_stadium_metadata(save=True)
    print(
        f"Stadium metadata: {len(stadium_df)} era rows, "
        f"{stadium_df['club'].nunique()} clubs, "
        f"{stadium_df['location_id'].nunique()} unique NASA POWER locations"
    )

    weather_df = download_weather_data(stadium_df=stadium_df)
    print(
        f"Weather daily cache: {len(weather_df)} rows, "
        f"{weather_df['location_id'].nunique()} locations, "
        f"dates {weather_df['date'].min()}..{weather_df['date'].max()}"
    )

    travel_df = download_travel_matrix(stadium_df=stadium_df)
    print(
        f"Travel matrix cache: {len(travel_df)} directed pairs, "
        f"sources={travel_df['source'].value_counts().to_dict()}, "
        f"dist range=[{travel_df['dist_km'].min():.1f}, {travel_df['dist_km'].max():.1f}] km"
    )

    clean_df = load_clean_data()
    test_df = load_test_data()
    flipped_df = make_venue_flipped_test(test_df)
    all_target = pd.concat(
        [
            clean_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
            test_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
            flipped_df[["match_id", "match_date", "Season", "HomeTeam", "AwayTeam"]],
        ],
        ignore_index=True,
    )

    t0 = time.time()
    w_feats = build_weather_from_inputs(clean_df, all_target, weather_df, stadium_df, lead_days=LEAD_DAYS)
    t_feats = build_travel_from_inputs(clean_df, all_target, travel_df, lead_days=LEAD_DAYS)
    print(f"Built weather {w_feats.shape} & travel {t_feats.shape} in {time.time() - t0:.2f}s")
    print("Weather NaNs:", int(w_feats.isna().sum().sum()))
    print("Travel NaNs:", int(t_feats.isna().sum().sum()))
    print("Sample test weather:\n", w_feats[w_feats["match_id"].between(-10, -1)].head(3).to_string(index=False))
    print("Sample test travel:\n", t_feats[t_feats["match_id"].between(-10, -1)].head(3).to_string(index=False))
