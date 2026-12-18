# COMP0036 Technical Model Audit: Non-Elo Structural & Contextual Forecasting vs. Goal-Based Elo

**Audited Codebase:** `final_non_elo_study/notebooks/COMP0036_NonElo_vs_Elo_Final.ipynb` (Cells 0–17) and all production modules in `final_non_elo_study/src/` (`config.py`, `clean.py`, `data_xg_pagerank.py`, `data_squad_manager.py`, `data_fans_rest.py`, `data_weather_travel.py`, `elo.py`, `features.py`, `models.py`, `eval.py`, `ablation_shap.py`, `predict.py`) plus `final_non_elo_study/tests/test_pipeline.py`.

> **Module Path Note:** There is no `src/priors_data.py` in `final_non_elo_study/src/`; data hygiene, external data ingestion, and pure in-memory feature builders are modularized across `src/clean.py`, `src/data_xg_pagerank.py`, `src/data_squad_manager.py`, `src/data_fans_rest.py`, `src/data_weather_travel.py`, and `src/elo.py`.

---

## 1. Temporal Protocol & Data Hygiene (`src/config.py`, `src/clean.py`)

### 1.1 Data Hygiene Pipeline (`load_clean_data`, `src/clean.py:51-180`)
All historical EPL match records from `Data_Files/epl-training.csv` (9,981 raw rows) pass through a strict, order-sensitive cleaning pipeline:

1. **Zero-Odds Enforcement (`src/config.py:36-59, 256-260, 304-319`):**
   - `pd.read_csv(csv_path, usecols=list(TRAINING_ALLOWLIST_COLUMNS))` reads **strictly 22 non-odds columns**: `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `HTHG`, `HTAG`, `HTR`, `Referee`, `HS`, `AS`, `HST`, `AST`, `HC`, `AC`, `HF`, `AF`, `HY`, `AY`, `HR`, `AR`.
   - Every intermediate and final DataFrame is validated by `assert_no_odds_columns()`, enforcing a case-insensitive regex ban:
     `(?:^|_)(?:odds|betting|bet365|betfair|bookie|pinnacle|implied_prob|b365|bw|iw|ps|wh|vc|avg[hda]|max[hda])`.
2. **Blank Separator Drop (`src/clean.py:36, 76-80`):**
   - Asserts raw 0-based index `BLANK_ROW_RAW_IDX = 5700` is all-null and removes it (`9,980` rows remaining).
3. **Column-Swap Un-Swap (`src/clean.py:37-38, 83-99`):**
   - Executed **before** deduplication or index reset on raw 0-based indices `8841..9980` inclusive (asserted exact count: `1,140` rows spanning `2023/24–2025/26`).
   - Swaps `HC <-> HF` and `AC <-> AF`. Post-cleaning assertions verify `2023/24–2025/26` means satisfy $\overline{\text{HC}} \in [4.0, 7.5]$ and $\overline{\text{HF}} \in [8.0, 14.0]$.
4. **Date Parsing & Canonical Team Mapping (`src/clean.py:44-48, 102-108`; `src/config.py:90-282`):**
   - Parses `Date` via `pd.to_datetime(..., dayfirst=True, format="mixed", errors="coerce")` into `match_date`.
   - Maps `HomeTeam` and `AwayTeam` via `canonicalize_team(..., strict=True)` against `CANONICAL_TEAMS` (exact 46 EPL clubs).
5. **Deduplication (`src/clean.py:110-128`):**
   - `drop_duplicates(subset=["match_date", "HomeTeam", "AwayTeam"], keep="last")` drops **exact 100 duplicate 2023/24 rows**, retaining the **last** occurrence (verified by asserting `2023-10-29 Liverpool vs Nott'm Forest` retains `Referee == "C Kavanagh"`).
6. **Shots-on-Target Clipping & Typing (`src/clean.py:131-136`):**
   - Enforces physical consistency $\text{HST} \leftarrow \min(\text{HST}, \text{HS})$ and $\text{AST} \leftarrow \min(\text{AST}, \text{AS})$.
   - Rounds and casts all 16 `NUMERIC_STAT_COLUMNS` to `int64`.
7. **Chronological Indexing, Season Labels & COVID Flag (`src/clean.py:139-147`):**
   - Stable mergesort by `match_date`, reset index, assign `match_id = 0..9879` (**9,880** clean E0 matches across `2000/01–2025/26`).
   - `Season`: `compute_season_label(ts)` maps `month >= 8` to `Y/(Y+1)` and `month < 8` to `(Y-1)/Y` (keeping June–July 2020 COVID restart inside `2019/20`).
   - `is_closed_doors = 1` iff `2020-06-17 <= match_date <= 2021-05-23`, else `0`.
8. **Pre-2013/14 `HST`/`AST` Definition-Shift Rescaling (`src/data_xg_pagerank.py:576-596`):**
   - Reference means $(\bar{S}_{\text{HST}}^{\text{ref}}, \bar{S}_{\text{AST}}^{\text{ref}})$ are computed **strictly** on `2013/14–2017/18` (`match_date < 2018-07-01`). For each pre-shift season $y < 2013$:
     $$\text{HST}^{\text{resc}}_i = \text{clip}\!\left(\text{HST}_i \cdot \frac{\bar{S}_{\text{HST}}^{\text{ref}}}{\bar{S}_{\text{HST}}^{(y)}},\; 0,\; \text{HS}_i\right), \quad \text{AST}^{\text{resc}}_i = \text{clip}\!\left(\text{AST}_i \cdot \frac{\bar{S}_{\text{AST}}^{\text{ref}}}{\bar{S}_{\text{AST}}^{(y)}},\; 0,\; \text{AS}_i\right)$$

### 1.2 Cutoff Operator $c(t) = t - 40\text{d}$ & Strict Supervised vs. Inference Separation
For every target match at date $t$ and forecast horizon $L = 40$ days (`LEAD_DAYS = 40`), the forecast-freeze cutoff is:
$$c(t) = t - 40\text{ days}$$
For the official test slate (`TEST_MATCH_DATE = 2027-01-30`), $c(t) = \text{2026-12-21}$ (`CUTOFF_TEST_DATE`). All dynamic historical state builders enforce **strict inequality** $\text{event\_date} < c(t)$, batched by calendar date.

| Data Source / File | Date Field | `max(date)` | Rows `> 2026-05-24` | Role in Pipeline |
| :--- | :--- | :---: | :---: | :--- |
| `Data_Files/epl-training.csv` | `Date` | `2026-05-24` | **0** | Supervised training labels & weights (`2012/13–2025/26`, $N = 5,320$) |
| `outputs/oof_predictions.parquet` | `match_date` | `2026-05-24` | **0** | 8-fold walk-forward OOF evaluation (`2018/19–2025/26`, $N = 3,040$) |
| `data_cache/attendance.csv` | `match_date` | `2026-05-24` | **0** | Historical open-doors attendance for `P_fans` |
| `data_cache/football_data/e0_2627.csv` | `match_date` | `2026-12-06` | `140` | Test-time state `< 2026-12-21` (2026/27 E0 matches; never used as training labels) |
| `data_cache/football_data/e1_all.csv` | `match_date` | `2026-12-09` | `240` | Combined E0+E1 Elo ledger (`14,592` E1 rows; tracks promoted clubs `< 2026-12-21`) |
| `data_cache/xg_matches.csv` | `match_date` | `2026-12-06` | `140` | Understat (`2014/15–2025/26`, `4,560`) + calibrated FPL/Opta (`2026/27`, `140`) |
| `data_cache/stadium_weather_daily.csv` | `date` | `2026-12-10` | `10,600` | NASA POWER daily weather (`509,542` rows) for `P_weather` |
| `data_cache/transfermarkt/player_valuations.csv.gz` | `date` | `2026-06-12` | `12,746` | Pre-season Transfermarkt valuations (`<= Y-07-31` & `< c(t)`) for `P_tm` |
| `data_cache/transfermarkt/games.csv.gz` | `date` | `2026-07-06` | `122` | Historical manager game records for `P_mgr` |
| `data_cache/transfermarkt/wiki_2627_managers.json` | ISO dates | `2026-12-21` | `12` dates | 2026/27 manager appointments strictly `< 2026-12-21` for `P_mgr` |
| `data_cache/rest_2627_audit.json` | ISO dates | `2027-01-30` | `66` dates | Deterministic 2026/27 EPL fixture schedule (`< target_date`) for `P_rest` |
| `Data_Files/epl-test.csv` | `Date` | `2027-01-30` | `10` | Official 10 test fixtures (`match_id = -1..-10`) |

**Key Audit Guarantee:** Zero match outcomes after `2026-05-24` are used as supervised training targets or to fit model weights (`prediction_audit.json:max_supervised_match_date = 2026-05-24`). Dynamic state strictly `< 2026-12-21` is used exclusively to compute feature vectors for the `2027-01-30` test slate.

---

## 2. Exact Feature Equations & Regime Definitions (`src/features.py`)

Three strictly isolated feature regimes are enforced programmatically by `assert_regime_isolation()` (`src/features.py:136-175`):
- **`MAIN_NO_ELO` (54 features):** `P_weather` (7) + `P_fans` (5) + `P_travel` (6) + `P_rest` (9) + `P_tm` (4) + `P_mgr` (9) + `P_xg` (10) + `P_pagerank` (4). Zero `elo_*` columns.
- **`CLEAN_NO_ELO_NO_PR` (50 features):** `MAIN_NO_ELO` excluding `P_pagerank` (4). Zero `elo_*` or `pr_*` columns.
- **`BENCH_ELO_ONLY` (6 features):** `P_elo` (6) only.

**Why `P_pagerank` is ablated via `CLEAN_NO_ELO_NO_PR`:** Because `P_pagerank` constructs a directed match-outcome graph weighted by goal margins, it acts as a structural, match-outcome strength rating that partially confounds with Goal-Based Elo. Evaluating `CLEAN_NO_ELO_NO_PR` (50 features) proves whether non-Elo contextual/structural features (`P_xg`, `P_tm`, `P_mgr`, `P_fans`, `P_rest`, `P_travel`, `P_weather`) outperform Goal-Based Elo **even when all win/loss graph centrality is stripped out**.

### 2.1 `P_xg` — Expected Goals (10 features, `float64`, `src/data_xg_pagerank.py:509-884`)
- **xG Stitching & Proxy:** Real Understat xG covers `2014/15–2025/26` (4,560/4,560); real FPL/Opta xG covers `2026/27` `< 2026-12-21` (140/140), multiplicatively calibrated to the Understat scale on `2023/24–2024/25`. For `2012/13–2013/14` (and any unmatched rows), a `PoissonRegressor(alpha=1e-4, max_iter=1000)` is fitted **strictly** on pre-2018 real-xG matches (`match_date < 2018-07-01`, `2014/15–2017/18`) predicting team xG from $(\text{Shots}, \text{SOT}^{\text{resc}}, \max(0, \text{Shots}-\text{SOT}^{\text{resc}}), \text{Corners}, \mathbb{I}_{\text{home}})$.
- **Exponential Decay & Bayesian Shrinkage:** Over matches $t_i < c(t)$ with calendar-day kernel $w_i = 2^{-(c(t) - t_i)/h_{\text{feat}}}$ ($h_{\text{feat}} \in \{60, 120, 180, 365\}$ days, tuned via inner CV), prior weight $m = 3.0$, and expanding league mean $\mu_{\text{xg}}(c(t))$ strictly $< c(t)$ (cold-start: `1.35`):
  $$\text{xgf\_ewm}_u = \frac{\sum_i w_i \cdot \text{xGF}_{u,i} + 3.0\,\mu_{\text{xg}}(c(t))}{\sum_i w_i + 3.0}, \quad \text{xga\_ewm}_u = \frac{\sum_i w_i \cdot \text{xGA}_{u,i} + 3.0\,\mu_{\text{xg}}(c(t))}{\sum_i w_i + 3.0}$$
- **10 Features:** `xgf_ewm_home`, `xga_ewm_home`, `xgd_ewm_home` ($= \text{xgf}_H - \text{xga}_H$), `xgf_ewm_away`, `xga_ewm_away`, `xgd_ewm_away`, `xgd_ewm_diff` ($= \text{xgd}_H - \text{xgd}_A$), `xgd_ewm_abs_diff` ($= |\text{xgd\_ewm\_diff}|$), `xg_overperf_diff` ($= (\text{gf\_ewm}_H - \text{xgf\_ewm}_H) - (\text{gf\_ewm}_A - \text{xgf\_ewm}_A)$), and `venue_xgd_diff` (home team's home-only xGD shrunk with $m_v = 3.0$ toward $\text{xgd\_ewm}_H$ minus away team's away-only xGD shrunk with $m_v = 3.0$ toward $\text{xgd\_ewm}_A$).

### 2.2 `P_pagerank` — Time-Decayed Match-Graph PageRank (4 features, `float64`, `src/data_xg_pagerank.py:885-1050`)
- Over EPL matches in $[c(t) - 365\text{d},\; c(t))$ with $\tau = 180.0\text{d}$ and $\text{age}_k = c(t) - t_k$:
  - Win ($G_A > G_B$): directed edge $B \to A$ with weight $e^{-\text{age}_k / 180}(1 + 0.5|G_A - G_B|)$.
  - Draw ($G_A = G_B$): symmetric edges $A \to B$ and $B \to A$, each with weight $0.5\,e^{-\text{age}_k / 180}$.
- Power iteration on column-stochastic transition matrix $M$ with damping $d = 0.85$, uniform dangling-node redistribution, $\ell_1$ tolerance $10^{-9}$, max 500 iterations, normalized to $\sum_i r_i = 1$.
- **Cold-start fallback:** 25th percentile `np.percentile(pr_vec, 25)` of active clubs in the window (or `0.05` if empty).
- **4 Features:** `pr_home`, `pr_away`, `pr_diff` $= \text{pr}_H - \text{pr}_A$, `pr_abs_diff` $= |\text{pr\_diff}|$.

### 2.3 `P_tm` — Pre-Season Transfermarkt Squad Valuations (4 features, `float64`, `src/data_squad_manager.py:743-859`)
- For season $Y/(Y+1)$, selects valuations with $\text{val\_date} \in [Y-1\text{-}07\text{-}01,\; \min(Y\text{-}08\text{-}01,\; c(t)))$, takes each player's latest valuation, and sums the top 25 players per club in EUR millions ($V_u$).
- **Cold-start fallback:** Expanding 25th percentile of prior seasons $< Y$ with window end $\le c(t)$ (default `50.0` EURm).
- **4 Features:** `tm_log_home` $= \ln(1 + V_H)$, `tm_log_away` $= \ln(1 + V_A)$, `tm_log_diff` $= \ln(1 + V_H) - \ln(1 + V_A)$, `tm_abs_log_diff` $= |\text{tm\_log\_diff}|$.

### 2.4 `P_mgr` — Manager Tenure & New-Manager Bounce (9 features, `float64`/`int64`, `src/data_squad_manager.py:861-1005`)
- Tracks each club's active manager, contiguous spell start $t_{\text{start}}$, and spell match count strictly $< c(t)$ (appointment events `competition_id == "APPT"` increment matches by `0`; played games by `1`).
- **Cold-start fallback:** Expanding median of observed clubs $< c(t)$ (defaults: `180.0` days, `20.0` matches).
- **9 Features:** `mgr_days_home`, `mgr_days_away` ($= \max(0, (c(t) - t_{\text{start}}).\text{days})$), `mgr_log_days_home`, `mgr_log_days_away` ($= \ln(1 + \text{clip}(\text{mgr\_days}, 0, 730))$), `mgr_log_days_diff` ($= \text{mgr\_log\_days}_H - \text{mgr\_log\_days}_A$), `mgr_matches_home`, `mgr_matches_away`, `is_new_mgr_90d_home`, `is_new_mgr_90d_away` ($= \mathbb{I}(\text{mgr\_days} \le 90)$).

### 2.5 `P_fans` — COVID-Decoupled Attendance & Crowd Composition (5 features, `int64`/`float64`, `src/data_fans_rest.py:293-558`)
- For open-doors matches $< c(t)$, computes per-`(club, stadium)` exponentially decayed capacity utilization $u_i = \text{att}_i / \text{cap}_i$ shrunk ($m = 3.0$) toward expanding open-doors league mean $L_{\text{open}}(c(t))$, plus 730-day OLS trend slope $s_t$:
  $$\text{trend}_t = \text{clip}\!\left(\text{ewma}_t + \text{clip}(2 s_t, -0.05, 0.05),\; 0.25,\; 1.02\right)$$
- $\widehat{\text{att}}_t = \text{trend}_t \cdot \text{cap}_t$, $\widehat{\text{away}}_t = \min\!\big(\min(3000, 0.10\,\text{cap}_t)\cdot \text{clip}(e^{-d_{\text{km}}/600}, 0.55, 1.0),\; 0.25\,\widehat{\text{att}}_t\big)$, $\text{away\_share}_t = \widehat{\text{away}}_t / \max(\widehat{\text{att}}_t, 1)$.
- **COVID Decoupling:** When `is_closed_doors == 1`, all 4 continuous features are set to exact `0.0` (preventing $-25\sigma$ linear-model blowup). Otherwise:
  - `decoupled_cap_util` $= \text{trend}_t - L_{\text{open}}(c(t))$
  - `decoupled_log_att` $= \ln(1 + \widehat{\text{att}}_t) - L_{\text{open,log}}(c(t))$
  - `decoupled_away_share` $= \text{away\_share}_t - L_{\text{open,away}}(c(t))$
  - `decoupled_away_share_x_dist` $= \text{away\_share}_t \cdot \ln(1 + d_{\text{km}}) - 4.5\,L_{\text{open,away}}(c(t))$
  - Plus `is_closed_doors` (`int64`). (Reporting-only columns like `fc_est_attendance` are retained as metadata, never as model inputs.)

### 2.6 `P_weather` — NASA POWER Climatology & Wet-Pitch Resilience (7 features, `float64`, `src/data_weather_travel.py:337-405, 665-919`)
- Causal 3-day rolling sums from NASA POWER daily data + FAO-56 Penman–Monteith $ET_0$: $\text{rain}_{72h}$, $ET_{0,72h}$, $\text{water\_bal}_{72h} = \text{rain}_{72h} - ET_{0,72h}$, $\text{frost} = \mathbb{I}(T_{\min} \le 0)$, $\text{heavy\_pitch} = \mathbb{I}(\text{water\_bal}_{72h} \ge 12 \lor \text{rain}_{72h} \ge 15)$, $\text{wet\_match} = \mathbb{I}(\text{rain}_{72h} \ge 10 \lor \text{water\_bal}_{72h} \ge 8)$.
- **Climatology (4 features):** `clim_rain_72h`, `clim_wind_max_t`, `clim_frost_risk`, `clim_heavy_pitch_prob` — mean over strictly prior years ($\text{year} < \text{year}(t)$) and dates $< c(t)$ within circular $\pm 7\text{d}$ DOY window ($\min(|\Delta\text{doy}|, 366 - |\Delta\text{doy}|) \le 7$).
- **Wet-Pitch Resilience (3 features):** Exponentially decayed ($\tau_{1/2} = 1095.75\text{d}$, $\lambda = \ln 2 / 1095.75$) wet-vs-dry PPG difference strictly $< c(t)$, shrunk with $m = 3.0$:
  $$\text{wet\_resil}_u = \frac{W_{\text{wet}}}{W_{\text{wet}} + 3.0}\left(\frac{P_{\text{wet}}}{W_{\text{wet}}} - \frac{P_{\text{dry}}}{W_{\text{dry}}}\right)$$
  yielding `wet_resil_home`, `wet_resil_away`, and `wet_resil_diff` $= \text{wet\_resil}_H - \text{wet\_resil}_A$ (cold-start: `0.0`).

### 2.7 `P_travel` — OSRM Road Routing & 14-Day Travel Load (6 features, `float64`, `src/data_weather_travel.py:579-663, 921-1023`)
- Directed $46 \times 45$ club travel matrix built via the **OSRM Table API** (`dist_km = distances_m / 1000`, `duration_hrs = durations_s / 3600`), with Haversine fallback ($d_{\text{km}} = 1.22 \cdot d_{\text{hav}}$, $t_{\text{hrs}} = d_{\text{km}} / 75.0$) if OSRM is unavailable.
- **6 Features:** `travel_dist_km`, `log_travel_dist` ($= \ln(1 + d_{\text{km}})$), `travel_duration_hrs`, `long_haul_flag` ($= \mathbb{I}(d_{\text{km}} \ge 250)$), `local_derby_flag` ($= \mathbb{I}(d_{\text{km}} \le 15)$), and `away_cum_travel_14d` (sum of `AwayTeam`'s away travel km over EPL matches in $[c(t) - 14\text{d},\; c(t))$).

### 2.8 `P_rest` — EPL Schedule Rest & Congestion (9 features, `float64`, `src/data_fans_rest.py:715-804`)
- Computed from deterministic EPL fixture dates strictly $< t$ (ignores match outcomes completely):
  - `rest_days_home`, `rest_days_away`: `7.0` if no prior match or $\text{gap} > 14$, else $\text{clip}(\text{gap}, 2.0, 14.0)$; `rest_diff` $= \text{rest}_H - \text{rest}_A$.
  - `short_rest_home`, `short_rest_away`: $\mathbb{I}(\text{rest\_days} \le 3.0)$; `short_rest_diff` $= \text{short}_H - \text{short}_A$.
  - `congestion_14d_home`, `congestion_14d_away`: count of EPL fixtures in $[t - 14\text{d},\; t)$; `congestion_14d_diff` $= \text{cong}_H - \text{cong}_A$.

### 2.9 `P_elo` — Goal-Based Elo Benchmark (6 features, `float64`, `src/elo.py:46-260`)
- Hvattum & Arntzen (2010) goal-based Elo on the combined E0 + E1 ledger strictly $< c(t)$ (calendar-day batched):
  - **Tier Initialization:** `E0 = 1500.0`, `E1 = 1350.0` (promoted Championship clubs carry their E1 rating into E0).
  - **Summer Mean-Reversion:** Across $\Delta s = s_{\text{curr}} - s_{\text{last}} > 0$ seasons, $R \leftarrow (1 - r)^{\Delta s} R + \big(1 - (1 - r)^{\Delta s}\big)\mu_{\text{tier}}$.
  - **Expected Score & Update:**
    $$E_H = \frac{1}{1 + 10^{-(R_H + \text{home\_adv} - R_A)/400}}, \quad K_{\text{eff}} = k_0 (1 + |G_H - G_A|)^\lambda, \quad \Delta = K_{\text{eff}}(S_H - E_H)$$
  - **Pre-2018 Tuned Parameters (`outputs/elo_best_params.json`, 144 combos on `2014/15–2017/18`, $N = 1,520$):** $k_0 = 8.0$, $\lambda = 0.5$, $\text{home\_adv} = 80.0$, $r = 0.10$ (pre-2018 OOF RPS = `0.199603`).
  - **6 Features:** `elo_home`, `elo_away`, `elo_diff` $= R_H - R_A$, `elo_abs_diff` $= |R_H - R_A|$, `elo_mean` $= 0.5(R_H + R_A)$, `elo_win_prob_h` $= E_H$.

---

## 3. Training, Hyperparameter Tuning & Walk-Forward Validation (`src/models.py`)

### 3.1 Model Families, Objectives & Hyperparameter Grids (`src/models.py:91-210`)
- **L2 Multinomial Logistic Regression (`LR`):** `SimpleImputer(strategy="median")` $\to$ `StandardScaler()` $\to$ `Winsorizer(-4.0, 4.0)` $\to$ `LogisticRegression(C, max_iter=3000, solver="lbfgs", random_state=42)` minimizing weighted multinomial cross-entropy with L2 penalty $\frac{1}{2C}\|W\|_F^2$. Grid: $C \in \{0.01, 0.03, 0.1, 0.3, 1.0\}$.
- **Gradient Boosted Decision Trees (`GBDT`):** `SimpleImputer(strategy="median")` $\to$ `HistGradientBoostingClassifier(max_depth, min_samples_leaf, l2_regularization, learning_rate=0.04, max_iter=150, max_bins=127, random_state=42, early_stopping=False)` minimizing weighted multiclass log loss. Grid: `max_depth` $\in \{2, 3\}$, `min_samples_leaf` $\in \{20, 40\}$, `l2_regularization` $\in \{1.0, 10.0, 30.0\}$.
- **Exponential Sample Recency Weights (`compute_sample_weights`):**
  $$w_i = \begin{cases} 1.0 & \text{if } H_{\text{sample}} = \infty \\ 2^{-\max(0,\,(t_{\text{ref}} - t_i).\text{days}) / (365.25\, H_{\text{sample}})} & \text{otherwise} \end{cases}$$
  Grid: $H_{\text{sample}} \in \{2.0, 3.0, 4.0, \infty\}$ years; feature half-life grid $h_{\text{feat}} \in \{60.0, 120.0, 180.0, 365.0\}$ days.

### 3.2 Expanding Walk-Forward CV & Selected Per-Fold Hyperparameters (`outputs/selected_hyperparams.json`)
- **Outer Loop (`iter_expanding_season_splits`):** 8 expanding seasons (`2018/19–2025/26`, $N = 3,040$, 380/season). Each outer fold trains on `2012/13` through $\text{val\_min\_date} - 40\text{d}$, with all imputation, scaling, and winsorization fitted strictly inside each training fold.
- **Inner Loop (`tune_outer_fold`):** Expanding-season inner CV strictly inside each outer training window, minimizing mean inner-CV RPS (tie-break: log loss).

| Outer Fold | `MAIN_NO_ELO_LR` ($h_{\text{feat}}, H_{\text{samp}}, C$) | `MAIN_NO_ELO_GBDT` ($h_{\text{feat}}, H_{\text{samp}}, d/\text{leaf}/\lambda_2$) | `CLEAN_NO_ELO_NO_PR_LR` ($h_{\text{feat}}, H_{\text{samp}}, C$) | `BENCH_ELO_ONLY_LR` ($H_{\text{samp}}, C$) |
| :--- | :--- | :--- | :--- | :--- |
| `2018/19` | `120d, inf, 0.01` | `180d, inf, 2/40/30` | `120d, inf, 0.01` | `inf, 0.03` |
| `2019/20` | `365d, inf, 0.01` | `365d, inf, 2/40/30` | `365d, inf, 0.01` | `inf, 1.00` |
| `2020/21` | `180d, inf, 0.01` | `365d, 2.0y, 2/40/10` | `180d, inf, 0.01` | `inf, 0.10` |
| `2021/22` | `180d, inf, 0.01` | `120d, 3.0y, 2/40/30` | `180d, inf, 0.01` | `inf, 0.01` |
| `2022/23` | `120d, inf, 0.01` | `120d, inf, 2/20/30` | `120d, inf, 0.01` | `inf, 0.01` |
| `2023/24` | `60d, inf, 0.01` | `120d, 4.0y, 3/40/30` | `60d, inf, 0.01` | `inf, 0.01` |
| `2024/25` | `60d, 4.0y, 0.01` | `120d, 4.0y, 2/40/30` | `60d, 4.0y, 0.01` | `inf, 0.30` |
| `2025/26` | `60d, 4.0y, 0.01` | `60d, inf, 2/40/1` | `60d, 4.0y, 0.01` | `inf, 1.00` |
| **Consensus** | **`60d, inf, 0.01`** | **`120d, inf, 2/40/30`** | **`60d, inf, 0.01`** | **`inf, 0.01`** |

*(For `CLEAN_NO_ELO_NO_PR_GBDT`, consensus is `120d, inf, 2/20/10`; for `BENCH_ELO_ONLY_GBDT`, consensus is `inf, 2/20/30`.)*

---

## 4. Evaluation Metrics, Uncertainty & Post-Processing (`src/eval.py`, `src/predict.py`)

### 4.1 Proper Scoring Rules & Calibration (`src/eval.py:70-258`)
For outcome $y \in \{0\text{ (H)}, 1\text{ (D)}, 2\text{ (A)}\}$ and calibrated probability vector $p = (p_H, p_D, p_A)$:
- **Ranked Probability Score (Primary):**
  $$\text{RPS}(y, p) = \frac{1}{2}\Big[\big(p_H - \mathbb{I}(y=0)\big)^2 + \big(p_H + p_D - \mathbb{I}(y \le 1)\big)^2\Big]$$
- **Log Loss & Ignorance (bits):** $\text{LL}(y, p) = -\ln(\text{clip}(p_y, 10^{-15}, 1))$, $\text{IGN}(y, p) = -\log_2(\text{clip}(p_y, 10^{-15}, 1))$.
- **Multiclass Brier Score:** $\text{Brier}(y, p) = \sum_{k=0}^{2}(p_k - \mathbb{I}(y=k))^2 \in [0, 2]$.
- **Top-1 Accuracy:** $\frac{1}{N}\sum_{i=1}^{N}\mathbb{I}(\arg\max_k p_{i,k} = y_i)$.
- **Top-Label & Class-Wise ECE (`ece_multiclass`):** Across $B = 10$ uniform bins on $[0, 1]$ with Wilson 95% CIs ($z = 1.95996$):
  $$\text{ECE} = \sum_{b=1}^{10}\frac{|B_b|}{N}\big|\text{acc}(B_b) - \text{conf}(B_b)\big|, \quad \text{ECE}_{\text{cw}} = \frac{1}{3}\sum_{c \in \{H,D,A\}}\text{ECE}_{\text{OvR}}^{(c)}$$

### 4.2 Statistical Inference (`src/eval.py:346-459`)
- **HAC Diebold–Mariano Test (`diebold_mariano_ttest`):** On loss differential $d_i = L_A(i) - L_B(i)$, computes Newey–West long-run variance with Bartlett kernel $w_\ell = 1 - \ell / (L_{\max} + 1)$ and lag truncation $L_{\max} = \lfloor 4(N/100)^{2/9} \rfloor$, evaluated with a two-sided $t$-test ($df = N - 1$).
- **Non-Overlapping 28-Day Calendar-Block Bootstrap (`paired_block_bootstrap`):** Partitions chronologically sorted OOF matches into **fixed non-overlapping 28-day calendar blocks** via `block_ids = days_since_start // 28` (`n_boot = 1000`, `seed = 42`), resampling blocks with replacement to compute percentile 95% CIs and centered two-sided bootstrap $p$-values. All docstrings and notebook prose strictly match this fixed-block implementation.

### 4.3 Post-Hoc Draw-Predicting Decision Rule — Option B (`src/eval.py:480-561`, `src/predict.py:215-253`)
Under proper scoring rules, raw calibrated probabilities rarely have $p_D > \max(p_H, p_A)$, causing naive `argmax` to predict draws in only `0.66%` of OOF matches (`0/10` on the `2027-01-30` test slate). To address discrete class prediction **without altering raw probabilities $(p_H, p_D, p_A)$ or any proper scoring rule (RPS, Log Loss, Brier)**, Option B applies a post-processing rule:
$$\hat{y}_{\text{OptB}} = \begin{cases} \text{D} & \text{if } p_D \ge \tau_D \;\land\; |p_H - p_A| \le \tau_m \\ \text{H} & \text{otherwise if } p_H \ge p_A \\ \text{A} & \text{otherwise} \end{cases}$$
- **OOF Tuning (`tune_draw_decision_rule`):** Grid-searched strictly on `MAIN_NO_ELO_LR` walk-forward OOF predictions (`2018/19–2025/26`, $N = 3,040$, actual draws $= 700$ / `23.03%`) maximizing Macro-F1 subject to the accuracy guardrail $\text{acc} \ge \text{acc}_{\text{argmax}} - 0.02$.
- **Frozen Thresholds:** $\tau_D = 0.225$, $\tau_m = 0.14$.

| Decision Rule (`MAIN_NO_ELO_LR`, $N = 3,040$) | OOF Accuracy | OOF Macro-F1 | OOF Draw-F1 | OOF Draws Pred | 2027-01-30 Draws Pred |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive `argmax` (`pred_argmax`)** | `0.5375` | `0.3990` | `0.0083` | `20` (`0.66%`) | `0 / 10` |
| **Option B (`pred_with_draws`, $\tau_D=0.225, \tau_m=0.14$)** | `0.5211` | **`0.4711`** | **`0.2718`** | `617` (`20.30%`) | `2 / 10` (`Man City v Arsenal`, `Newcastle v Brighton`) |

All 1-parameter cost-sensitive draw-scaling experiments have been removed; `outputs/predictions_with_probabilities.csv` retains `p_H`, `p_D`, `p_A`, `p_H_pct`, `p_D_pct`, `p_A_pct`, `pred_argmax`, and `pred_with_draws`.

### 4.4 Venue-Flip Sensitivity (`make_venue_flipped_test`, `src/clean.py:210-224`, `src/predict.py:269-380`)
- Swaps `HomeTeam <-> AwayTeam` on the 10 test fixtures (`match_id = -101..-110`) and recomputes **all** 60 model features from scratch (`P_xg` venue-specific xGD, `P_pagerank`, `P_tm`, `P_mgr`, `P_fans` home stadium capacity & away allocation, `P_weather` host stadium climatology, `P_travel` reversed directed OSRM route & away 14d load, `P_rest`, and `P_elo` home advantage), while holding fitted model weights and `match_date = 2027-01-30` constant.

---

## 5. Known Limitations, Discrepancies & Human Judgment

1. **`P_weather` Negative LOGO Ablation (`outputs/logo_ablation.csv`):** Dropping `P_weather` (7 features) from `CLEAN_NO_ELO_NO_PR_LR` **improves** OOF RPS from `0.201173` to `0.200492` ($\Delta\text{RPS} = -0.000681$, HAC DM $p = 0.0139$, bootstrap $p = 0.0130$). At a 40-day horizon, circular DOY climatology adds variance rather than predictive signal to L2 Logistic Regression.
2. **`P_pagerank` vs. Elo Confound:** `MAIN_NO_ELO_LR` (`0.200786`) beats `CLEAN_NO_ELO_NO_PR_LR` (`0.201173`) by only `-0.000387` (DM $p = 0.206$), confirming that `P_pagerank` provides marginal win/loss-graph redundancy with `P_xg`; `CLEAN_NO_ELO_NO_PR` isolates the pure non-graph signal and still beats `BENCH_ELO_ONLY_LR` (`0.203916`) by `-0.002743`.
3. **Post-`2026-12-21` Unobservable Shocks & Snapshot Lags:** Because of the strict 40-day freeze (`2026-12-21`), injuries/suspensions after Dec 21, January 2027 transfer signings (`P_tm` uses pre-season Transfermarkt snapshot with max date `2026-06-12`), mid-season managerial sackings after Dec 21, FA Cup / European fixture congestion (`P_rest` tracks EPL only), and referee appointments are structurally invisible to the model.
4. **High-Uncertainty Coin-Flip Fixtures (`2027-01-30`):**
   - **`Newcastle v Brighton`:** Sole fixture where `MAIN_NO_ELO_LR` (`p_H=36.0%, p_D=25.9%, p_A=38.1%` $\to$ `A`) disagrees with `CLEAN_NO_ELO_NO_PR_LR` (`H`) and `BENCH_ELO_ONLY_LR` (`H`); Option B flags it as `D`.
   - **`Man City v Arsenal`:** High-entropy match (`p_H=40.5%, p_D=26.9%, p_A=32.7%`, $|p_H - p_A| = 0.078$); Option B flags it as `D`.

---

## Changelog
- **2026-12-18 (Synchronization Pass):** Synchronized `docs/MODEL_TECHNICAL_AUDIT.md` with the current codebase: verified per-source post-`2026-05-24` date audit, added exact per-fold hyperparameters from `outputs/selected_hyperparams.json`, documented OSRM road routing and exact ECE formulas, standardized bootstrap terminology to **non-overlapping 28-day calendar-block bootstrap**, and documented the finalized Option B post-hoc draw decision rule (`pred_with_draws`) after removing the temporary 1-parameter draw-scaling experiment.
