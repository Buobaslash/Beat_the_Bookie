# COMP0036 Final Research Report: Non-Elo Structural & Contextual Forecasting vs. Goal-Based Elo in the English Premier League

**Course:** COMP0036 — Machine Learning and Neural Computing (UCL)  
**Forecast Target:** 10 English Premier League Fixtures on `30 Jan 2027` (Hard Forecast-Freeze Cutoff: `2026-12-21`, $L = 40$ calendar days)  
**Evaluation Window:** 8 Expanding Walk-Forward Seasons (`2018/19–2025/26`, $N = 3,040$ EPL matches, 380 matches/season)  
**Policy Constraints:** Strict Betting-Odds Ban (zero bookmaker odds or implied probabilities), Read-Only `Data_Files/` Immutability, Bit-for-Bit 40-Day Temporal-Leakage Invariance.

---

## 1. Executive Summary & Research Question

**Research Question:** Under a strict **40-day forecast-freeze horizon** ($c(t) = t - 40\,\text{days}$) and a **Strict Betting-Odds Ban**, can a domain-engineered suite of non-Elo structural and contextual features — Expected Goals ($P_{\text{xg}}$), Transfermarkt squad valuations ($P_{\text{tm}}$), time-decayed match-graph PageRank ($P_{\text{pagerank}}$), COVID-decoupled stadium attendance & away-fan travel ($P_{\text{fans}}$), manager tenure & spell performance ($P_{\text{mgr}}$), NASA POWER weather & FAO-56 pitch climatology ($P_{\text{weather}}$), OSRM road travel load ($P_{\text{travel}}$), and EPL schedule rest/congestion ($P_{\text{rest}}$) — outperform a pre-2018-tuned **Goal-Based Elo** benchmark (`BENCH_ELO_ONLY`) across **8 expanding EPL seasons (`2018/19–2025/26`, $N = 3,040$)**?

**Headline Findings (100% Programmatically Verified from `outputs/`):**
1. **Statistically Significant Outperformance Over Goal-Based Elo:** Across both model families, non-Elo models decisively beat matched Goal-Based Elo benchmarks on the primary proper scoring rule (Ordered 3-Class Ranked Probability Score, **RPS**, lower is better):
   - **Linear (`LR`):** `MAIN_NO_ELO_LR` achieves **RPS = 0.200786** (ex-COVID: **0.197782**, LogLoss = **0.9750**, Accuracy = **53.75%**) vs. `BENCH_ELO_ONLY_LR` **RPS = 0.203916** (LogLoss = **0.9816**, Accuracy = **53.03%**): **$\Delta\text{RPS} = -0.003130$** (HAC Diebold–Mariano $t = -2.76$, **$p = 0.0058$**; 28-day moving-block bootstrap 95% CI `$[-0.00536, -0.00088]$`, $p = 0.0070$).
   - **Non-Linear (`GBDT`):** `MAIN_NO_ELO_GBDT` achieves **RPS = 0.201985** vs. `BENCH_ELO_ONLY_GBDT` **RPS = 0.206972**: **$\Delta\text{RPS} = -0.004986$** (DM $t = -3.99$, **$p <0.0001$**; bootstrap $p = 0.0010$).
2. **PageRank Control Proves Non-Rating Structural Signal:** Removing $P_{\text{pagerank}}$ entirely (`CLEAN_NO_ELO_NO_PR`, 50 features, zero Elo and zero graph ratings) still achieves **RPS = 0.201173** in LR (**$\Delta\text{RPS} = -0.002743$** vs. Elo, DM **$p = 0.0159$**) and **RPS = 0.201960** in GBDT (**$\Delta\text{RPS} = -0.005012$** vs. Elo, DM **$p = 0.0001$**). Directly adding PageRank to `CLEAN_NO_ELO_NO_PR_LR` yields only a small, statistically non-significant gain ($\Delta\text{RPS} = -0.000387$, DM $p = 0.2058$).
3. **Why Non-Elo Wins at a 40-Day Horizon:** In our 0-day vs. 40-day horizon diagnostic, Goal-Based Elo suffers statistically significant degradation when frozen 40 days before kickoff (`BENCH_ELO_ONLY_LR`: **$\Delta\text{RPS} = +0.000959$**, DM **$p = 0.0025$**), whereas non-Elo structural models remain invariant (`MAIN_NO_ELO_LR`: **$\Delta\text{RPS} = -0.000167$**, DM $p = 0.8120$). Indeed, standalone Expected Goals ($P_{\text{xg}}$ alone, LR RPS = **0.2021**) already outperforms tuned Goal-Based Elo (**0.2039**).
4. **Official 30 Jan 2027 Model Selection:** Under our pre-registered minimum-OOF-RPS criterion among non-Elo regimes, **`MAIN_NO_ELO_LR`** (8-fold OOF RPS = **0.200786**) is selected to generate `outputs/predictions.csv`, trained strictly on clean supervised seasons `2012/13–2025/26` ($N = 5,320$) with dynamic test-fixture state incorporating all historical matches strictly `< 2026-12-21`.

---

## 2. Data Hygiene & External Source Coverage Audit

Original files in `Data_Files/` remain 100% read-only (verified byte-for-byte via SHA-256 against `Data_Files.zip`), and every cached/output table passes `src.config.assert_no_odds_columns` with zero violations. During `2018/19–2025/26` ($N = 3,040$), the empirical outcome distribution is **H = 43.95%**, **D = 23.03%**, **A = 33.03%**.

| Source / Integrity Pillar | Dataset / Provider | Exact Coverage & Verified Counts | Completeness / Status |
| :--- | :--- | :--- | :--- |
| Core EPL Matches (`epl-training.csv`) | COMP0036 Coursework Data (`Data_Files/`) | 9,981 raw rows → **9,880 clean matches** (2000-08-19 to 2026-05-24, 26 seasons, 46 clubs; 1 blank row idx 5700 + 100 duplicate 2023/24 rows dropped) | 100.0% (0 nulls; SHA-256 `ebed6cb25481456e` matches zip) |
| HC/HF & AC/AF Un-Swap | Raw indices `8841..9980` (`2023/24–2025/26`) | 1,140 rows un-swapped: `HC=5.65`, `HF=10.73`, `AC=4.73`, `AF=11.20` (prior seasons: `HC=6.06`, `HF=11.33`) | Verified before dedup; `C Kavanagh` retained on 2023-10-29 |
| SOT Shift & COVID Window | Opta 2013/14 SOT rule + Closed-Doors Flag | Pre-2013/14 `HST=7.07` → Post-2013/14 `HST=4.77`; COVID closed-doors (`2020-06-17..2021-05-23`): **472** matches | 100% `HST<=HS` & `AST<=AS`; all 16 stats `int64` |
| `P_xg` (Expected Goals) | Understat (`2014/15–2025/26`) + Calibrated FPL/Opta (`2026/27`) + Pre-2018 Poisson Proxy | **4,560** Understat + **140** FPL/Opta (`r=0.9430`, scale `1.0879`) = **4,700** real-xG matches (`2014-08-16..2026-12-06`) | **100.0%** real xG across `2014/15–2026/27` |
| `P_tm` (Squad Valuations) | Transfermarkt Player Valuations (Top-25 EUR sum) | **20/20** 2026/27 clubs covered; window `['2025-07-01', '2026-07-31']`; latest cache date `2026-06-03` | **100.0%** of 2026/27 clubs |
| `P_mgr` (Managers) | Transfermarkt Games (`2012/13–2025/26`) + Wikipedia Dec-2026 + `2026/27` E0 | **13,711** historical TM club-match rows (`2012-08-02..2026-05-24`) + **280** `2026/27` E0 rows across **20/20** clubs | 100.0% of 2026/27 clubs (wiki status: ok) |
| `P_fans` (Attendance & Stadiums) | Transfermarkt R2 + RezaGooner (odds-banned allow-list) + Stadium Eras | **9,880/9,880** EPL matches matched; **87** historical stadium/capacity eras across **46** clubs | **100.0%** (0 missing) |
| `P_weather` (Weather & Pitch) | NASA POWER MERRA-2 Daily Point API + FAO-56 Penman-Monteith $ET_0$ | **509,542** daily rows across **53** stadium coordinate cells (`2000-08-15..2026-12-10`) | 100.0% (0 missing) |
| `P_travel` (Road Travel) | OSRM Public Driving Table API (`46 x 45` directed club matrix) | **2,070** directed stadium pairs (**2,070** real road routes, km & driving hours) | **100.0%** OSRM road coverage |
| `P_rest` (Schedule & Congestion) | EPL Historical Schedule + FPL API `2026/27` Published Schedule | **220** pre-test `2026/27` EPL fixtures across **20/20** clubs (EPL-only; cups excluded) | 100.0% of EPL schedule |
| `P_elo` / `P_pagerank` Ledger | Clean E0 (`2000/01–2025/26`) + Pre-Cutoff `2026/27` E0 + E1 Ledger | **24,612** combined E0+E1 ledger rows (`< 2026-12-21`), including **140** played `2026/27` E0 matches | 100.0% odds-free allow-list |

---

## 3. Methodological Equations & Experimental Design

### 3.1 Forecast-Freeze Temporal Protocol & Feature Isolation
For every match $i$ at date $t_i$, all dynamic historical state features observe strictly events with timestamp $< c(t_i) = t_i - 40\,\text{days}$, batched by calendar date. Three strictly isolated regimes are evaluated across matched `LR` (StandardScaler + L2-regularized Multinomial Logistic Regression) and `GBDT` (`HistGradientBoostingClassifier`):
- **`MAIN_NO_ELO` (54 features):** All 8 non-Elo pillars (`P_weather`, `P_fans`, `P_travel`, `P_rest`, `P_tm`, `P_mgr`, `P_xg`, `P_pagerank`); zero `elo_*` features.
- **`CLEAN_NO_ELO_NO_PR` (50 features):** 7 non-Elo pillars excluding `P_pagerank`; zero `elo_*` and zero `pr_*` features.
- **`BENCH_ELO_ONLY` (6 features):** Only `P_elo` (`elo_home`, `elo_away`, `elo_diff`, `elo_abs_diff`, `elo_mean`, `elo_win_prob_h`).

### 3.2 Core Mathematical Formulations

1. **Goal-Based Elo Benchmark (Hvattum & Arntzen, 2010 — `src/elo.py`):**
   Updated chronologically on the combined E0 + E1 ledger (initial tier means $R_0(\text{E0}) = 1500$, $R_0(\text{E1}) = 1350$, summer mean-reversion $R \leftarrow (1 - r)R + r R_0(\text{tier})$ across off-seasons):
   $$E_H = \frac{1}{1 + 10^{-(R_H + \text{home\_adv} - R_A)/400}}, \qquad K(\Delta g) = k_0 (1 + |\Delta g|)^\lambda, \qquad R_H' = R_H + K(\Delta g)(S_H - E_H)$$
   where $\Delta g = \text{FTHG} - \text{FTAG}$, $S_H \in \{1, 0.5, 0\}$, and $(k_0, \lambda, \text{home\_adv}, r)$ are tuned strictly pre-2018 (`2014/15–2017/18`, $N=1,520$).

2. **NASA POWER Daily Weather, FAO-56 Reference Evapotranspiration ($ET_0$), & Pitch Climatology (`src/data_weather_travel.py`):**
   Daily grass reference evapotranspiration follows FAO-56 Penman–Monteith:
   $$ET_0 = \frac{0.408\,\Delta (R_n - G) + \gamma \frac{900}{T + 273} u_2 (e_s - e_a)}{\Delta + \gamma(1 + 0.34 u_2)}$$
   where $R_n$ is net radiation derived from NASA POWER `ALLSKY_SFC_SW_DWN`, $T = (T_{\min} + T_{\max})/2$, $u_2$ is 2m wind speed, and $(e_s - e_a)$ is vapour pressure deficit from `RH2M`. A 72-hour rolling net water balance $W_{72}(d) = \sum_{j=0}^{2} (P_{d-j} - ET_{0,d-j})$ defines historical wet-pitch events (`heavy_pitch`: $W_{72} > 10\,\text{mm}$ or 72h rain $> 15\,\text{mm}$). Because 40-day weather forecasts have no skill, target-day features use **expanding prior-years climatology** within a $\pm 15$ day-of-year window (strictly from calendar years $< \text{year}(c(t_i))$), paired with club-level exponentially decayed wet-pitch point-rate resilience (`wet_resil_home`, `wet_resil_away`, `wet_resil_diff`).

3. **Attendance Proportion Trend & COVID OOD Decoupling (`src/data_fans_rest.py`):**
   For each club's pre-cutoff open-doors home matches, capacity utilization $u_k = \text{clip}(\text{att}_k / \text{cap}_k, 0, 1.05)$ is summarized via calendar-decayed EWMA and damped linear trend, producing open-doors expected utilization $\hat{u}_i$, expected attendance $\hat{A}_i = \hat{u}_i \cdot \text{cap}_i$, and away-fan allocation $\hat{A}_i^{\text{away}}$ (regulated EPL 3,000 / 10% cap modulated by OSRM road distance). During behind-closed-doors matches (`is_closed_doors = 1`, `2020-06-17..2021-05-23`), setting raw attendance to $0$ induces a $\approx -25\,\sigma$ out-of-distribution spike under pre-COVID `StandardScaler`. **COVID decoupling** retains open-doors counterfactual expectations in the continuous features (`decoupled_cap_util`, `decoupled_log_att`, `decoupled_away_share`, `decoupled_away_share_x_dist`, keeping post-scaling $\max |z| \le 4.0$) while isolating the empty-stadium shock in the binary `is_closed_doors` indicator.

4. **Calendar-Decayed Expected Goals ($P_{\text{xg}}$) & Dual Time-Decay Weighting (`src/data_xg_pagerank.py`, `src/models.py`):**
   Real Understat xG (`2014/15–2025/26`) and overlap-calibrated FPL/Opta xG (`2026/27`, scale `1.08791`, team $r = 0.94298$) provide 100% real-xG coverage across all 8 evaluation folds and `2026/27`; earlier seasons (`2012/13–2013/14`) use a strictly pre-2018 `PoissonRegressor` proxy on SOT-harmonized match statistics. Team offensive/defensive xG states use calendar-day exponential decay with half-life $h_{\text{feat}} \in \{60, 120, 180, 365\}$ days:
   $$w_k(t) = 2^{-(t - t_k) / h_{\text{feat}}}, \qquad \widehat{\text{xGF}}(t) = \frac{\sum_{t_k < c(t)} w_k(t)\,\text{xGF}_k}{\sum_{t_k < c(t)} w_k(t)}$$
   Supervised model fitting additionally evaluates training-sample decay weights $v_j = 2^{-(t_{\text{ref}} - t_j)/H_{\text{sample}}}$ for $H_{\text{sample}} \in \{730, 1460, \infty\}$ days via inner expanding-season CV.

5. **Time-Decayed Match-Graph PageRank (`src/data_xg_pagerank.py`):**
   Over a 365-day pre-cutoff directed club graph, each historical match $(u, v)$ adds directed edge mass from loser to winner (or split equally on draws) weighted by $e^{-(c(t) - t_k)/\tau}$ ($\tau = 180\,\text{days}$). Stationary club ratings $\pi$ solve power iteration with damping $d = 0.85$ and teleportation $\frac{1-d}{N}\mathbf{1}$ to tolerance $10^{-9}$.

6. **Ordered 3-Class Ranked Probability Score, HAC Diebold–Mariano, & 28-Day Block Bootstrap (`src/eval.py`):**
   With outcome ordering $H \prec D \prec A$ ($y \in \{0, 1, 2\}$) and predicted probabilities $p = (p_H, p_D, p_A)$:
   $$\text{RPS}(y, p) = \frac{1}{2}\left[\big(p_H - \mathbb{I}(y = 0)\big)^2 + \big(p_H + p_D - \mathbb{I}(y \le 1)\big)^2\right]$$
   Loss differentials $d_i = L(A)_i - L(B)_i$ are tested via the **Diebold–Mariano statistic** using Newey–West Bartlett HAC long-run variance ($\text{max\_lag} = \lfloor 4(N/100)^{2/9} \rfloor = 8$ for $N=3,040$), complemented by a **28-day chronological moving-block paired bootstrap** (84 calendar blocks, 1,000 replicates) to account for within-month schedule correlation.

---

## 4. Walk-Forward Validation Results & Statistical Significance

### Table 1: 8-Fold Expanding Walk-Forward Model Comparison (`2018/19–2025/26`, $N = 3,040$, 40-Day Lead)

| Model | Regime | Family | Feat. | RPS ↓ | RPS ex-COVID ↓ | LogLoss ↓ | Ignorance (bits) ↓ | Brier ↓ | Acc ↑ | Macro-F1 ↑ | Draw AUC ↑ | ECE ↓ | ΔRPS vs Elo ↓ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MAIN_NO_ELO_LR` | MAIN_NO_ELO | LR | 54 | 0.200786 | 0.197782 | 0.9750 | 1.4066 | 0.5779 | 53.75% | 0.3990 | 0.5614 | 0.0273 | -0.003130 |
| `CLEAN_NO_ELO_NO_PR_LR` | CLEAN_NO_ELO_NO_PR | LR | 50 | 0.201173 | 0.198386 | 0.9757 | 1.4077 | 0.5784 | 53.45% | 0.3959 | 0.5651 | 0.0277 | -0.002743 |
| `BENCH_ELO_ONLY_LR` | BENCH_ELO_ONLY | LR | 6 | 0.203916 | 0.201041 | 0.9816 | 1.4162 | 0.5833 | 53.03% | 0.3884 | 0.5695 | 0.0152 | +0.000000 |
| `MAIN_NO_ELO_GBDT` | MAIN_NO_ELO | GBDT | 54 | 0.201985 | 0.199023 | 0.9820 | 1.4168 | 0.5810 | 53.42% | 0.4167 | 0.5612 | 0.0214 | -0.004986 |
| `CLEAN_NO_ELO_NO_PR_GBDT` | CLEAN_NO_ELO_NO_PR | GBDT | 50 | 0.201960 | 0.199691 | 0.9794 | 1.4130 | 0.5799 | 53.59% | 0.4162 | 0.5723 | 0.0263 | -0.005012 |
| `BENCH_ELO_ONLY_GBDT` | BENCH_ELO_ONLY | GBDT | 6 | 0.206972 | 0.203391 | 0.9946 | 1.4349 | 0.5911 | 52.60% | 0.3945 | 0.5516 | 0.0199 | +0.000000 |
| `FRQ` | BASELINE | FRQ | 0 | 0.234209 | 0.232542 | 1.0672 | 1.5397 | 0.6459 | 43.95% | 0.2035 | 0.4736 | 0.0112 | — |
| `UNI` | BASELINE | UNI | 0 | 0.239401 | 0.239119 | 1.0986 | 1.5850 | 0.6667 | 43.95% | 0.2035 | 0.5000 | 0.1061 | — |

### Table 2: Pairwise Diebold–Mariano (HAC) & 28-Day Moving-Block Bootstrap Significance Tests ($N = 3,040$)

| Comparison (Model A vs Model B) | Metric | Mean A | Mean B | Δ (A − B) | DM t-stat | DM p-val | 95% Block Boot CI (84 blocks) | Boot p-val |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `MAIN_NO_ELO_LR` vs `BENCH_ELO_ONLY_LR` | rps | 0.20079 | 0.20392 | -0.003130 | -2.762 | 0.0058 | [-0.00536, -0.00088] | 0.0070 |
| `MAIN_NO_ELO_LR` vs `BENCH_ELO_ONLY_LR` | log_loss | 0.97501 | 0.98163 | -0.006620 | -1.675 | 0.0940 | [-0.01424, +0.00045] | 0.0809 |
| `CLEAN_NO_ELO_NO_PR_LR` vs `BENCH_ELO_ONLY_LR` | rps | 0.20117 | 0.20392 | -0.002743 | -2.412 | 0.0159 | [-0.00483, -0.00058] | 0.0160 |
| `CLEAN_NO_ELO_NO_PR_LR` vs `BENCH_ELO_ONLY_LR` | log_loss | 0.97573 | 0.98163 | -0.005896 | -1.512 | 0.1306 | [-0.01301, +0.00090] | 0.1009 |
| `MAIN_NO_ELO_LR` vs `CLEAN_NO_ELO_NO_PR_LR` | rps | 0.20079 | 0.20117 | -0.000387 | -1.265 | 0.2058 | [-0.00098, +0.00021] | 0.2248 |
| `MAIN_NO_ELO_GBDT` vs `BENCH_ELO_ONLY_GBDT` | rps | 0.20199 | 0.20697 | -0.004986 | -3.992 | <0.0001 | [-0.00745, -0.00248] | 0.0010 |
| `MAIN_NO_ELO_GBDT` vs `BENCH_ELO_ONLY_GBDT` | log_loss | 0.98204 | 0.99462 | -0.012576 | -2.700 | 0.0070 | [-0.02218, -0.00347] | 0.0080 |
| `CLEAN_NO_ELO_NO_PR_GBDT` vs `BENCH_ELO_ONLY_GBDT` | rps | 0.20196 | 0.20697 | -0.005012 | -3.860 | 0.0001 | [-0.00764, -0.00243] | 0.0010 |
| `CLEAN_NO_ELO_NO_PR_GBDT` vs `BENCH_ELO_ONLY_GBDT` | log_loss | 0.97942 | 0.99462 | -0.015201 | -3.194 | 0.0014 | [-0.02540, -0.00480] | 0.0030 |
| `MAIN_NO_ELO_GBDT` vs `CLEAN_NO_ELO_NO_PR_GBDT` | rps | 0.20199 | 0.20196 | +0.000025 | +0.040 | 0.9680 | [-0.00114, +0.00122] | 0.9670 |
| `MAIN_NO_ELO_LR` vs `MAIN_NO_ELO_GBDT` | rps | 0.20079 | 0.20199 | -0.001199 | -1.435 | 0.1514 | [-0.00281, +0.00031] | 0.1399 |
| `MAIN_NO_ELO_LR` vs `FRQ` | rps | 0.20079 | 0.23421 | -0.033423 | -13.088 | <0.0001 | [-0.03804, -0.02900] | 0.0010 |
| `BENCH_ELO_ONLY_LR` vs `FRQ` | rps | 0.20392 | 0.23421 | -0.030292 | -12.689 | <0.0001 | [-0.03499, -0.02557] | 0.0010 |

![Model Comparison RPS and Bootstrap CIs](../outputs/figures/fig1_model_comparison_rps.png)

### Table 3: Forecast Horizon Degradation Diagnostic (0-Day vs. 40-Day Freeze Cutoff, $N = 3,040$)

| Model | RPS (0d) | RPS (40d) | ΔRPS (40d−0d) | LogLoss (0d) | LogLoss (40d) | ΔLogLoss | Acc (0d) | Acc (40d) | DM t | DM p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MAIN_NO_ELO_LR` | 0.200954 | 0.200786 | -0.000167 | 0.9762 | 0.9750 | -0.0012 | 53.39% | 53.75% | -0.238 | 0.8120 |
| `MAIN_NO_ELO_GBDT` | 0.202280 | 0.201985 | -0.000295 | 0.9832 | 0.9820 | -0.0011 | 53.59% | 53.42% | -0.333 | 0.7391 |
| `CLEAN_NO_ELO_NO_PR_LR` | 0.201035 | 0.201173 | +0.000138 | 0.9757 | 0.9757 | -0.0000 | 53.91% | 53.45% | +0.201 | 0.8407 |
| `CLEAN_NO_ELO_NO_PR_GBDT` | 0.201612 | 0.201960 | +0.000348 | 0.9801 | 0.9794 | -0.0007 | 54.14% | 53.59% | +0.408 | 0.6830 |
| `BENCH_ELO_ONLY_LR` | 0.202957 | 0.203916 | +0.000959 | 0.9789 | 0.9816 | +0.0028 | 53.59% | 53.03% | +3.021 | 0.0025 |
| `BENCH_ELO_ONLY_GBDT` | 0.205990 | 0.206972 | +0.000982 | 0.9909 | 0.9946 | +0.0037 | 52.66% | 52.60% | +1.761 | 0.0783 |

Crucially, `BENCH_ELO_ONLY_LR` loses **+0.96 $\times 10^{-3}$ RPS** ($p = 0.0025$) and **+0.0028 LogLoss** when forced to forecast 40 days ahead rather than match-day (`0d`), because Elo relies heavily on recent goal-result updates that become stale over a 6-week freeze. Conversely, both `MAIN_NO_ELO` and `CLEAN_NO_ELO_NO_PR` show statistically negligible horizon drift ($p \ge 0.68$) because underlying expected-goal creation/concession rates and squad valuations reflect persistent structural team quality.

---

## 5. Ablations, Feature Importance & Calibration

### Table 4: Leave-One-Group-Out (LOGO) Ablation (`ablated - full`, Positive = Pillar Helps)

| Model | Removed Pillar | k Rem. | Full RPS | Ablated RPS | LOGO ΔRPS | ΔLogLoss | DM t | DM p | 95% Boot CI |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `MAIN_NO_ELO_LR` | `P_xg` | 10 | 0.20079 | 0.20416 | +0.003374 | +0.00940 | +3.69 | 0.0002 | [+0.00166, +0.00493] |
| `MAIN_NO_ELO_LR` | `P_pagerank` | 4 | 0.20079 | 0.20117 | +0.000387 | +0.00072 | +1.27 | 0.2058 | [-0.00021, +0.00098] |
| `MAIN_NO_ELO_LR` | `P_tm` | 4 | 0.20079 | 0.20103 | +0.000246 | +0.00082 | +0.67 | 0.5036 | [-0.00046, +0.00093] |
| `MAIN_NO_ELO_LR` | `P_rest` | 9 | 0.20079 | 0.20078 | -0.000011 | -0.00024 | -0.03 | 0.9779 | [-0.00081, +0.00075] |
| `MAIN_NO_ELO_LR` | `P_travel` | 6 | 0.20079 | 0.20068 | -0.000111 | -0.00048 | -0.95 | 0.3419 | [-0.00031, +0.00008] |
| `MAIN_NO_ELO_LR` | `P_mgr` | 9 | 0.20079 | 0.20052 | -0.000266 | -0.00209 | -0.87 | 0.3839 | [-0.00079, +0.00024] |
| `MAIN_NO_ELO_LR` | `P_fans` | 5 | 0.20079 | 0.20048 | -0.000308 | -0.00081 | -1.03 | 0.3042 | [-0.00089, +0.00029] |
| `MAIN_NO_ELO_LR` | `P_weather` | 7 | 0.20079 | 0.20016 | -0.000623 | -0.00191 | -2.30 | 0.0213 | [-0.00119, -0.00013] |
| `MAIN_NO_ELO_GBDT` | `P_xg` | 10 | 0.20199 | 0.20551 | +0.003522 | +0.01126 | +3.69 | 0.0002 | [+0.00173, +0.00528] |
| `MAIN_NO_ELO_GBDT` | `P_fans` | 5 | 0.20199 | 0.20314 | +0.001152 | +0.00397 | +3.55 | 0.0004 | [+0.00061, +0.00175] |
| `MAIN_NO_ELO_GBDT` | `P_pagerank` | 4 | 0.20199 | 0.20266 | +0.000672 | +0.00147 | +1.40 | 0.1624 | [-0.00022, +0.00160] |
| `MAIN_NO_ELO_GBDT` | `P_tm` | 4 | 0.20199 | 0.20234 | +0.000355 | +0.00089 | +0.70 | 0.4842 | [-0.00066, +0.00136] |
| `MAIN_NO_ELO_GBDT` | `P_mgr` | 9 | 0.20199 | 0.20221 | +0.000223 | +0.00002 | +0.64 | 0.5210 | [-0.00045, +0.00084] |
| `MAIN_NO_ELO_GBDT` | `P_rest` | 9 | 0.20199 | 0.20217 | +0.000187 | +0.00086 | +0.72 | 0.4692 | [-0.00031, +0.00068] |
| `MAIN_NO_ELO_GBDT` | `P_weather` | 7 | 0.20199 | 0.20200 | +0.000013 | +0.00020 | +0.04 | 0.9716 | [-0.00069, +0.00067] |
| `MAIN_NO_ELO_GBDT` | `P_travel` | 6 | 0.20199 | 0.20190 | -0.000082 | -0.00083 | -0.48 | 0.6313 | [-0.00041, +0.00022] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_xg` | 10 | 0.20117 | 0.20861 | +0.007436 | +0.02136 | +6.15 | <0.0001 | [+0.00514, +0.00941] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_tm` | 4 | 0.20117 | 0.20178 | +0.000610 | +0.00153 | +1.37 | 0.1721 | [-0.00020, +0.00138] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_rest` | 9 | 0.20117 | 0.20111 | -0.000059 | -0.00035 | -0.15 | 0.8777 | [-0.00085, +0.00071] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_travel` | 6 | 0.20117 | 0.20107 | -0.000100 | -0.00043 | -0.83 | 0.4068 | [-0.00032, +0.00010] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_fans` | 5 | 0.20117 | 0.20082 | -0.000350 | -0.00093 | -1.13 | 0.2568 | [-0.00094, +0.00026] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_mgr` | 9 | 0.20117 | 0.20082 | -0.000355 | -0.00243 | -1.22 | 0.2214 | [-0.00084, +0.00012] |
| `CLEAN_NO_ELO_NO_PR_LR` | `P_weather` | 7 | 0.20117 | 0.20049 | -0.000681 | -0.00205 | -2.46 | 0.0139 | [-0.00127, -0.00016] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_xg` | 10 | 0.20196 | 0.20885 | +0.006888 | +0.02084 | +5.65 | <0.0001 | [+0.00439, +0.00922] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_fans` | 5 | 0.20196 | 0.20293 | +0.000970 | +0.00387 | +2.67 | 0.0076 | [+0.00034, +0.00160] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_mgr` | 9 | 0.20196 | 0.20210 | +0.000144 | +0.00046 | +0.39 | 0.6954 | [-0.00062, +0.00087] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_rest` | 9 | 0.20196 | 0.20206 | +0.000104 | +0.00024 | +0.41 | 0.6840 | [-0.00032, +0.00052] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_weather` | 7 | 0.20196 | 0.20177 | -0.000194 | +0.00011 | -0.52 | 0.6061 | [-0.00095, +0.00046] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_travel` | 6 | 0.20196 | 0.20174 | -0.000219 | -0.00090 | -1.19 | 0.2338 | [-0.00059, +0.00011] |
| `CLEAN_NO_ELO_NO_PR_GBDT` | `P_tm` | 4 | 0.20196 | 0.20159 | -0.000371 | -0.00139 | -0.61 | 0.5415 | [-0.00157, +0.00085] |

### Table 5: Single-Group Standalone Predictive Strength (Each Pillar Alone vs. `P_elo` & `FRQ`)

| Family | Pillar | Feat. | RPS ↓ | LogLoss ↓ | Brier ↓ | Acc ↑ | ECE ↓ | ΔRPS vs FRQ | ΔRPS vs Elo | DM p vs FRQ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | `P_xg` | 10 | 0.202063 | 0.9768 | 0.5796 | 52.89% | 0.0327 | -0.03215 | -0.00185 | <0.0001 |
| LR | `P_elo` | 6 | 0.203916 | 0.9816 | 0.5833 | 53.03% | 0.0152 | -0.03029 | +0.00000 | <0.0001 |
| LR | `P_pagerank` | 4 | 0.205522 | 0.9877 | 0.5878 | 52.83% | 0.0157 | -0.02869 | +0.00161 | <0.0001 |
| LR | `P_tm` | 4 | 0.207779 | 0.9938 | 0.5916 | 52.70% | 0.0197 | -0.02643 | +0.00386 | <0.0001 |
| LR | `P_mgr` | 9 | 0.220232 | 1.0305 | 0.6180 | 48.91% | 0.0113 | -0.01398 | +0.01632 | <0.0001 |
| LR | `P_fans` | 5 | 0.226502 | 1.0462 | 0.6300 | 45.53% | 0.0437 | -0.00771 | +0.02259 | <0.0001 |
| LR | `P_rest` | 9 | 0.233376 | 1.0659 | 0.6447 | 44.05% | 0.0161 | -0.00083 | +0.02946 | 0.1760 |
| LR | `P_weather` | 7 | 0.233758 | 1.0656 | 0.6448 | 43.52% | 0.0267 | -0.00045 | +0.02984 | 0.4070 |
| LR | `P_travel` | 6 | 0.234306 | 1.0680 | 0.6464 | 43.95% | 0.0144 | +0.00010 | +0.03039 | 0.6380 |
| GBDT | `P_xg` | 10 | 0.204145 | 0.9868 | 0.5856 | 53.16% | 0.0271 | -0.03006 | -0.00283 | <0.0001 |
| GBDT | `P_elo` | 6 | 0.206972 | 0.9946 | 0.5911 | 52.60% | 0.0199 | -0.02724 | +0.00000 | <0.0001 |
| GBDT | `P_pagerank` | 4 | 0.207859 | 0.9987 | 0.5939 | 52.89% | 0.0206 | -0.02635 | +0.00089 | <0.0001 |
| GBDT | `P_tm` | 4 | 0.209335 | 1.0040 | 0.5966 | 52.63% | 0.0317 | -0.02487 | +0.00236 | <0.0001 |
| GBDT | `P_fans` | 5 | 0.223766 | 1.0405 | 0.6252 | 47.57% | 0.0253 | -0.01044 | +0.01679 | <0.0001 |
| GBDT | `P_mgr` | 9 | 0.225876 | 1.0463 | 0.6299 | 46.35% | 0.0192 | -0.00833 | +0.01890 | <0.0001 |
| GBDT | `P_rest` | 9 | 0.234172 | 1.0684 | 0.6464 | 43.95% | 0.0143 | -0.00004 | +0.02720 | 0.9617 |
| GBDT | `P_weather` | 7 | 0.234226 | 1.0689 | 0.6465 | 43.36% | 0.0303 | +0.00002 | +0.02725 | 0.9858 |
| GBDT | `P_travel` | 6 | 0.234345 | 1.0679 | 0.6462 | 43.59% | 0.0175 | +0.00014 | +0.02737 | 0.8265 |

![LOGO Ablation and Single-Pillar Ranking](../outputs/figures/fig2_logo_ablation.png)

**Attribution Takeaways:**
- **`P_xg` is the dominant individual and marginal driver:** Removing `P_xg` degrades `MAIN_NO_ELO_LR` by **$\Delta\text{RPS} = +0.00337$** ($p = 0.0002$) and `MAIN_NO_ELO_GBDT` by **$+0.00352$** ($p = 0.0002$). Standalone `P_xg` alone (**LR RPS = 0.2021**) beats tuned Goal-Based Elo (**0.2039**).
- **Strong collinear backing pillars (`P_pagerank`, `P_tm`, `P_mgr`, `P_fans`):** Alone, `P_pagerank` (LR RPS **0.2055**), `P_tm` (**0.2078**), `P_mgr` (**0.2202**), and `P_fans` (**0.2265**) all beat `FRQ` (**0.2342**) with $p < 10^{-7}$. Under `GBDT`, removing `P_fans` causes a significant degradation (**$\Delta\text{RPS} = +0.00115$**, $p = 0.0004$), showing non-linear crowd/venue interaction signal.
- **Weak/noisy environmental pillars in linear models:** `P_weather`, `P_travel`, and `P_rest` exhibit near-baseline standalone RPS (`0.233–0.234`); removing `P_weather` from `MAIN_NO_ELO_LR` slightly improves RPS (**$\Delta\text{RPS} = -0.00062$**, $p = 0.0213$), indicating mild linear variance from climatology covariates (which L2 regularization largely dampens).

### Table 6: Top-15 Feature Importances (Exact Linear Mean `|SHAP|` & OOF Permutation $\Delta\text{RPS}$)

| Rank | MAIN_NO_ELO_LR Feature | Group | |SHAP| | Perm ΔRPS | CLEAN_NO_ELO_NO_PR_LR Feature | Group | |SHAP| | Perm ΔRPS |
| ---: | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| 1 | `tm_log_away` | `P_tm` | 0.0568 | +0.00070 | `tm_log_diff` | `P_tm` | 0.0667 | +0.00252 |
| 2 | `venue_xgd_diff` | `P_xg` | 0.0550 | +0.00215 | `tm_log_away` | `P_tm` | 0.0652 | +0.00101 |
| 3 | `tm_log_diff` | `P_tm` | 0.0515 | +0.00153 | `venue_xgd_diff` | `P_xg` | 0.0579 | +0.00282 |
| 4 | `pr_diff` | `P_pagerank` | 0.0397 | +0.00123 | `xgf_ewm_home` | `P_xg` | 0.0421 | +0.00314 |
| 5 | `clim_heavy_pitch_prob` | `P_weather` | 0.0388 | +0.00001 | `clim_heavy_pitch_prob` | `P_weather` | 0.0389 | +0.00002 |
| 6 | `xgd_ewm_abs_diff` | `P_xg` | 0.0388 | +0.00033 | `xgd_ewm_diff` | `P_xg` | 0.0382 | +0.00163 |
| 7 | `pr_home` | `P_pagerank` | 0.0369 | +0.00112 | `xgd_ewm_abs_diff` | `P_xg` | 0.0341 | +0.00031 |
| 8 | `pr_away` | `P_pagerank` | 0.0321 | +0.00022 | `xgf_ewm_away` | `P_xg` | 0.0328 | +0.00052 |
| 9 | `xgf_ewm_home` | `P_xg` | 0.0320 | +0.00222 | `xgd_ewm_home` | `P_xg` | 0.0302 | +0.00132 |
| 10 | `tm_abs_log_diff` | `P_tm` | 0.0315 | +0.00016 | `decoupled_away_share_x_dist` | `P_fans` | 0.0297 | +0.00036 |
| 11 | `decoupled_away_share_x_dist` | `P_fans` | 0.0292 | +0.00032 | `clim_rain_72h` | `P_weather` | 0.0285 | +0.00022 |
| 12 | `xgd_ewm_diff` | `P_xg` | 0.0287 | +0.00094 | `tm_log_home` | `P_tm` | 0.0282 | +0.00064 |
| 13 | `clim_rain_72h` | `P_weather` | 0.0275 | +0.00021 | `tm_abs_log_diff` | `P_tm` | 0.0279 | +0.00015 |
| 14 | `mgr_days_home` | `P_mgr` | 0.0247 | +0.00010 | `xgd_ewm_away` | `P_xg` | 0.0243 | +0.00038 |
| 15 | `short_rest_home` | `P_rest` | 0.0229 | +0.00042 | `decoupled_cap_util` | `P_fans` | 0.0232 | -0.00000 |

![Top-15 Feature Importances SHAP and Permutation](../outputs/figures/fig3_shap_importance.png)

### Calibration & Temporal Stability

Across all 3,040 OOF matches, `MAIN_NO_ELO_LR` achieves superior overall Brier score (**0.5779** vs. `BENCH_ELO_ONLY_LR` **0.5833**), with per-class 10-bin ECEs of **$H = 0.034$**, **$D = 0.021$**, **$A = 0.029$** (top-label ECE = **0.0273** vs. Elo **0.0152**).

![Three-Class Reliability Diagrams with Wilson 95% CIs](../outputs/figures/fig4_calibration_curves.png)

### Table 7: Season-by-Season Stability (`2018/19–2025/26`, 380 Matches/Season)

| Season (380 matches) | Main LR RPS | Clean LR RPS | Elo LR RPS | Main GBDT RPS | FRQ RPS | Main LR Acc | Elo LR Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2018/19 | 0.1855 | 0.1860 | 0.1886 | 0.1899 | 0.2375 | 58.9% | 59.7% |
| 2019/20 | 0.2008 | 0.2005 | 0.2016 | 0.1995 | 0.2299 | 53.2% | 52.4% |
| 2020/21 (COVID Closed Doors) | 0.2218 | 0.2207 | 0.2240 | 0.2227 | 0.2459 | 48.7% | 51.6% |
| 2021/22 | 0.1959 | 0.1961 | 0.1965 | 0.1978 | 0.2351 | 54.5% | 53.2% |
| 2022/23 | 0.2029 | 0.2046 | 0.2056 | 0.2048 | 0.2283 | 52.6% | 53.4% |
| 2023/24 | 0.1891 | 0.1897 | 0.1922 | 0.1909 | 0.2338 | 57.9% | 55.5% |
| 2024/25 | 0.1998 | 0.2011 | 0.2082 | 0.1998 | 0.2355 | 55.0% | 52.9% |
| 2025/26 | 0.2104 | 0.2107 | 0.2146 | 0.2104 | 0.2276 | 49.2% | 45.5% |
| **8-Season Overall (N=3,040)** | **0.2008** | **0.2012** | **0.2039** | **0.2020** | **0.2342** | **53.8%** | **53.0%** |

![Season Stability and 0d vs 40d Horizon Degradation](../outputs/figures/fig5_season_stability.png)

---

## 6. Pre-2018 Elo Benchmark Calibration & Inner-CV Hyperparameters

### Table 8a: Pre-2018 Goal-Based Elo Grid Search Top-8 (`2014/15–2017/18`, $N = 1,520$, 144 Combinations)

| Rank | k₀ | λ | Home Adv | Revert Rate | Pre-2018 RPS ↓ | LogLoss ↓ | Brier ↓ | Acc ↑ | ECE ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (Selected) | 8 | 0.5 | 80 | 0.1 | 0.199603 | 0.98470 | 0.58524 | 52.70% | 0.0129 |
| 2 | 8 | 0.75 | 80 | 0.1 | 0.199618 | 0.98454 | 0.58495 | 52.83% | 0.0159 |
| 3 | 8 | 0.5 | 60 | 0.1 | 0.199632 | 0.98475 | 0.58527 | 52.89% | 0.0142 |
| 4 | 8 | 0.75 | 60 | 0.1 | 0.199653 | 0.98460 | 0.58498 | 52.76% | 0.0140 |
| 5 | 8 | 0.5 | 40 | 0.1 | 0.199662 | 0.98479 | 0.58530 | 52.89% | 0.0125 |
| 6 | 8 | 0.75 | 40 | 0.1 | 0.199690 | 0.98465 | 0.58501 | 52.83% | 0.0121 |
| 7 | 8 | 0.5 | 80 | 0.2 | 0.199690 | 0.98467 | 0.58514 | 52.89% | 0.0147 |
| 8 | 8 | 0.5 | 60 | 0.2 | 0.199726 | 0.98474 | 0.58518 | 52.76% | 0.0115 |

### Table 8b: Outer-Fold Consensus Hyperparameters Selected Strictly via Inner Expanding-Season CV

| Model | Feat. | Consensus h_feat | Consensus H_sample | Consensus Model Hyperparams | 8-Fold OOF RPS |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `MAIN_NO_ELO_LR` | 54 | 60d | ∞ (uniform) | `C=0.01` | 0.200786 |
| `MAIN_NO_ELO_GBDT` | 54 | 120d | ∞ (uniform) | `max_depth=2`, `min_samples_leaf=40`, `l2_regularization=30.0` | 0.201985 |
| `CLEAN_NO_ELO_NO_PR_LR` | 50 | 60d | ∞ (uniform) | `C=0.01` | 0.201173 |
| `CLEAN_NO_ELO_NO_PR_GBDT` | 50 | 120d | ∞ (uniform) | `max_depth=2`, `min_samples_leaf=20`, `l2_regularization=10.0` | 0.201960 |
| `BENCH_ELO_ONLY_LR` | 6 | — (Elo) | ∞ (uniform) | `C=0.01` | 0.203916 |
| `BENCH_ELO_ONLY_GBDT` | 6 | — (Elo) | ∞ (uniform) | `max_depth=2`, `min_samples_leaf=20`, `l2_regularization=30.0` | 0.206972 |

---

## 7. Official 30 Jan 2027 Predictions & Venue-Flip Sensitivity

Model weights for `30 Jan 2027` are fitted strictly on clean supervised EPL history (`2012/13..2025/26`, $N = 5,320$, max supervised match date `2026-05-24`), while test-fixture dynamic state incorporates all historical results strictly `< 2026-12-21` (140 played `2026/27` E0 matches, 4,700 real-xG matches, and December 2026 manager spells).

### Table 9: Official 10-Match Submission (`outputs/predictions.csv`, Selected Model: `MAIN_NO_ELO_LR`) & Cross-Model Probabilities

| # | Date | HomeTeam | AwayTeam | Official FTR | MAIN_NO_ELO_LR (H/D/A) | CLEAN_LR (H/D/A, Pick) | MAIN_GBDT (H/D/A, Pick) | BENCH_ELO_LR (H/D/A, Pick) | Home Stadium | Fc. Att. (% Cap) |
| ---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | ---: |
| 1 | 30 Jan 27 | Bournemouth | Fulham | **H** | 0.516 / 0.330 / 0.154 | 0.510 / 0.335 / 0.155 (H) | 0.495 / 0.363 / 0.142 (H) | 0.522 / 0.258 / 0.220 (H) | Vitality Stadium | 11,119 (98.3%) |
| 2 | 30 Jan 27 | Aston Villa | Ipswich Town | **H** | 0.741 / 0.146 / 0.113 | 0.739 / 0.148 / 0.113 (H) | 0.723 / 0.158 / 0.119 (H) | 0.675 / 0.186 / 0.139 (H) | Villa Park | 42,256 (99.1%) |
| 3 | 30 Jan 27 | Brentford | Man United | **H** | 0.472 / 0.253 / 0.275 | 0.450 / 0.247 / 0.302 (H) | 0.493 / 0.287 / 0.220 (H) | 0.463 / 0.282 / 0.255 (H) | Gtech Community Stadium | 17,065 (98.9%) |
| 4 | 30 Jan 27 | Chelsea | Nottingham Forest | **H** | 0.461 / 0.252 / 0.287 | 0.480 / 0.247 / 0.273 (H) | 0.462 / 0.282 / 0.255 (H) | 0.520 / 0.258 / 0.221 (H) | Stamford Bridge | 39,375 (97.6%) |
| 5 | 30 Jan 27 | Coventry | Leeds | **A** | 0.212 / 0.187 / 0.601 | 0.210 / 0.191 / 0.599 (A) | 0.207 / 0.181 / 0.612 (A) | 0.300 / 0.264 / 0.435 (A) | Coventry Building Society Arena | 30,712 (94.2%) |
| 6 | 30 Jan 27 | Hull | Crystal Palace | **A** | 0.371 / 0.188 / 0.442 | 0.307 / 0.189 / 0.504 (A) | 0.367 / 0.259 / 0.374 (A) | 0.326 / 0.280 / 0.394 (A) | MKM Stadium | 24,072 (94.1%) |
| 7 | 30 Jan 27 | Liverpool | Everton | **H** | 0.592 / 0.252 / 0.156 | 0.579 / 0.261 / 0.161 (H) | 0.641 / 0.228 / 0.131 (H) | 0.657 / 0.196 / 0.147 (H) | Anfield | 60,027 (98.0%) |
| 8 | 30 Jan 27 | Man City | Arsenal | **H** | 0.405 / 0.269 / 0.327 | 0.407 / 0.268 / 0.325 (H) | 0.400 / 0.333 / 0.268 (H) | 0.442 / 0.281 / 0.277 (H) | Etihad Stadium | 54,309 (88.4%) |
| 9 | 30 Jan 27 | Newcastle | Brighton | **A** | 0.360 / 0.259 / 0.381 | 0.409 / 0.244 / 0.346 (H) | 0.316 / 0.323 / 0.361 (A) | 0.387 / 0.286 / 0.327 (H) | St James' Park | 51,726 (98.9%) |
| 10 | 30 Jan 27 | Tottenham | Sunderland | **H** | 0.590 / 0.188 / 0.222 | 0.619 / 0.191 / 0.190 (H) | 0.573 / 0.212 / 0.215 (H) | 0.518 / 0.259 / 0.223 (H) | Tottenham Hotspur Stadium | 60,839 (96.8%) |

### Table 10: Dual-Scenario Counterfactual Venue-Flip Sensitivity (All 20 Rows; ★ = 4 Highlighted Fixtures)

Reversing home and away assignments across all 10 fixtures quantifies how structural home advantage, stadium capacity/crowd share, and road travel alter match probabilities. Across the **4 highlighted fixtures**:
- **Aston Villa vs. Ipswich Town** (`Villa Park` cap 42,657, 99.1% ↔ `Portman Road` cap 30,056, 97.0%; 242.6 km): `MAIN_NO_ELO_LR` shifts $P(\text{Aston Villa win})$ from **0.741** to **0.582** (**-15.9 pp**, winner: `Aston Villa` → `Aston Villa`); `BENCH_ELO_ONLY_LR` shifts from **0.675** to **0.540** (**-13.5 pp**, winner: `Aston Villa` → `Aston Villa`).
- **Chelsea vs. Nottingham Forest** (`Stamford Bridge` cap 40,343, 97.6% ↔ `City Ground` cap 30,404, 99.2%; 206.2 km): `MAIN_NO_ELO_LR` shifts $P(\text{Chelsea win})$ from **0.461** to **0.335** (**-12.6 pp**, winner: `Chelsea` → `Nottingham Forest` — **PICK FLIP**); `BENCH_ELO_ONLY_LR` shifts from **0.520** to **0.363** (**-15.7 pp**, winner: `Chelsea` → `Chelsea`).
- **Liverpool vs. Everton** (`Anfield` cap 61,276, 98.0% ↔ `Hill Dickinson Stadium` cap 52,769, 97.8%; 3.1 km): `MAIN_NO_ELO_LR` shifts $P(\text{Liverpool win})$ from **0.592** to **0.457** (**-13.5 pp**, winner: `Liverpool` → `Liverpool`); `BENCH_ELO_ONLY_LR` shifts from **0.657** to **0.488** (**-16.9 pp**, winner: `Liverpool` → `Liverpool`).
- **Newcastle vs. Brighton** (`St James' Park` cap 52,305, 98.9% ↔ `Amex Stadium` cap 31,876, 98.0%; 555.8 km): `MAIN_NO_ELO_LR` shifts $P(\text{Newcastle win})$ from **0.360** to **0.190** (**-17.0 pp**, winner: `Brighton` → `Brighton`); `BENCH_ELO_ONLY_LR` shifts from **0.387** to **0.238** (**-14.9 pp**, winner: `Newcastle` → `Brighton` — **PICK FLIP**).

| Fix. | Scenario | HomeTeam | AwayTeam | Stadium | Cap. | Att. % | Home / Away Fans | Dist (km) | Non-Elo P(A) (FTR) | ΔP(A) | Elo P(A) (FTR) | ΔP(A) |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| 1 | Official (A Home) | Bournemouth | Fulham | Vitality Stadium | 11,307 | 98.3% | 10,259 / 860 | 164.1 | 0.516 (H) | — | 0.522 (H) | — |
| 1 | Flipped (B Home) | Fulham | Bournemouth | Craven Cottage | 28,500 | 95.8% | 25,150 / 2,162 | 165.7 | 0.481 (A) | -3.5pp | 0.365 (A) | -15.8pp |
| 2**★** | Official (A Home) | Aston Villa | Ipswich Town | Villa Park | 42,657 | 99.1% | 40,254 / 2,002 | 242.6 | 0.741 (H) | — | 0.675 (H) | — |
| 2**★** | Flipped (B Home) | Ipswich Town | Aston Villa | Portman Road | 30,056 | 97.0% | 27,138 / 2,003 | 242.5 | 0.582 (A) | -15.9pp | 0.540 (A) | -13.5pp |
| 3 | Official (A Home) | Brentford | Man United | Gtech Community Stadium | 17,250 | 98.9% | 16,069 / 996 | 329.5 | 0.472 (H) | — | 0.463 (H) | — |
| 3 | Flipped (B Home) | Man United | Brentford | Old Trafford | 74,310 | 98.8% | 71,696 / 1,739 | 327.4 | 0.221 (H) | -25.1pp | 0.305 (H) | -15.8pp |
| 4**★** | Official (A Home) | Chelsea | Nottingham Forest | Stamford Bridge | 40,343 | 97.6% | 37,247 / 2,127 | 206.2 | 0.461 (H) | — | 0.520 (H) | — |
| 4**★** | Flipped (B Home) | Nottingham Forest | Chelsea | City Ground | 30,404 | 99.2% | 28,040 / 2,115 | 209.6 | 0.335 (H) | -12.6pp | 0.363 (A) | -15.7pp |
| 5 | Official (A Home) | Coventry | Leeds | Coventry Building Society Arena | 32,609 | 94.2% | 28,528 / 2,184 | 190.6 | 0.212 (A) | — | 0.300 (A) | — |
| 5 | Flipped (B Home) | Leeds | Coventry | Elland Road | 37,645 | 96.7% | 34,221 / 2,189 | 189.0 | 0.124 (H) | -8.8pp | 0.189 (H) | -11.2pp |
| 6 | Official (A Home) | Hull | Crystal Palace | MKM Stadium | 25,586 | 94.1% | 22,602 / 1,470 | 332.3 | 0.371 (A) | — | 0.326 (A) | — |
| 6 | Flipped (B Home) | Crystal Palace | Hull | Selhurst Park | 25,486 | 97.3% | 23,333 / 1,463 | 332.9 | 0.189 (H) | -18.1pp | 0.225 (H) | -10.1pp |
| 7**★** | Official (A Home) | Liverpool | Everton | Anfield | 61,276 | 98.0% | 57,042 / 2,985 | 3.1 | 0.592 (H) | — | 0.657 (H) | — |
| 7**★** | Flipped (B Home) | Everton | Liverpool | Hill Dickinson Stadium | 52,769 | 97.8% | 48,649 / 2,985 | 3.1 | 0.457 (A) | -13.5pp | 0.488 (A) | -16.9pp |
| 8 | Official (A Home) | Man City | Arsenal | Etihad Stadium | 61,470 | 88.4% | 52,550 / 1,759 | 320.5 | 0.405 (H) | — | 0.442 (H) | — |
| 8 | Flipped (B Home) | Arsenal | Man City | Emirates Stadium | 60,704 | 98.6% | 58,073 / 1,762 | 319.4 | 0.241 (H) | -16.3pp | 0.236 (H) | -20.6pp |
| 9**★** | Official (A Home) | Newcastle | Brighton | St James' Park | 52,305 | 98.9% | 50,076 / 1,650 | 555.8 | 0.360 (A) | — | 0.387 (H) | — |
| 9**★** | Flipped (B Home) | Brighton | Newcastle | Amex Stadium | 31,876 | 98.0% | 29,593 / 1,650 | 556.4 | 0.190 (H) | -17.0pp | 0.238 (H) | -14.9pp |
| 10 | Official (A Home) | Tottenham | Sunderland | Tottenham Hotspur Stadium | 62,850 | 96.8% | 59,189 / 1,650 | 445.5 | 0.590 (H) | — | 0.518 (H) | — |
| 10 | Flipped (B Home) | Sunderland | Tottenham | Stadium of Light | 48,707 | 95.6% | 44,896 / 1,650 | 445.2 | 0.398 (A) | -19.2pp | 0.383 (A) | -13.5pp |

![Pre-2018 Elo Grid and 30 Jan 2027 Venue-Flip Sensitivity](../outputs/figures/fig6_elo_tuning_and_venue_flip.png)

---

## 8. Candid Limitations & Reproducibility

### Limitations
1. **Transfermarkt Valuation Snapshot Timing vs. Manager Updates:** Cached Transfermarkt squad valuations for `2026/27` terminate at `2026-06-03` (pre-season summer 2026 values), whereas manager spells incorporate December 2026 Wikipedia + `2026/27` E0 updates through `2026-12-21`. Late-autumn injury crises or January transfer-window squad changes are therefore unreflected in $P_{\text{tm}}$ for the `30 Jan 2027` slate.
2. **NASA POWER MERRA-2 Spatial Grid Resolution:** The $0.5^\circ \times 0.625^\circ$ atmospheric grid maps neighbouring London stadiums to identical daily weather cells, compressing intra-city weather variance; combined with 40-day climatological averaging, $P_{\text{weather}}$ offers minimal standalone predictive power (LR RPS = 0.2338).
3. **EPL-Only Schedule Rest Exclusion:** $P_{\text{rest}}$ derives days-since-last-match and 14-day match congestion strictly from Premier League fixtures, omitting UEFA Champions/Europa League, FA Cup, and EFL Cup fixtures that heavily impact top-tier squads in late January.
4. **Draw Class Calibration vs. Argmax Selection:** While predicted draw probabilities are well calibrated (`ECE_D = 0.021`), EPL draws sit tightly in $p_D \in [0.15, 0.35]$ and seldom exceed $\max(p_H, p_A)$. Consequently, proper-scoring-optimal linear models almost never output `D` as the top-1 argmax label (`draw_f1 = 0.0083` for `MAIN_NO_ELO_LR`, `0.0000` for `BENCH_ELO_ONLY_LR`), compared to `GBDT` (`draw_f1 = 0.0680`).

### Reproducibility Checklist
- **Immutable Raw Data:** `Data_Files/epl-training.csv`, `epl-test.csv`, and `sample-submission.csv` verified untouched via SHA-256 against `Data_Files.zip`.
- **Modular Pipeline:** `src/clean.py` → `src/data_*.py` → `src/elo.py` → `src/features.py` → `src/models.py` → `src/ablation_shap.py` → `src/predict.py` → `src/plots.py`.
- **Executed Notebook:** `final_non_elo_study/notebooks/COMP0036_NonElo_vs_Elo_Final.ipynb` (executed top-to-bottom via `nbconvert` with zero errors).
- **Automated Leakage & Contract Verification:** 8-suite `pytest` harness in `final_non_elo_study/tests/test_pipeline.py` (including bit-for-bit 40-day temporal-leakage mutation testing and COVID-decoupling z-score bounds).
