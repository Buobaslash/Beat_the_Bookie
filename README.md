# Beat the Bookie: EPL Match Outcome Forecasting Without Betting Odds

**UCL COMP0036: Machine Learning and Neural Computing — Group Coursework (`final_non_elo_study/`)**

An end-to-end, leakage-free machine learning pipeline that forecasts English Premier League (EPL) match outcomes (`H`, `D`, `A`) using domain-specific match, squad, and contextual features **strictly excluding both betting odds and Elo ratings**, benchmarked against a standalone **Goal-Based Elo** model under the exact **40-day forecast-freeze horizon** ($c(t) = t - 40\,\text{days}$) between the submission cutoff (`2026-12-21`) and the target fixtures (`2027-01-30`).

---

## Key Study Design & Leakage Controls

- **Strict Betting-Odds Ban:** Every bookmaker/odds column is stripped on ingestion via an allow-list and verified across all caches and outputs using `assert_no_odds_columns()`.
- **Three Matched Feature Regimes (Identical ML Architectures & Folds):**
  - `MAIN_NO_ELO` (54 features): Weather (`P_weather`), COVID-decoupled Fans/Attendance (`P_fans`), OSRM Travel (`P_travel`), EPL-only Rest (`P_rest`), Lagged Transfermarkt Squad Values (`P_tm`), Manager Tenure (`P_mgr`), Time-Decayed Historical xG (`P_xg`), and Time-Decayed Match-Graph PageRank (`P_pagerank`) — **0 Elo features**.
  - `CLEAN_NO_ELO_NO_PR` (50 features): Identical to `MAIN_NO_ELO` **excluding both Elo and PageRank** (controls for match-results network confounding).
  - `BENCH_ELO_ONLY` (6 features): Standalone **Goal-Based Elo** benchmark ($K = k_0(1+|GD|)^\lambda$ with summer-break reversion across combined `E0 + E1`, tuned pre-2018 on `2014/15–2017/18`).
- **Strict 40-Day Forecast Freeze:** All dynamic features and Elo ratings for a match at date $t$ use strictly historical records with `date < t - 40 days`, evaluated across 8 expanding walk-forward seasons (`2018/19–2025/26`, $N = 3,040$, common training start `2012/13`, $N = 5,320$). `Data_Files/epl-test.csv` contains only the 10 unlabelled `30 Jan 27` fixtures (`Date, HomeTeam, AwayTeam`) and is used strictly for final test-set inference.

---

## Headline 40-Day Walk-Forward Results (`2018/19–2025/26`, $N = 3,040$)

| Model | Features | RPS ↓ | RPS (ex-20/21) | LogLoss ↓ | Brier ↓ | Accuracy ↑ | ΔRPS vs. Same-Family Elo | HAC DM $p$-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAIN_NO_ELO_LR`** | 54 | **0.20079** | **0.19778** | **0.97501** | **0.57790** | **53.75%** | **−0.00313** | **0.0058** |
| `CLEAN_NO_ELO_NO_PR_LR` | 50 | 0.20117 | 0.19839 | 0.97573 | 0.57837 | 53.45% | **−0.00274** | **0.0159** |
| `BENCH_ELO_ONLY_LR` | 6 | 0.20392 | 0.20104 | 0.98163 | 0.58332 | 53.03% | 0.00000 | — |
| `MAIN_NO_ELO_GBDT` | 54 | 0.20199 | 0.19902 | 0.98204 | 0.58102 | 53.42% | **−0.00499** | **6.7e-5** |
| `CLEAN_NO_ELO_NO_PR_GBDT` | 50 | 0.20196 | 0.19969 | 0.97942 | 0.57988 | 53.59% | **−0.00501** | **1.2e-4** |
| `BENCH_ELO_ONLY_GBDT` | 6 | 0.20697 | 0.20339 | 0.99462 | 0.59112 | 52.60% | 0.00000 | — |
| `FRQ` (Expanding Freq.) | 0 | 0.23421 | 0.23254 | 1.06722 | 0.64592 | 43.95% | — | < 1e-26 (vs ML) |
| `UNI` (Uniform 1/3) | 0 | 0.23940 | 0.23912 | 1.09861 | 0.66667 | 43.95% | — | — |

---

## Quick Reproduction Guide

1. **Clone & install dependencies:**
   ```bash
   git clone https://github.com/Buobaslash/Beat_the_Bookie.git
   cd Beat_the_Bookie
   pip install -r requirements.txt
   ```
2. **Run the 8-suite verification & 40-day temporal-leakage test suite:**
   ```bash
   pytest -v final_non_elo_study/tests/test_pipeline.py
   ```
3. **Execute the master notebook end-to-end** (or re-run the full modeling & prediction pipeline via `python -m src.models`, `python -m src.ablation_shap`, `python -m src.predict`, `python -m src.plots` from `final_non_elo_study/`):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace COMP0036_NonElo_vs_Elo_Final.ipynb
   ```

---

## Repository Structure

```text
├── COMP0036_NonElo_vs_Elo_Final.ipynb   # Master end-to-end executed coursework notebook
├── Data_Files/                          # Original read-only COMP0036 CSVs (epl-training.csv, epl-test.csv, sample-submission.csv)
├── final_non_elo_study/
│   ├── src/                             # Modular zero-odds pipeline (clean, eval, elo, data_*, features, models, ablation_shap, predict, plots)
│   ├── data_cache/                      # Frozen December 2026 external snapshots (NASA POWER .csv.gz, OSRM, Transfermarkt, Understat/FPL xG, E0/E1)
│   ├── tests/test_pipeline.py           # 8 acceptance suites (read-only SHA-256, zero-odds, regime isolation, 40d mutation leakage, COVID check, simplex, contract)
│   ├── outputs/                         # Walk-forward metrics, significance tests, ablations, SHAP/perm importances, 30 Jan 2027 predictions, & 6 PNG figures
│   └── docs/FINAL_STUDY_REPORT.md
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```
