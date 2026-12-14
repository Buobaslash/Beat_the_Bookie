# Beat the Bookie: EPL Match Outcome Forecasting Without Betting Odds

**UCL COMP0036: Machine Learning and Neural Computing — Group Coursework (2026/27)**

An end-to-end, leakage-free machine learning pipeline that predicts English Premier League (EPL) match outcomes (`H`, `D`, `A`) using strictly pre-match domain, squad, and contextual features—**completely excluding bookmaker betting odds**.

The study evaluates whether a rich, domain-engineered **Non-Elo Main Model** (incorporating historical xG, lagged Transfermarkt valuations, manager tenure, time-decayed PageRank crowd-interest metrics, NASA POWER stadium climatology, OSRM travel distances, EPL rest days, and COVID-adjusted attendance) outperforms a standalone **Goal-Based Elo** benchmark under a strict **40-day pre-match forecast horizon** (mirroring the blind spot between the 21 December 2026 submission freeze and the 30 January 2027 test fixtures).

---

## Key Features & Methodology

* **Strict Zero-Odds & Non-Elo Isolation:** All bookmaker odds columns are stripped upon ingestion. Feature regimes are isolated into:
  * `MAIN_NO_ELO`: Domain, squad, xG, PageRank, and contextual features (0 Elo features).
  * `CLEAN_NO_ELO_NO_PR`: Sensitivity ablation removing both Elo and PageRank.
  * `BENCH_ELO_ONLY`: Goal-Based Elo baseline ($K = k_0(1 + \vert{}\Delta G\vert{})^\lambda$ with summer-break mean reversion) trained on identical ML architectures.
* **40-Day Forecast-Horizon Validation:** Walk-forward expanding-window cross-validation enforces a 40-day feature and rating freeze ($c(t) = t - 40\text{d}$) prior to each evaluation block, using proper scoring rules (**Ranked Probability Score [RPS]** as primary metric, Log Loss, Brier Score, and 3-Class Accuracy) alongside HAC Diebold–Mariano significance tests and moving-block bootstrap confidence intervals.
* **Automated Data Hygiene:** Fixes raw dataset anomalies in `epl-training.csv` (blank row removal, deduplication of repeated 2023/24 fixtures, correction of swapped `HC/AC` $\leftrightarrow$ `HF/AF` columns, pre-2013/14 shots-on-target rescaling, canonical club mapping, and COVID closed-doors decoupling).
* **Venue-Flip Sensitivity Check:** Generates official predictions for all 10 `epl-test.csv` fixtures on 30 January 2027 plus a home/away stadium-flip diagnostic across key matchups.

---

## Repository Structure

```text
├── Data_Files/                  # Original read-only coursework datasets (epl-training.csv, epl-test.csv, sample-submission.csv)
├── final_non_elo_study/
│   ├── src/                     # Modular Python pipeline (data hygiene, external loaders, Elo, feature engineering, evaluation)
│   ├── tests/
│   │   └── test_pipeline.py     # Pytest suite verifying zero odds, data hygiene, and bit-for-bit 40-day leakage invariance
│   ├── figures/                 # 300 DPI publication-ready figures (ΔRPS comparison, LOGO ablation, SHAP, calibration, venue flips)
│   ├── outputs/                 # Model comparison tables, significance tests, and 30 Jan 2027 predictions CSV
│   └── COMP0036_Report.ipynb    # Master 7-section Jupyter Notebook mirroring the LaTeX report
├── docs/                        # Ablation logs and study documentation
└── README.md
