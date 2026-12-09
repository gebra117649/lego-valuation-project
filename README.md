# Secondary Market Investment Valuation & Retail Pricing System for LEGO Sets

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lego-roi-valuation.streamlit.app)

* **Live Interactive Decision-Support App:** [lego-roi-valuation.streamlit.app](https://lego-roi-valuation.streamlit.app)
* **Final Presentation Deck:** [View Presentation Slides (Canva)](https://canva.link/p3vfpmpvyeplhnw)  |  Local PDF: [`slides/lego_valuation_presentation.pdf`](slides/lego_valuation_presentation.pdf)
* **GitHub Repository:** [github.com/gebra117649/lego-valuation-project](https://github.com/gebra117649/lego-valuation-project)

---

## 1. Project Charter & Business Context

* **Business Context & Stakeholders:** Specialty LEGO resellers, secondary-market inventory buyers, and private collectors allocating finite capital across hundreds of retiring sets each year.
* **Business Problem:** LEGO retires hundreds of sets annually with extreme post-retirement price divergence. While top collector sets appreciate **+100% to +400%+** above retail MSRP, underperforming sets stagnate below retail price and tie up warehouse capital. Manual, gut-feeling purchasing does not scale across 800+ yearly releases.
* **Main Business Question:** *How can secondary-market LEGO investors use historical retail, product-attribute, and theme data to predict post-retirement appreciation and rank high-conviction purchasing candidates?*
* **Supporting Analytical Questions:**
  1. How is secondary market return (`roi_pct`) distributed across historical LEGO sets, and what threshold separates strong appreciation from stagnant inventory?
  2. To what extent do licensed intellectual property (IP) themes (*Star Wars*, *Marvel*, *Icons*) and legacy collector themes outperform original in-house themes?
  3. Which intrinsic product characteristics (piece count, price-per-piece, minifigure density, community rating, and post-release age) drive High-ROI probability?
  4. How accurately can a leak-free classification pipeline rank unseen test sets via `.predict_proba()` to maximize precision among the Top-20 capital allocation picks?
* **Chosen Project Track:** **Track A — Predictive Analytics (Machine Learning)**

---

## 2. Dataset, Data Cleaning & Feature Engineering

* **Primary Data Source:** Historical LEGO catalog dataset (`data/raw/kaggle_sets.csv`, Kaggle / Brickset records spanning **1991–2023**, **14,936 raw records**) enriched with Rebrickable CDN image URLs (`img_url`).
* **Price & Integrity Filtering (`14,936 → 3,605` clean records):**
  * Retained only sets with verified non-null, strictly positive original retail prices (`usd_msrp > 0`), secondary market valuations (`current_price > 0`), and valid piece counts (`pieces > 0`).
  * Removed duplicate `set_id` entries and standardized categorical labels (`theme`, `theme_group`, `packaging`, `availability`).
* **Engineered Domain Features:**
  * `roi_pct = (current_price - usd_msrp) / usd_msrp` — continuous secondary market return over MSRP.
  * `is_high_roi` (Target Variable) — binary indicator equal to `1` if `roi_pct >= 0.30` ($\ge +30\%$ appreciation over retail MSRP), yielding a well-balanced target (**57.8% High ROI** vs. **42.2% Standard ROI**).
  * `msrp_per_piece = usd_msrp / pieces` — retail price density per brick.
  * `minifigs_per_100_pieces = (minifigures / pieces) * 100` — minifigure concentration metric.
  * `set_age = 2024 - year` — time elapsed since original retail release.
  * `is_licensed` — binary flag distinguishing licensed IP themes from original LEGO themes.

---

## 3. Exploratory Data Analysis (Key Findings)

1. **Strongly Right-Skewed Return Tail (`figures/01_eda_roi_distribution.png`):** Over 250 sets exceed **+400% ROI** (including rare promotional and UCS sets), creating extreme variance that distorts continuous regression error averages and justifies a $\ge +30\%$ binary classification target.
2. **Modest Broad Licensing Lift (`figures/02_eda_licensed_vs_original.png`):** Across the entire catalog, licensed IP sets achieve **60.3% High ROI** compared to **56.5%** for original themes — showing that licensing alone is insufficient without theme-level selectivity.
3. **Theme-Driven Scarcity (`figures/03_eda_top10_themes.png`):** Discontinued legacy themes (*Castle* **100.0%**, *Mixels* **97.4%**, *Bionicle* **97.1%**, *Space* **88.1%**) and dedicated collector lines (*Architecture* **72.0%**, *Star Wars* **71.3%**) dominate High-ROI inventory share.

---

## 4. Modeling Strategy, Evaluation & Technical Justifications

### Leak-Free Preprocessing & Split Methodology
* **Strict Anti-Leakage Controls:** Secondary market outcome variables (`current_price`, `roi_pct`) are strictly excluded from the feature matrix (`X`), and the train-test split is executed prior to fitting any transformers.
* **Stratified 80/20 Split (`test_size=0.20`, `random_state=42`, `stratify=y`):** Allocates **2,884 sets** for training and **721 unseen sets** for out-of-sample evaluation while preserving exact class balance (**57.8% High ROI**).
* **Preprocessing Pipeline (`ColumnTransformer`):** Applies median imputation + `StandardScaler` to 10 numerical features and constant imputation + `OneHotEncoder(handle_unknown="ignore")` to 4 categorical features.

### Model Comparison (`Unseen Test Set, n = 721`)
| Model | Accuracy | Precision (High ROI) | Recall (High ROI) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.8336** | **0.8426** | **0.8753** | **0.8586** | **0.9077** |
| Gradient Boosting | 0.8197 | 0.8392 | 0.8513 | 0.8452 | 0.9014 |
| Random Forest | 0.8072 | 0.8103 | 0.8705 | 0.8393 | 0.8982 |
| Baseline: Logistic Regression | 0.8003 | 0.8289 | 0.8249 | 0.8269 | 0.8766 |

### Technical Justifications & Key ML Takeaways
* **Why Classification (`.predict_proba()`) Over Continuous Price Regression:** Because `roi_pct` contains 250+ extreme outliers above **+400%**, regression metrics (`MAE`, `RMSE`, $R^2$) would be heavily skewed by rare tail events. Classification at the **+30% ROI** threshold produces calibrated `0%–100%` conviction probabilities directly aligned with wholesale capital ranking.
* **Why ROC-AUC & Precision Were Prioritized:** Because the target classes are balanced (**57.8% vs. 42.2%**), **ROC-AUC (`0.9077`)** provides an unbiased ranking benchmark across all probability thresholds (unlike PR-AUC, which is primarily required under severe class imbalance), while **Precision (`84.3%`)** directly controls our primary business risk—avoiding false-positive purchases of stagnant inventory.
* **Regularized Hyperparameter Design:** XGBoost uses shallow trees (`max_depth=4`), conservative shrinkage (`learning_rate=0.05`, `n_estimators=200`), and feature/row subsampling (`subsample=0.8`, `colsample_bytree=0.8`) to prevent overfitting on one-hot encoded theme indicators.
* **Top Predictive Drivers (`figures/05_feature_importance_xgb.png`):** `set_age` and `year` lead model gain as sealed supply contracts post-retirement, followed by high-conviction collector niches (`theme_Icons`, `theme_Legends of Chima`, `theme_Dimensions`) and low-entry promotional formats (`packaging_Foil pack`), where inexpensive $4–$6 packs easily clear +30% ROI once hunted by completionists.
* **Top-20 Portfolio Simulation (`data/clean/top_20_test_investments.csv`):** Ranking the 721 unseen test sets by XGBoost `.predict_proba()` achieved **20 / 20 (100.0% Precision)** among the Top-20 highest-conviction picks (`> 97%` predicted probability).

---

## 5. Interactive Decision-Support App & Verification Testing

The serialized XGBoost pipeline (`models/full_xgb_pipeline.joblib`) is deployed as an interactive **Streamlit** web application ([`app/app.py`](app/app.py)) with three operational views:
1. **🔍 Set Lookup (Historical Catalog):**
   Search any of the 3,605 priced sets by Set ID (with or without `-1` version suffix) or name to inspect its Rebrickable image, original MSRP, secondary price, actual ROI, and XGBoost conviction score.
2. **🎛️ What-If Simulator (Custom / New Sets):**
   Stress-test upcoming, retiring, or hypothetical sets by adjusting theme, licensed IP status, release year, MSRP, piece count, minifigures, and community rating, with automatic live computation of engineered ratios (`msrp_per_piece`, `minifigs_per_100_pieces`, `set_age`).
3. **🏆 Top-20 High-Conviction Picks:**
   Explore the ranked out-of-sample test portfolio (`100.0%` realized hit rate).

### Application Verification & Edge-Case Testing
* **Valid Set ID Normalization (`75192-1` and `75192`):** Verified that entering either the full Brickset/Rebrickable ID (`75192-1`) or the base box number (`75192`) resolves cleanly to *UCS Millennium Falcon*, loads its CDN image, and computes consistent `.predict_proba()` scores.
* **Out-of-Catalog / Unpriced Set Guardrail (`76743`):** Confirmed that querying a recent or unpriced set absent from the 3,605-set priced catalog triggers an explicit user-friendly warning and directs the user to the **What-If Simulator** rather than returning a misleading partial/nearest-neighbor match.
* **Empty & Whitespace Input Handling:** Verified that clearing the search box displays usage instructions gracefully without raising runtime exceptions.
* **What-If Boundary & Ratio Integrity:** Tested extreme slider combinations (e.g., low-cost foil packs vs. $800+ UCS sets, `set_age` shifts from `1` to `6` years) to verify zero division-by-zero errors and realistic probability sensitivity.

---

## 6. Actionable Business Recommendations

1. **Prioritize Retiring Collector & Licensed Lines:** Concentrate wholesale acquisition budgets on *Icons*, *Star Wars*, and *Architecture* sets within **3–6 months of official retirement**, where post-retirement supply contraction drives reliable appreciation.
2. **Screen on Intrinsic Value & Packaging Scarcity:** Favor sets with competitive price-per-piece ratios (`msrp_per_piece`), high community ratings (`> 4.3 / 5.0`), and scarce promotional or foil-pack formats.
3. **Avoid Early-Lifecycle Capital Lockup:** Avoid tying up inventory capital in newly released sets (`set_age < 2`), where active retail availability and retailer discounting frequently keep secondary prices below MSRP.

---

## 7. Limitations & Future Roadmap (v2)

* **Static Point-in-Time Snapshot (`1991–2023`):** Because the dataset captures a single historical snapshot, sets still active on retail shelves at capture (e.g., *10283-1 NASA Space Shuttle Discovery*, 2021) trade below MSRP (`-25.0%` ROI) and receive low immediate scores (`1.4%`), whereas already-retired peers (e.g., *21309-1 NASA Apollo Saturn V*, retired 2019) show strong appreciation (`+45.8%` ROI, `60.7%` probability).
* **Nominal Pricing (No Inflation Adjustment):** Multi-decade `usd_msrp` figures are unadjusted for inflation across 1991–2023.
* **Condition Variance:** Secondary prices do not separate New-in-Sealed-Box (NISB) from opened/used condition.
* **v2 Production Roadmap:** Train strictly on retired sets with a fixed-horizon target (**`ROI at Retirement + 2 Years`**) and integrate live monthly **BrickLink / BrickEconomy** price time-series alongside official LEGO `exit_date` retirement schedules.

---

## 8. Repository Structure & Local Setup

```text
lego-valuation-project/
├── app/
│   └── app.py                                      # Deployed Streamlit application (Lookup, Simulator, Top-20)
├── data/
│   ├── raw/
│   │   ├── Dataset Schema & Field Descriptions.md  # Detailed field dictionary & data assumptions
│   │   └── kaggle_sets.csv                         # Immutable original dataset (14,936 records)
│   └── clean/
│       ├── lego_clean.csv                          # Cleaned dataset (3,605 priced sets)
│       └── top_20_test_investments.csv             # Out-of-sample Top-20 ranked test picks
├── figures/
│   ├── 01_eda_roi_distribution.png                 # Secondary market ROI distribution & +30% threshold
│   ├── 02_eda_licensed_vs_original.png             # Licensed IP vs. original theme High-ROI comparison
│   ├── 03_eda_top10_themes.png                     # Top 10 LEGO themes by High-ROI share
│   ├── 04_model_roc_curves.png                     # ROC-AUC comparison across all 4 classifiers
│   └── 05_feature_importance_xgb.png               # Top 15 predictive drivers (XGBoost gain)
├── models/
│   ├── full_xgb_pipeline.joblib                    # End-to-end serialized inference pipeline (used by app)
│   └── xgboost_lego_roi.joblib                     # Trained XGBoost classifier
├── notebooks/
│   ├── 01_eda_cleaning.ipynb                       # Data cleaning, feature engineering, and EDA
│   └── 02_feature_eng_modelling.ipynb              # Preprocessing, model benchmarking, and evaluation
├── pipelines/
│   └── preprocessing_pipeline.joblib               # Serialized ColumnTransformer preprocessor
├── slides/
│   ├── lego_valuation_presentation.pdf             # Final 11-slide presentation deck
│   ├── presentation_link.md                        # Public Canva presentation link
│   ├── Streamlit_set_lookup_printscreen.png        # App UI screenshot (Set Lookup view)
│   └── Streamlit_top20_printscreen.png             # App UI screenshot (Top-20 portfolio view)
├── src/
│   └── lego_valuation_project/
│       └── __init__.py                             # Project package initialization
├── .gitignore                                      # Excludes .venv, checkpoints, and local caches
├── .python-version                                 # Pinned Python 3.12
├── pyproject.toml                                  # Project dependencies managed with uv
├── uv.lock                                         # Locked dependency versions
└── README.md                                       # Complete business & technical documentation
```

### Reproduce Locally with `uv`
```bash
# 1. Clone the repository
git clone [https://github.com/gebra117649/lego-valuation-project.git](https://github.com/gebra117649/lego-valuation-project.git)
cd lego-valuation-project

# 2. Install exact locked dependencies (Python 3.12)
uv sync --locked

# 3. Launch the Streamlit application locally
uv run streamlit run app/app.py