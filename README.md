# Secondary Market Investment Valuation & Retail Pricing System for LEGO Sets

## Project Charter
* **Business Context & Target Stakeholders:**
  Data Science project developed for a specialized LEGO trading, wholesale, and collector investment platform (similar to BrickLink or BrickEconomy partners) that acquires and resells new and retiring LEGO sets annually.
* **Business Problem:**
  Every year, LEGO discontinues ("retires") hundreds of sets. Post-retirement, some sets double or triple in secondary market value within two years, while others barely retain their original retail price (`USD_MSRP`), tying up inventory capital in slow-moving stock. Retailers and collectors need a systematic, data-driven way to identify high-potential sets prior to or at retirement.
* **Main Business Question:**
  How can a LEGO wholesale buyer or collector investment platform use historical set attributes and retail pricing data to rank retiring sets by their probability of achieving strong secondary market appreciation (>+30% ROI) and allocate purchasing capital to the highest-conviction sets?
* **Analytical Questions:**
  1. Which intrinsic set features (piece count, price-per-piece ratio, minifigure density, set age) most strongly drive secondary market return on investment (`roi_pct`)?
  2. Do licensed IP themes (e.g., *Star Wars*, *Harry Potter*, *Marvel*) outperform original LEGO themes in post-retirement appreciation rates?
  3. How accurately can a supervised classification pipeline rank sets by their probability of achieving High ROI (> +30% over `USD_MSRP`) using `.predict_proba()`?
* **Chosen Track:**
  **Track A – Predictive Analytics** (Supervised Machine Learning classification pipeline + interactive Streamlit decision-support application).
* **Dataset:**
  * **Source:** Kaggle – *LEGO Sets and Prices Over Time* (`alexracape/lego-sets-and-prices-over-time`), 14,936 raw records (1991–2023).
  * **Relevant Columns:** `Set_ID`, `Name`, `Year`, `Theme`, `Theme_Group`, `Subtheme`, `Availability`, `Pieces`, `Minifigures`, `Owned`, `Rating`, `USD_MSRP`, `Current_Price`[cite: 4].
  * **Known Limitations:** Secondary market prices fluctuate with collector hype and box condition (sealed NISB vs. opened); static historical snapshots do not capture short-term post-retirement price spikes; multi-decade retail prices are not inflation-adjusted[cite: 2, 6].
* **Planned Deliverables:**
  * Data cleaning & EDA notebook (`notebooks/01_eda_cleaning.ipynb`) — *Completed*[cite: 4]
  * Feature engineering, baseline & ensemble model comparison (`notebooks/02_feature_eng_modeling.ipynb`) — *In Progress*[cite: 4, 10]
  * Exported EDA & model evaluation visualizations (`figures/`)[cite: 2, 4]
  * Serialized preprocessing pipeline (`pipelines/`) and winning model (`models/`)[cite: 2, 4]
  * Interactive Streamlit valuation & What-If simulator app (`app/app.py`)[cite: 2, 4]
  * Final 10-minute presentation deck (`slides/`)[cite: 2, 4]
----
----

 ## Dataset & Data Preparation
* **Data Cleaning (`notebooks/01_eda_cleaning.ipynb`):**
  * Filtered 14,936 raw records for valid, positive retail (`USD_MSRP`) and secondary market (`Current_Price`) prices (**3,612 sets**)[cite: 4].
  * Removed 7 non-building items with zero or missing piece counts (e.g., chess sets, travel games, mystery minifigure packs) to ensure valid price-per-piece ratios, yielding **3,605 unique sets**[cite: 4].
  * Imputed missing `Minifigures` values (1,057 non-minifigure sets) as `0` and standardized `Subtheme` and `Availability` categories[cite: 4].
* **Engineered Features:**
  * `roi_pct`: Percentage appreciation `(Current_Price - USD_MSRP) / USD_MSRP`[cite: 4]
  * `is_high_roi`: Binary classification target (`1` if `roi_pct >= 0.30`, else `0`)[cite: 4]
  * `msrp_per_piece`: Retail price divided by piece count[cite: 4]
  * `minifigs_per_100_pieces`: Minifigure density per 100 bricks[cite: 4]
  * `set_age`: Years since original release (`2024 - Year`)[cite: 4]
  * `is_licensed`: Binary indicator for licensed IP themes (`Theme_Group == "Licensed"`)[cite: 4]
 ---
 ---
 ## Exploratory Data Analysis - Key Findings
 * **Right-Skewsd ROI & Balanced Target:** Secondary market returns exhibit a strong right-skewed tail (250+ set exceeeding +400% ROI). Setting the High-ROI threshold at **30%** creates a balanced target (**57.8% High ROI vs. 42.2%**) Standard/Low ROI**), well-suited for probability-based classification.
* **Licensed IP Advantage:** Licensed themes achieve a higher High-ROI rate (**60.3%**) than original LEGO themes (**56.5%**).
* **Scarcity & Legacy Themes:** Retired legacy themes (*Castle*, *Mixels*, *Bionicle*, *Space*) show the highest High-ROI proportions (88%–100%), underscoring the combined role of set age and theme popularity (*Star Wars*, *Architecture*, *DC Super Heroes*).

*(Visualizations exported to `figures/`:`01_eda_roi_distributin.png`, `02_eda_licensed_vs_original.png`, and `03_eda_top10_themes.png`.)*)

---
---
## Modeling Progress & Final Evaluation Results

### Leak-Free Preprocessing & Split Methodology
* **Data Leakage Prevention:** Secondary market columns (`current_price`, `roi_pct`) are strictly excluded from the feature matrix (`X`), and the train-test split is executed prior to fitting any transformers.
* **Stratified 80/20 Split (`test_size=0.20`, `random_state=42`, `stratify=y`):** Allocates 2,884 sets for training and 721 unseen sets for evaluation while fixing the random seed for reproducibility and preserving the exact class balance (**57.8% High ROI**).
* **Preprocessing Pipeline (`ColumnTransformer`):** Applies median imputation + `StandardScaler` to numerical features and constant imputation + `OneHotEncoder(handle_unknown="ignore")` to categorical features.

### Model Comparison (`Test Set n = 721`)
| Model | Accuracy | Precision (High ROI) | Recall (High ROI) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Winner)** | **0.8197** | **0.8392** | **0.8513** | **0.8452** | **0.9014** |
| Random Forest | 0.8072 | 0.8103 | 0.8705 | 0.8393 | 0.8982 |
| Baseline: Logistic Regression | 0.8003 | 0.8289 | 0.8249 | 0.8269 | 0.8766 |

### Technical Decisions & Key ML Findings
* **Regularized Ensemble Tuning:** Gradient Boosting uses shallow trees (`max_depth=4`) with a conservative learning rate (`learning_rate=0.05`, `n_estimators=200`) for fine-grained sequential error correction without overfitting, while Random Forest applies depth and leaf constraints (`max_depth=12`, `min_samples_leaf=5`, `n_estimators=200`).
* **Top Predictive Drivers:** `set_age` (**28.09%**), `year` (**27.39%**), `msrp_per_piece` (**6.71%**), `rating` (**5.74%**), and `usd_msrp` (**4.55%**) lead model feature importance.
* **Top-20 Investment Ranking:** Ranking unseen test sets via `.predict_proba()` achieved **100.0% precision** among the Top 20 highest-conviction candidates (`0.9713`–`0.9809` probability), directly supporting targeted wholesale inventory purchasing.

*(Visualizations exported to `figures/`: `04_model_roc_curves.png` and `05_feature_importance_gb.png`.)*

---
---

## Project Structure
```text
lego-valuation-project/
├── data/
│   ├── raw/          # Immutable original CSV dataset (kaggle_sets.csv)
│   └── clean/        # Cleaned dataset (lego_clean.csv) & top_20_test_investments.csv
├── notebooks/        # 01_eda_cleaning.ipynb, 02_feature_eng_modelling.ipynb (completed)
├── figures/          # Exported EDA and model evaluation visualizations (01–05)
├── models/           # Serialized Gradient Boosting classifier & full inference pipeline (.joblib)
├── pipelines/        # Serialized ColumnTransformer preprocessing pipeline (.joblib)
├── app/              # Streamlit interactive valuation and What-If simulator app (next step)
├── slides/           # Final 10-minute presentation deck
├── .python-version   # Pinned Python 3.12
├── pyproject.toml    # Project dependencies managed with uv
├── uv.lock           # Locked dependency versions
└── README.md         # Project documentation & Project Charter
```

## Environment Setup
This project uses uv for dependency management (Python 3.12): 

```bash
# 1. Clone the repository
git clone [https://github.com/gebra117649/lego-valuation-project.git](https://github.com/gebra117649/lego-valuation-project.git)
cd lego-valuation-project

# 2. Recreate the exact virtual environment from uv.lock
uv sync --locked

# 3. Launch Jupyter Notebook
uv run jupyter notebook
```
---
---
