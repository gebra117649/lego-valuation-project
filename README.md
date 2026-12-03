# Secondary Market Investment Valuation & Retail Pricing System for LEGO Sets

## Business Problem & Project Overview
LEGO sets frequently appreciate significantly in value after official retirement, yet collectors, resellers, and retailers lack a systematic, data-driven way to identify which retail sets will deliver strong secondary market returns.

This predictive analytics machine learning system (**Ironhack Data Analytics Capstone  - Track A**) aims to:
1. **Forecast Secondary Market ROI**: Classify and rank LEGO sets by their probability of achieving high ROI (=> +30% appreciation over original `USD_MSRP`) using `.predict_proba()`.
2. **Identify Value Drivers**: Quantify how piece count, price-per-price, minifig density, licensing (`Licensed` vs original themes), and set age impact post-retirement valution.
3. **Deliver an Interactive Valuation Tool**: Provide a Streamlit web application featuring a **Set Lookup Mode** and **What-if Simulator** for real-time investment scoring.
 ---
 ## Dataset & Data Preparation
 * **Source:** Kaggle - *LEGO Sets and Prices Over Time* (`alexracape/lego-sets-and-prices-over-time`), 14,936 LEGO sets, released between 1991 and 2023
 * **Data Cleaning** (`notebooks/01_eda_cleaning.ipynb`):
   * Filtered for records with valid, positive retails(`USD_MSPR`) and secondary  market (`Current_Price`) prices (**3,612 sets**)
   * Removed 7 non-building items with zero or missing pieces (chess sets, travel games, minifig packs) to ensure valid price-per-piece ratios, yielding **3,605 unique sets**
   * Imputed missing `Minifigures` values (1,057 non-minifigures sets) as `0` and standardized `Subtheme` and `Availability` categories.
   *  **Engineered Features:**
      *  `roi_pct`: percentage appreciation `(Current_Price - USD_MSRP) / USD_MSRP`
      *  `is_high_roi`: Binary classification target (`1` if `roi_pct >= 0.30`, else `0`)
      *  `msrp_per_100_pieces`: Minifig density per 100 bricks
      *  `set_age`: Years since original release (`2024 - Year`)
      *  `is_licensed`: Binary indicator for lidenced themes (`Theme_Group == "Licensed"`)
 ---
 ## Exploratory Data Analysis - Key Findings
 * **Right-Skewsd ROI & Balanced Target:** Secondary market returns exhibit a strong right-skewed tail (250+ set exceeeding +400% ROI). Setting the High-ROI threshold at **30%** creates a balanced target (**57.8% High ROI vs. 42.2%**) Standard/Low ROI**), well-suited for probability-based classification.
* **Licensed IP Advantage:** Licensed themes achieve a higher High-ROI rate (**60.3%**) than original LEGO themes (**56.5%**).
* **Scarcity & Legacy Themes:** Retired legacy themes (*Castle*, *Mixels*, *Bionicle*, *Space*) show the highest High-ROI proportions (88%–100%), underscoring the combined role of set age and theme popularity (*Star Wars*, *Architecture*, *DC Super Heroes*).

*(Visualizations exported to `figures/`:`01_eda_roi_distributin.png`, `02_eda_licensed_vs_original.png`, and `03_eda_top10_themes.png`.)*)

## Project Structure
```text
lego-valuation-project/
├── data/
│   ├── raw/          # Immutable original CSV dataset
│   └── clean/        # Cleaned analytical dataset (lego_clean.csv)
├── notebooks/        # 01_eda_cleaning.ipynb (completed), 02_feature_eng_modeling.ipynb (in progress)
├── figures/          # Exported EDA and model evaluation visualizations
├── models/           # Serialized machine learning models
├── pipelines/        # Serialized preprocessing pipelines
├── app/              # Streamlit interactive valuation and What-If simulator app
├── slides/           # Final 10-minute presentation deck
├── .python-version   # Pinned Python 3.12
├── pyproject.toml    # Project dependencies managed with uv
├── uv.lock           # Locked dependency versions
└── README.md         # Project documentation
```

## Environment Setup
This project uses uv for dependency management (Python 3.12): uv sync --locked

---
## Modeling Progress & Baseline Results
### Leak-Free Preprocessing & Split Methodology
* **Data Leakage Prevention:** Secondary market columns (`current_price, `roi_pct``) are strictly excluded from the feature matrix (`X`), and the train-test split is executed prior to fitting any transformers.
* **Stratified 80/20 Split(`test_size=0.20`, `random_state=42`, `stratify=y`):** Allocates 2,884 sets for training and 721 unseen sets for evaluation while fixing the random seed for reproducibility and preserving the exact class balance (**57.8% High ROI**).
* **Preprocessing Pipeline (`ColumnTransformer`):** Applies median imputation + `StandardScaler` to numerical features and constant imputation + `OneHotEncoder(handle_unknown = "ignore")` to categorical features.
  
### Baseline Model (`LogisticRegression`, Test Set = 721)
| Model | Accuracy | Precision (High ROI) | Recall (High ROI) | F1-score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Logistic Regression** | **0,8003** | **0,8289** | **0,8249** | **0,8269** | **0,8766** |

*Next milestone: Compare tree-based ensemble models (`RandomForestClassifier`, `GradientBoostingClassifier`), evaluate feature importances, and serialize the winning model and pipeline.*