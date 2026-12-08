## Dataset Schema & Field Descriptions

**Source:** Kaggle – *LEGO Sets and Prices Over Time* (`alexracape/lego-sets-and-prices-over-time`), combining product catalog attributes from the Brickset API and secondary market resale pricing from the Bricklink API (14,936 raw records; 3,605 cleaned sets used for modeling).

> **Legend:** Fields highlighted in **bold (✅)** were actively used in the data cleaning, feature engineering, modeling pipeline, or Streamlit application.

### 1. Original Dataset Fields (17 Columns)

| Column Name (`raw` $\rightarrow$ `clean`) | Data Type | Used | Description & Domain Meaning |
| :--- | :---: | :---: | :--- |
| **`Set_ID` $\rightarrow$ `set_id`** | `string` | ✅ | Unique LEGO set identifier including variant suffix (e.g., `75192-1`). Used for deduplication, catalog lookup, and constructing Rebrickable image URLs. |
| **`Name` $\rightarrow$ `name`** | `string` | ✅ | Official product title of the LEGO set. Used for metadata display and search lookup in the Streamlit app. |
| **`Year` $\rightarrow$ `year`** | `int` | ✅ | Original retail release year (1991–2023 in the cleaned dataset). Key predictor and base for calculating `set_age`. |
| **`Theme` $\rightarrow$ `theme`** | `string` | ✅ | Primary LEGO product theme (e.g., *Star Wars*, *Icons*, *City*, *BrickHeadz*). One-hot encoded in the modeling pipeline. |
| **`Theme_Group` $\rightarrow$ `theme_group`** | `string` | ✅ | High-level theme classification (e.g., *Licensed*, *Modern day*, *Model making*, *Technical*). Used both as a categorical feature and to derive `is_licensed`. |
| `Subtheme` $\rightarrow$ `subtheme` | `string` | ➖ | Secondary theme subdivision (e.g., *Ultimate Collector Series*). Standardized during cleaning (`"None"` for missing values), excluded from final model features to avoid high-cardinality sparsity. |
| `Category` $\rightarrow$ `category` | `string` | ➖ | Brickset catalog classification (e.g., *Normal*, *Gear*, *Collection*). Used contextually during EDA filtering; excluded from modeling. |
| **`Packaging` $\rightarrow$ `packaging`** | `string` | ✅ | Retail packaging format (e.g., *Box*, *Polybag*, *Foil pack*, *Blister pack*). One-hot encoded in the modeling pipeline. |
| `Num_Instructions` $\rightarrow$ `num_instructions` | `int` | ➖ | Number of instruction booklets included in the set. Retained in cleaned table, excluded from model features. |
| **`Availability` $\rightarrow$ `availability`** | `string` | ✅ | Retail distribution channel (e.g., *Retail*, *LEGO exclusive*, *Promotional*). Standardized (`"Unknown"` for `{Not specified}`) and one-hot encoded. |
| **`Pieces` $\rightarrow$ `pieces`** | `float/int` | ✅ | Total number of bricks/pieces in the set. Used to filter out non-building items (`Pieces > 0`), as a direct predictor, and to compute price-per-piece ratios. |
| **`Minifigures` $\rightarrow$ `minifigures`** | `float/int` | ✅ | Number of minifigures included (missing values imputed as `0` for non-minifigure sets). Used directly and to derive `minifigs_per_100_pieces`. |
| **`Owned` $\rightarrow$ `owned`** | `float/int` | ✅ | Number of registered Brickset users who marked the set as owned in their collection (*"I Own"*), serving as a proxy for collector adoption and market supply. |
| **`Rating` $\rightarrow$ `rating`** | `float` | ✅ | Average community user rating on Brickset (0.0 to 5.0 stars). Used as a quality/sentiment predictor. |
| **`USD_MSRP` $\rightarrow$ `usd_msrp`** | `float` | ✅ | Original Manufacturer's Suggested Retail Price in USD (from Brickset). Used as a predictor and as the cost basis for calculating `roi_pct`. |
| `Total_Quantity` $\rightarrow$ `total_quantity` | `float` | ➖ | Bricklink secondary market transaction volume (quantity sold over the preceding 6 months). Excluded from model features (`X`) to prevent post-launch market data leakage. |
| **`Current_Price` $\rightarrow$ `current_price`** | `float` | ✅ | Latest secondary market resale price in USD (from Bricklink). Used strictly to compute the target variables (`roi_pct`, `is_high_roi`) and excluded from `X` to prevent data leakage. |

---

### 2. Engineered Target & Feature Columns (Added in `01_eda_cleaning.ipynb`)

| Column Name | Data Type | Role | Formula / Definition |
| :--- | :---: | :---: | :--- |
| **`roi_pct`** | `float` | Target (Base) | `(current_price - usd_msrp) / usd_msrp` — Relative secondary market return on investment. |
| **`is_high_roi`** | `int` (`0`/`1`) | **Primary Target** | `1` if `roi_pct >= 0.30` ($\ge +30\%$ appreciation), else