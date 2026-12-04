# House Sales — Price Prediction

An end-to-end Machine Learning regression pipeline built to predict residential property sale prices (`price`) using the **King County House Sales Dataset** (`kc_house_data.csv`). The project covers exploratory data analysis, preprocessing, hyperparameter tuning via `GridSearchCV`, and a comparative evaluation of five regression models[cite: 3, 4].

---

## 📊 Dataset Overview

The dataset contains **21,613** house sale records across **21** original columns (`19` modeling features after dropping non-predictive identifiers).

| Feature | Type | Description |
| :--- | :--- | :--- |
| **`price`** | **Target (Float)** | **Sale price of the house ($75,000 – $7,700,000; mean ~$540,088)** |
| `bedrooms` | Integer | Number of bedrooms (`0` – `33`) |
| `bathrooms` | Float | Number of bathrooms (`0.0` – `8.0`) |
| `sqft_living` | Integer | Square footage of interior living space |
| `sqft_lot` | Integer | Square footage of the land lot |
| `floors` | Float | Total number of floors/levels (`1.0` – `3.5`) |
| `waterfront` | Binary (`0`/`1`) | Waterfront view indicator (`163` waterfront, `21,450` non-waterfront) |
| `view` | Integer (`0`–`4`) | Quality rating of the property's view (`0` to `4`) |
| `condition` | Integer (`1`–`5`) | Overall condition rating of the house |
| `grade` | Integer (`1`–`13`) | King County grading system score for construction & design |
| `sqft_above` | Integer | Square footage of interior housing space above ground level |
| `sqft_basement` | Integer | Square footage of the interior housing space below ground level |
| `yr_built` | Integer | Year the house was initially built (`1900` – `2015`) |
| `yr_renovated` | Integer | Year of the house's last renovation (`0` if never renovated) |
| `zipcode` | Integer | 5-digit ZIP code area (`98001` – `98199`) |
| `lat` | Float | Latitude coordinate |
| `long` | Float | Longitude coordinate |
| `sqft_living15` | Integer | Average interior living space of the nearest 15 neighbors |
| `sqft_lot15` | Integer | Average land lot size of the nearest 15 neighbors[cite: 3] |

---

## 🛠️ Tech Stack & Models Used

- **Data Manipulation & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`[cite: 3]
- **Machine Learning & Preprocessing:** `scikit-learn` (`train_test_split`, `StandardScaler`, `GridSearchCV`), `xgboost`[cite: 3, 4]
- **Regression Algorithms:**
  - **XGBoost Regressor** (tuned with `GridSearchCV`)
  - **Random Forest Regressor** (tuned with `GridSearchCV`)
  - **K-Nearest Neighbors Regressor** (tuned with `GridSearchCV`)
  - **Decision Tree Regressor** (tuned with `GridSearchCV`)
  - **Linear Regression** (baseline)[cite: 4]

---

## ⚙️ Machine Learning Workflow

1. **Data Cleaning & Preprocessing:**
   - Verified **0 missing values** and **0 duplicate rows** across all `21,613` entries[cite: 3].
   - Dropped non-predictive columns (`id` and `date`), resulting in a `21,613 × 19` feature matrix[cite: 3].
   - Split data into training and testing sets and applied feature scaling where required (`KNN`, `Linear Regression`)[cite: 3, 4].
2. **Exploratory Data Analysis (EDA):**
   - Visualized the right-skewed `price` distribution (median **$450,000**) using histograms and KDE plots[cite: 3].
   - Analyzed discrete distributions for `bedrooms`, `bathrooms`, `waterfront`, and `view`[cite: 3].
   - Plotted a `15 × 10` correlation heatmap across all `19` features to identify key price drivers (`sqft_living`, `grade`, `sqft_above`, `bathrooms`)[cite: 3].
3. **Hyperparameter Tuning & Evaluation:**
   - Optimized tree-based and distance-based models using `GridSearchCV`[cite: 4].
   - Evaluated all models using **Mean Absolute Error (MAE)**, **Root Mean Squared Error (RMSE)**, and **R² Score**[cite: 4].

---

## 📈 Model Benchmark Results

| Model | MAE ($) | RMSE ($) | R² Score |
| :--- | :---: | :---: | :---: |
| **XGBoost (GridSearch)** | **$69,916.12** | **$137,288.04** | **0.8753** |
| Random Forest (GridSearch) | $72,563.08 | $146,353.47 | 0.8583 |
| KNN (GridSearch) | $86,327.56 | $166,506.43 | 0.8166 |
| Decision Tree (GridSearch) | $94,527.83 | $180,322.20 | 0.7849 |
| Linear Regression | $127,493.34 | $212,539.52 | 0.7012 |[cite: 4]

> **Key Takeaway:** **XGBoost (tuned via GridSearchCV)** delivered the strongest predictive performance, explaining **87.53%** of the variance in house prices (`R² = 0.8753`) with the lowest error rates (**MAE: $69,916.12**, **RMSE: $137,288.04**)[cite: 4].

---

## 📁 Repository Structure

```text
├── House_price_prediction.ipynb   # Main EDA, preprocessing, GridSearch tuning, and evaluation notebook
├── kc_house_data.csv              # King County House Sales dataset
└── README.md                      # Project documentation
