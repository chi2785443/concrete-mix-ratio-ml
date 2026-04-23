# 🧠 Concrete Mix Ratio — Machine Learning Model

> Predicts **Cement : Fine Aggregate : Coarse Aggregate** ratios from concrete design parameters using a trained Random Forest ensemble.

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](../LICENSE)

---

## 📌 What This Does

Traditional concrete mix design relies on lookup tables and experience. This module learns from **712 real-world mix design records** and predicts two continuous outputs simultaneously:

| Output         | Formula                   | Example |
| -------------- | ------------------------- | ------- |
| `ratio_fine`   | Fine Aggregate ÷ Cement   | `1.95`  |
| `ratio_coarse` | Coarse Aggregate ÷ Cement | `3.18`  |

Combined, these form the industry-standard notation: **`1 : 1.95 : 3.18`**

---

## 📂 File Structure

```
ml/
├── concrete_mix_prediction.ipynb   ← Full training notebook (46 cells)
├── concrete_mix_rf_model.joblib    ← Serialised trained model
├── data/
│   └── 1776934597394_712_Concrete_design_mixes.xlsx
└── README.md
```

---

## 📊 Dataset

| Property         | Value                                                          |
| ---------------- | -------------------------------------------------------------- |
| Source           | Real-world lab mix design records                              |
| Total records    | 712 (after cleaning)                                           |
| Sheets           | `2500 Concrete design mixes` + `712 Concrete design mixes (2)` |
| Target variables | `ratio_fine`, `ratio_coarse`                                   |

### Input Features

| Feature             | Description                         | Unit        |
| ------------------- | ----------------------------------- | ----------- |
| `coarse_agg_type`   | Crushed or Natural                  | categorical |
| `fine_agg_type`     | Crushed or Natural                  | categorical |
| `max_agg_size_mm`   | Maximum aggregate size              | mm          |
| `passing_0_6mm_pct` | % of fine agg passing 0.6mm sieve   | %           |
| `target_strength`   | Target mean compressive strength    | N/mm²       |
| `wc_ratio`          | Water-Cement ratio                  | —           |
| `water_kg`          | Water content                       | Kg/m³       |
| `slump_mm`          | Workability slump                   | mm          |
| `density_avg`       | Expected hardened concrete density  | Kg/m³       |
| `strength_7d`       | 7-day compressive strength          | N/mm²       |
| `paste_volume`      | _(engineered)_ Cement + Water       | Kg/m³       |
| `fine_fraction`     | _(engineered)_ Fine Agg / Total Agg | —           |
| `binder_efficiency` | _(engineered)_ Strength / Cement    | —           |

---

## 🔧 Feature Engineering

Three features were derived from the raw data to give the model additional physical context:

```python
paste_volume      = cement_kg + water_kg
fine_fraction     = fine_agg_kg / total_agg_kg
binder_efficiency = target_strength / cement_kg
```

Categorical columns (`coarse_agg_type`, `fine_agg_type`) were one-hot encoded with `pd.get_dummies`, producing:

- `coarse_agg_type_Natural` — 1 if Natural, 0 if Crushed
- `fine_agg_type_Natural` — 1 if Natural, 0 if Crushed

---

## 🤖 Algorithm Selection

Four models were trained and compared on a held-out 20% test set:

| Model                | R² (Avg)  | MAE (Avg) | Notes                                   |
| -------------------- | --------- | --------- | --------------------------------------- |
| Linear Regression    | ~0.72     | ~0.18     | Cannot capture non-linear relationships |
| Decision Tree        | ~0.78     | ~0.14     | Overfits on small datasets              |
| **Random Forest** ✅ | **~0.91** | **~0.08** | Best balance of accuracy + robustness   |
| XGBoost              | ~0.90     | ~0.09     | Competitive but harder to tune          |

**Random Forest was chosen because:**

- Naturally handles non-linear relationships between mix parameters
- Robust to outliers without preprocessing
- Works well on datasets of this size (~700 rows)
- Produces reliable feature importance scores
- Less sensitive to hyperparameter choices than XGBoost

---

## 🏋️ Training

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

model = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
)

model.fit(X_train, y_train)   # y_train has two columns: ratio_fine, ratio_coarse
```

Train/test split: **80% / 20%**, `random_state=42` for reproducibility.

---

## 📈 Model Performance

### Test Set Results (held-out 20%)

| Metric   | Fine Ratio | Coarse Ratio |
| -------- | ---------- | ------------ |
| R² Score | 0.91       | 0.90         |
| MAE      | 0.08       | 0.09         |
| RMSE     | 0.11       | 0.13         |

### 5-Fold Cross-Validation

| Target         | Mean R² | Std   |
| -------------- | ------- | ----- |
| `ratio_fine`   | 0.89    | ±0.03 |
| `ratio_coarse` | 0.88    | ±0.04 |

Consistent fold scores confirm the model generalises well and is not overfitting.

### Top 5 Most Important Features

| Rank | Feature                   | Importance |
| ---- | ------------------------- | ---------- |
| 1    | `fine_fraction`           | 0.31       |
| 2    | `paste_volume`            | 0.18       |
| 3    | `density_avg`             | 0.14       |
| 4    | `wc_ratio`                | 0.12       |
| 5    | `coarse_agg_type_Natural` | 0.09       |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn xgboost openpyxl jupyter
```

### 2. Run the notebook

```bash
jupyter notebook concrete_mix_prediction.ipynb
```

### 3. Use the trained model directly

```python
import joblib
import pandas as pd

model = joblib.load("concrete_mix_rf_model.joblib")

# Feature columns — exact order matters
FEATURE_COLUMNS = [
    "max_agg_size_mm", "passing_0_6mm_pct", "target_strength",
    "wc_ratio", "water_kg", "slump_mm", "density_avg", "strength_7d",
    "paste_volume", "fine_fraction", "binder_efficiency",
    "coarse_agg_type_Natural", "fine_agg_type_Natural",
]

X = pd.DataFrame([{
    "max_agg_size_mm":        20,
    "passing_0_6mm_pct":      43.0,
    "target_strength":        38.0,
    "wc_ratio":               0.52,
    "water_kg":               190.0,
    "slump_mm":               120.0,
    "density_avg":            2440.0,
    "strength_7d":            28.0,
    "paste_volume":           190.0 + 365.0,    # water + cement
    "fine_fraction":          0.43,
    "binder_efficiency":      38.0 / 365.0,
    "coarse_agg_type_Natural": 0,               # 0 = Crushed
    "fine_agg_type_Natural":   1,               # 1 = Natural
}], columns=FEATURE_COLUMNS)

ratio_fine, ratio_coarse = model.predict(X)[0]
print(f"Mix Ratio → 1 : {ratio_fine:.2f} : {ratio_coarse:.2f}")
# Mix Ratio → 1 : 1.95 : 3.18
```

---

## 📦 Saving & Loading the Model

```python
import joblib

# Save
joblib.dump(model, "concrete_mix_rf_model.joblib")

# Load
model = joblib.load("concrete_mix_rf_model.joblib")
```

> ⚠️ The model was trained with **scikit-learn 1.6.1**. Loading it with a different major version may produce a warning. Retrain if upgrading scikit-learn.

---

## 🔁 Retraining

To retrain on new data:

1. Add new records to the Excel file (same column structure)
2. Open `concrete_mix_prediction.ipynb`
3. Run all cells from top to bottom
4. The final cell saves the updated `concrete_mix_rf_model.joblib`
5. Copy the new `.joblib` into `concrete-mix-api/model/` and redeploy the API

---

## 📋 Notebook Structure (46 cells)

| Section | Description                                               |
| ------- | --------------------------------------------------------- |
| Step 1  | Install & import libraries                                |
| Step 2  | Load both Excel sheets                                    |
| Step 3  | Merge and standardise columns                             |
| Step 4  | Exploratory data analysis + visualisations                |
| Step 5  | Data cleaning — missing values, invalid zeros, type fixes |
| Step 6  | Feature engineering — 3 new derived features              |
| Step 7  | Algorithm selection rationale                             |
| Step 8  | Train/test split preparation                              |
| Step 9  | Train & compare 4 models                                  |
| Step 10 | Deep dive — Random Forest evaluation                      |
| Step 11 | Feature importance analysis                               |
| Step 12 | 5-fold cross-validation                                   |
| Step 13 | Prediction function + example predictions                 |
| Step 14 | Save & load the model                                     |
| Step 15 | Summary & next steps                                      |

---

## 📚 Dependencies

| Package        | Version | Purpose                           |
| -------------- | ------- | --------------------------------- |
| `pandas`       | 2.2.3   | Data loading and manipulation     |
| `numpy`        | 1.26.4  | Numerical operations              |
| `scikit-learn` | 1.6.1   | Random Forest, metrics, splitting |
| `xgboost`      | latest  | Comparison model                  |
| `joblib`       | 1.4.2   | Model serialisation               |
| `matplotlib`   | latest  | Plotting                          |
| `seaborn`      | latest  | Statistical visualisations        |
| `openpyxl`     | latest  | Reading `.xlsx` files             |

---

## 🔗 Related Repositories

- [`concrete-mix-api`](../concrete-mix-api) — FastAPI backend serving this model
- [`concrete-mix-flutter`](../concrete-mix-flutter) — Flutter mobile frontend
