#  Global Air Quality — Exploratory Data Science Project

A comprehensive end-to-end data science project on a global air quality dataset (10,000 records), covering the full pipeline from raw data ingestion to model interpretation. Developed as part of an Introduction to Data Science course.

---

##  Project Overview

This project analyzes global air quality data to understand pollution patterns, build predictive models for AQI (Air Quality Index) category classification, and derive actionable environmental insights.

**Dataset:** `global_air_quality_data_10000.csv` (stored on Google Drive)  
**Target Variable:** `AQI_Category` (Good / Moderate / Unhealthy / Hazardous)  
**Records:** 10,000 rows across 12 features

---

##  Features & Columns

| Type | Columns |
|------|---------|
| Pollutants | PM2.5, PM10, NO2, SO2, CO, O3 |
| Weather | Temperature, Humidity, Wind Speed |
| Temporal | Date (extracted: Year, Month, Day, DayOfWeek, Quarter, IsWeekend) |
| Target | AQI_Category |

---

##  Project Pipeline

The notebook is organized into the following phases:

| Phase | Description |
|-------|-------------|
| **1 — Setup** | Mount Google Drive, global imports, constants |
| **2 — Data Loading** | Load raw CSV, inspect shape, dtypes, head/tail |
| **3 — Statistical Summary** | Descriptive stats (mean, std, skewness, kurtosis, range) |
| **4 — Missing Value Analysis** | Heatmap, completeness table, row-level missingness |
| **5 — Outlier Detection** | IQR method, Z-score method, comparison, retention decision |
| **6 — Preprocessing** | Temporal feature extraction, StandardScaler, LabelEncoder |
| **7 — EDA** | Distribution plots, correlation heatmaps, pollutant–weather relationships |
| **8 — Feature Engineering** | Final feature set definition, feature importance (pre-model) |
| **9 — Model Training** | Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees + Cross-Validation |
| **10 — Model Evaluation** | Confusion matrices, accuracy, precision, recall, F1, ROC curves |
| **11 — Model Interpretation** | Feature importance, permutation importance, decision tree visualization, error analysis |
| **12 — Hyperparameter Tuning** | GridSearchCV for Random Forest, final model performance |

---

##  Visualizations Generated (30+ Figures)

| # | File | Description |
|---|------|-------------|
| 1 | `1_missing_data_analysis.png` | Missing data heatmap & completeness table |
| 2 | `2_outlier_detection_iqr_boxplots.png` | IQR boxplots for all features |
| 3 | `3_outlier_comparison_methods.png` | IQR vs Z-score outlier comparison |
| ... | `...` | Distribution plots, correlation heatmaps, model comparison charts |
| 26 | `26_model_accuracy_comparison.png` | Bar chart of model accuracies |
| 27 | `27_confusion_matrices_all.png` | Confusion matrices for all 5 models |
| 28 | `28_confusion_matrix_best_model.png` | Detailed confusion matrix (best model) |
| 29 | `29_comprehensive_metrics.png` | All metrics side-by-side |
| 30 | `30_roc_curves_all.png` | ROC curves (One-vs-Rest, all models) |
| 34 | `34_feature_importance_rf.png` | Random Forest feature importance + cumulative |
| 35 | `35_decision_tree_structure.png` | Decision tree (depth 3) |
| 36 | `36_error_analysis.png` | Misclassification pattern heatmap |

---

##  Models Used

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline linear classifier |
| K-Nearest Neighbors | Distance-based, sensitive to scale |
| Decision Tree | Interpretable, visualized to depth 3 |
| **Random Forest** | **Best performer** — ensemble, robust to noise |
| Extra Trees | Extremely randomized trees variant |

**Best Model:** Random Forest  
**Why:** Ensemble averaging reduces overfitting; handles non-linear patterns; robust to class imbalance after SMOTE.

---

##  Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Google Colab | Notebook runtime |
| pandas / numpy | Data manipulation |
| matplotlib / seaborn | Visualization |
| scikit-learn | ML models, preprocessing, evaluation |
| scipy / statsmodels | Statistical analysis, seasonal decomposition |
| imbalanced-learn | SMOTE & RandomOverSampler for class imbalance |

---

##  How to Run

1. Open the notebook in **Google Colab**
2. Mount your Google Drive when prompted
3. Place the dataset at:  
   `MyDrive/global_air_quality_data_10000.csv`
4. Run all cells top to bottom
5. All outputs (figures + cleaned CSV) are saved to `MyDrive/`

---

##  Known Limitations

- **Zero missing values** — unusual for real sensor data; likely synthetic/pre-cleaned dataset
- **Target leakage** — `AQI_Category` is mathematically derived from pollutant values, inflating model accuracy
- **Uniform distribution** — makes classification easier than real-world scenarios
- **Generalization** — models trained on synthetic data may not transfer to real sensor deployments

---

##  Repository Structure

```
├── AQI 10K Analysis with python.ipynb  # Main analysis notebook
├── README.md                           # Project documentation
├── Requirements.txt                    # Python dependencies
├── .gitignore                          # Files to exclude from Git
├── Summary Report                      # Futher folder 
├── global_air_quality_data_10000.csv   # Dataset of 10K Rows
└── Complete Report.pdf                 # Deeper Analysis Report


```

---

##  Author

Daniyal Ah.
Introduction to Data Science — Course Project  
Notebook developed and analyzed in Google Colab
