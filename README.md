# CM2604 Machine Learning – Telco Customer Churn Prediction

Individual coursework (Part 01) – Menura Damhiru Panditharathna (2522800), IIT / RGU.

Binary classification of customer churn on the IBM **Telco Customer Churn** dataset (Kaggle) using
**KNN**, **Logistic Regression** and **Random Forest**, each in two settings:
A) default hyperparameters, B) tuned with `GridSearchCV` (stratified 5-fold CV, scoring = F1).

## Files
| Path | Contents |
|---|---|
| `Telco_Churn_Classification.ipynb` | Main Colab notebook (EDA, preprocessing, models, evaluation, ethics checks) with outputs |
| `telco_churn.py` | Same code as a plain Python script (cells marked with `# %%`) |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset (7,043 rows, 21 columns) |
| `figures/` | Exported figures and result tables |

## Run
**Google Colab:** open the notebook and run all cells. If `data/` is not present, it downloads the dataset
from the public IBM GitHub copy automatically.

**Locally:**
```bash
pip install -r requirements.txt
jupyter notebook Telco_Churn_Classification.ipynb
```

## Results (test set, churn class)
| Model | Setting | F1 | Recall | ROC-AUC |
|---|---|---|---|---|
| KNN | Default | 0.516 | 0.492 | 0.769 |
| KNN | Tuned (k=33, Manhattan) | 0.578 | 0.548 | 0.831 |
| Logistic Regression | Default | 0.583 | 0.524 | 0.841 |
| Logistic Regression | Tuned (C=1, L2, balanced) | 0.613 | 0.794 | 0.841 |
| Random Forest | Default | 0.536 | 0.476 | 0.829 |
| **Random Forest** | **Tuned (300 trees, depth 8, balanced)** | **0.635** | **0.797** | **0.846** |
