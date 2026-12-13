# %% [markdown]
# # CM2604 Machine Learning – Coursework Part 01
# ## Telco Customer Churn Prediction (Binary Classification)
#
# **Student:** Menura Damhiru Panditharathna (2522800)
#
# **Goal:** predict whether a customer will churn (`Churn = Yes`) using KNN, Logistic Regression and Random Forest.
#
# **Notebook structure**
# 1. Setup and data loading
# 2. Task 1 – Exploratory Data Analysis (EDA)
# 3. Corpus preparation – cleaning, feature engineering, encoding, splitting, scaling
# 4. Task 2 – Models: Experiment A (default hyperparameters) and Experiment B (tuned with GridSearchCV)
# 5. Evaluation and comparison (F1, Recall, Precision, Accuracy, ROC-AUC, confusion matrices, ROC curves)
# 6. Feature importance / interpretation (used for the ethics discussion in Task 3)

# %% [markdown]
# ## 1. Setup and data loading

# %%
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             RocCurveDisplay, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42            # fixed seed so every result can be reproduced
os.makedirs("figures", exist_ok=True)

# %%
# The dataset is the public IBM "Telco Customer Churn" file (same file as on Kaggle).
# In Colab: upload the CSV, or the notebook downloads it from the public IBM GitHub copy.
LOCAL_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
df_raw = pd.read_csv(LOCAL_PATH if os.path.exists(LOCAL_PATH) else URL)
df = df_raw.copy()
print("Shape:", df.shape)
df.head()

# %%
df.info()

# %%
df.describe()

# %% [markdown]
# ## 2. Task 1 – Exploratory Data Analysis
# ### 2.1 Data quality checks

# %%
# TotalCharges is stored as text because some rows contain a blank string " "
print("Data type of TotalCharges:", df["TotalCharges"].dtype)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Missing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nRows with missing TotalCharges (look at tenure):")
print(df.loc[df["TotalCharges"].isnull(), ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]])
print("\nDuplicate rows:", df.duplicated().sum(), "| Duplicate customerIDs:", df["customerID"].duplicated().sum())

# %%
# Unique values of each categorical column - checks for structural errors / inconsistent labels
for col in df.select_dtypes(include="object").columns.drop("customerID"):
    print(f"{col:17s}: {df[col].unique().tolist()}")

# %% [markdown]
# ### 2.2 Target class distribution

# %%
churn_counts = df["Churn"].value_counts()
print(churn_counts)
print((df["Churn"].value_counts(normalize=True) * 100).round(2))

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x="Churn", data=df, palette=["#4C72B0", "#DD8452"], ax=ax)
for p in ax.patches:
    ax.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom")
ax.set_title("Fig 1. Class distribution of Churn")
plt.tight_layout(); plt.savefig("figures/fig1_class_distribution.png", dpi=150); plt.show()

# %% [markdown]
# ### 2.3 Numerical features

# %%
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, element="step", stat="density",
                 common_norm=False, ax=axes[0, i])
    axes[0, i].set_title(f"{col} distribution by Churn")
    sns.boxplot(data=df, x="Churn", y=col, ax=axes[1, i])
    axes[1, i].set_title(f"{col} boxplot by Churn")
fig.suptitle("Fig 2. Numerical features vs Churn", fontsize=14)
plt.tight_layout(); plt.savefig("figures/fig2_numerical.png", dpi=150); plt.show()

# %%
# Outlier check with the IQR rule (values outside Q1-1.5*IQR, Q3+1.5*IQR)
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    print(f"{col:15s} outliers (IQR rule): {n_out}")
print("\nSkewness:\n", df[num_cols].skew().round(3))
print("\nMedians by churn:\n", df.groupby("Churn")[num_cols].median())

# %% [markdown]
# ### 2.4 Categorical features – churn rate per category

# %%
cat_cols = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
churn_flag = (df["Churn"] == "Yes").astype(int)
overall = churn_flag.mean()

fig, axes = plt.subplots(4, 4, figsize=(20, 18))
for ax, col in zip(axes.flatten(), cat_cols):
    rate = churn_flag.groupby(df[col]).mean().sort_values(ascending=False) * 100
    sns.barplot(x=rate.index.astype(str), y=rate.values, ax=ax, color="#DD8452")
    ax.axhline(overall * 100, ls="--", c="k", lw=1)
    ax.set_title(col); ax.set_ylabel("Churn rate (%)"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
fig.suptitle("Fig 3. Churn rate (%) per category (dashed line = overall 26.5%)", fontsize=16)
plt.tight_layout(); plt.savefig("figures/fig3_categorical_churn_rate.png", dpi=120); plt.show()

# %%
# Churn rate tables for the most important categorical features
for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "SeniorCitizen"]:
    print(pd.crosstab(df[col], df["Churn"], normalize="index").mul(100).round(1), "\n")

# %% [markdown]
# ### 2.5 Tenure groups and correlation

# %%
tenure_bins = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"])
rate = churn_flag.groupby(tenure_bins).mean() * 100
print("Churn rate by tenure group (months):\n", rate.round(1))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.barplot(x=rate.index.astype(str), y=rate.values, color="#DD8452", ax=axes[0])
axes[0].set_title("Churn rate (%) by tenure group (months)"); axes[0].set_ylabel("Churn rate (%)")
corr = df[num_cols].assign(SeniorCitizen=df["SeniorCitizen"], Churn=churn_flag).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
axes[1].set_title("Correlation matrix (numerical features + Churn)")
fig.suptitle("Fig 4. Tenure groups and correlations", fontsize=14)
plt.tight_layout(); plt.savefig("figures/fig4_tenure_corr.png", dpi=150); plt.show()

# %%
# Scatter: tenure vs MonthlyCharges coloured by churn
fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(data=df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.4, s=15, ax=ax)
ax.set_title("Fig 5. Tenure vs MonthlyCharges by Churn")
plt.tight_layout(); plt.savefig("figures/fig5_scatter.png", dpi=150); plt.show()

# %% [markdown]
# **Key EDA insights** (documented in the report):
# * Imbalanced target: 73.5% No vs 26.5% Yes → accuracy alone is misleading; use F1/recall/ROC-AUC and stratified splits.
# * Month-to-month contracts churn ~43% vs ~3% for two-year contracts.
# * Fibre-optic customers and electronic-check payers churn much more.
# * Customers without OnlineSecurity / TechSupport churn more.
# * Churn is concentrated in the first 12 months of tenure; churners have higher monthly charges.
# * TotalCharges is strongly correlated with tenure (≈0.83) → multicollinearity to consider.
# * gender and PhoneService show almost no difference in churn rate.

# %% [markdown]
# ## 3. Corpus preparation (data cleaning + feature engineering)

# %%
data = df_raw.copy()

# (1) Remove irrelevant column - customerID is a unique identifier with no predictive value
data = data.drop(columns=["customerID"])

# (2) Fix data type + missing values: blank TotalCharges belong to customers with tenure = 0
#     (new customers who have not been billed yet), so the correct value is 0, not the mean.
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data.loc[data["tenure"] == 0, "TotalCharges"] = 0.0
assert data["TotalCharges"].isnull().sum() == 0

# (3) Fix structural redundancy: "No internet service" / "No phone service" mean the same as "No"
#     for the add-on column (the information is already in InternetService / PhoneService).
service_cols = ["MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
for col in service_cols:
    data[col] = data[col].replace({"No internet service": "No", "No phone service": "No"})

# (4) Duplicates: none in raw data; we keep the check for completeness
print("Duplicates after dropping customerID:", data.duplicated().sum(),
      "(identical attribute profiles of different customers - kept, they are real customers)")

# %%
# (5) Feature engineering
addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
              "StreamingTV", "StreamingMovies"]
data["NumAddOnServices"] = (data[addon_cols] == "Yes").sum(axis=1)          # how "engaged" a customer is
data["AvgMonthlySpend"] = np.where(data["tenure"] > 0,
                                   data["TotalCharges"] / data["tenure"],
                                   data["MonthlyCharges"])                   # historical average charge
data["IsNewCustomer"] = (data["tenure"] <= 12).astype(int)                  # high-risk first year (from EDA)
print(data[["NumAddOnServices", "AvgMonthlySpend", "IsNewCustomer"]].describe().round(2))
print("\nChurn rate by number of add-on services:\n",
      (data.groupby("NumAddOnServices")["Churn"].apply(lambda s: (s == "Yes").mean()) * 100).round(1))

# %%
# (6) Encoding
# Binary Yes/No columns -> 1/0 ; gender -> 1 = Male
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"] + service_cols
for col in binary_cols:
    data[col] = data[col].map({"Yes": 1, "No": 0})
data["gender"] = data["gender"].map({"Male": 1, "Female": 0})

# Nominal multi-class columns -> One-Hot Encoding (no natural order, so label encoding would add fake order).
# drop_first=True avoids the dummy-variable trap (perfect multicollinearity) for Logistic Regression.
data = pd.get_dummies(data, columns=["InternetService", "Contract", "PaymentMethod"], drop_first=True, dtype=int)
data.columns = [c.replace(" ", "_").replace("(", "").replace(")", "") for c in data.columns]
assert data.isnull().sum().sum() == 0
print("Final shape:", data.shape)
data.head()

# %%
# (7) Feature / target split and stratified train-test split (80/20)
X = data.drop(columns=["Churn"])
y = data["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Churn rate train: %.3f | test: %.3f" % (y_train.mean(), y_test.mean()))

# %% [markdown]
# **(8) Scaling.** KNN uses Euclidean/Manhattan distance and Logistic Regression uses gradient-based optimisation with regularisation,
# so both need features on the same scale → `StandardScaler` (Z-score). Random Forest splits on thresholds, so it is scale-invariant and is
# trained on unscaled data. The scaler is placed **inside a Pipeline** so it is fitted only on the training folds during
# cross-validation (prevents data leakage from the test/validation data).

# %%
num_features = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumAddOnServices"]
print("Features used (%d):" % X.shape[1], list(X.columns))

# %% [markdown]
# ## 4. Task 2 – Model implementation
# **Evaluation metric choice:** the positive class (churn) is the minority (26.5%) and missing a churner (False Negative) costs the
# business a customer, so the main selection metric is **F1-score of the churn class** (balances precision and recall).
# Recall and ROC-AUC are reported as supporting metrics. Accuracy is reported but not used for selection.
#
# **Validation strategy:** Stratified 5-fold cross-validation on the training set (keeps the 26.5% ratio in every fold); the test
# set is used only once at the end.

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def evaluate(model, name, setting):
    """Fit-free evaluation of an already fitted model on the held-out test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {"Model": name, "Setting": setting,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC_AUC": roc_auc_score(y_test, y_prob)}

results = []

# %% [markdown]
# ### 4.1 Experiment A – baseline models (default hyperparameters)

# %%
baseline_models = {
    "KNN": Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())]),
    "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
}
for name, model in baseline_models.items():
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    model.fit(X_train, y_train)
    r = evaluate(model, name, "A: Default")
    r["CV_F1"] = cv_f1.mean()
    r["Train_F1"] = f1_score(y_train, model.predict(X_train))
    results.append(r)
    print(f"{name:20s} CV-F1={cv_f1.mean():.3f}±{cv_f1.std():.3f} | train-F1={r['Train_F1']:.3f} | test-F1={r['F1']:.3f}")

# %% [markdown]
# Note the Random Forest baseline: train F1 ≈ 1.0 but test F1 much lower → **overfitting** (fully grown trees memorise the training data).
#
# ### 4.2 Experiment B – hyperparameter tuning with GridSearchCV (scoring = F1)
# #### KNN

# %%
knn_pipe = Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier())])
knn_grid = {
    "clf__n_neighbors": list(range(3, 52, 2)),   # odd k avoids ties in a binary vote
    "clf__weights": ["uniform", "distance"],
    "clf__p": [1, 2],                             # 1 = Manhattan, 2 = Euclidean distance
}
knn_gs = GridSearchCV(knn_pipe, knn_grid, cv=cv, scoring="f1", n_jobs=-1)
knn_gs.fit(X_train, y_train)
print("Best KNN params:", knn_gs.best_params_, "| best CV F1 = %.4f" % knn_gs.best_score_)

# %%
# k vs CV F1 curve (Euclidean, uniform) - shows the bias/variance effect of k
cvres = pd.DataFrame(knn_gs.cv_results_)
fig, ax = plt.subplots(figsize=(8, 4))
for (w, p), g in cvres.groupby(["param_clf__weights", "param_clf__p"]):
    ax.plot(g["param_clf__n_neighbors"], g["mean_test_score"], marker=".", label=f"weights={w}, p={p}")
ax.set_xlabel("k (n_neighbors)"); ax.set_ylabel("Mean CV F1"); ax.legend()
ax.set_title("Fig 6. KNN: effect of k on cross-validated F1")
plt.tight_layout(); plt.savefig("figures/fig6_knn_k.png", dpi=150); plt.show()

# %% [markdown]
# #### Logistic Regression

# %%
lr_pipe = Pipeline([("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=5000, solver="liblinear", random_state=RANDOM_STATE))])
lr_grid = {
    "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],    # inverse regularisation strength
    "clf__penalty": ["l1", "l2"],                 # Lasso vs Ridge regularisation
    "clf__class_weight": [None, "balanced"],      # 'balanced' up-weights the minority churn class
}
lr_gs = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring="f1", n_jobs=-1)
lr_gs.fit(X_train, y_train)
print("Best LR params:", lr_gs.best_params_, "| best CV F1 = %.4f" % lr_gs.best_score_)

# %% [markdown]
# #### Random Forest

# %%
rf_grid = {
    "n_estimators": [100, 300],
    "max_depth": [None, 8, 12],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", "log2"],
    "class_weight": [None, "balanced"],
}
rf_gs = GridSearchCV(RandomForestClassifier(random_state=RANDOM_STATE), rf_grid,
                     cv=cv, scoring="f1", n_jobs=-1)
rf_gs.fit(X_train, y_train)
print("Best RF params:", rf_gs.best_params_, "| best CV F1 = %.4f" % rf_gs.best_score_)

# %%
tuned_models = {"KNN": knn_gs, "Logistic Regression": lr_gs, "Random Forest": rf_gs}
for name, gs in tuned_models.items():
    r = evaluate(gs.best_estimator_, name, "B: Tuned")
    r["CV_F1"] = gs.best_score_
    r["Train_F1"] = f1_score(y_train, gs.best_estimator_.predict(X_train))
    results.append(r)

# %% [markdown]
# ## 5. Evaluation and comparison

# %%
res_df = pd.DataFrame(results)[["Model", "Setting", "CV_F1", "Train_F1", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]]
res_df = res_df.sort_values(["Model", "Setting"]).reset_index(drop=True)
res_df.to_csv("figures/results_table.csv", index=False)
res_df.round(4)

# %%
fig, ax = plt.subplots(figsize=(11, 5))
plot_df = res_df.melt(id_vars=["Model", "Setting"], value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                      var_name="Metric", value_name="Score")
plot_df["Experiment"] = plot_df["Model"] + " (" + plot_df["Setting"].str[0] + ")"
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Experiment", ax=ax)
ax.set_ylim(0, 1); ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Fig 7. Test-set metrics: A = default, B = tuned")
plt.tight_layout(); plt.savefig("figures/fig7_metric_comparison.png", dpi=150); plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, gs) in zip(axes, tuned_models.items()):
    ConfusionMatrixDisplay.from_estimator(gs.best_estimator_, X_test, y_test,
                                          display_labels=["No churn", "Churn"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{name} (tuned)")
fig.suptitle("Fig 8. Confusion matrices on the test set (tuned models)")
plt.tight_layout(); plt.savefig("figures/fig8_confusion_matrices.png", dpi=150); plt.show()

for name, gs in tuned_models.items():
    print(f"===== {name} (tuned) =====")
    print(classification_report(y_test, gs.best_estimator_.predict(X_test), target_names=["No churn", "Churn"], digits=3))

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, gs in tuned_models.items():
    RocCurveDisplay.from_estimator(gs.best_estimator_, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.set_title("Fig 9. ROC curves (tuned models, test set)"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig("figures/fig9_roc.png", dpi=150); plt.show()

# %% [markdown]
# ## 6. Model interpretation (supports the AI-ethics discussion)

# %%
lr_best = lr_gs.best_estimator_.named_steps["clf"]
coef = pd.Series(lr_best.coef_[0], index=X.columns).sort_values()
rf_imp = pd.Series(rf_gs.best_estimator_.feature_importances_, index=X.columns).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
coef.plot.barh(ax=axes[0], color=np.where(coef > 0, "#DD8452", "#4C72B0"))
axes[0].set_title("Logistic Regression coefficients (scaled features)\n+ = increases churn odds")
rf_imp.tail(15).plot.barh(ax=axes[1], color="#55A868")
axes[1].set_title("Random Forest – top 15 feature importances (Gini)")
fig.suptitle("Fig 10. What drives the predictions?")
plt.tight_layout(); plt.savefig("figures/fig10_importance.png", dpi=150); plt.show()
print("Top LR coefficients:\n", coef.reindex(coef.abs().sort_values(ascending=False).index).head(8).round(3))
print("\nTop RF importances:\n", rf_imp.sort_values(ascending=False).head(8).round(3))

# %%
# Fairness check: does the chosen model behave differently for sensitive groups?
best_name = res_df[res_df.Setting == "B: Tuned"].sort_values("F1", ascending=False).iloc[0]["Model"]
best_model = tuned_models[best_name].best_estimator_
pred = best_model.predict(X_test)
group_df = pd.DataFrame({"y": y_test.values, "pred": pred,
                         "gender": np.where(X_test["gender"] == 1, "Male", "Female"),
                         "senior": np.where(X_test["SeniorCitizen"] == 1, "Senior", "Non-senior")})
rows = []
for attr in ["gender", "senior"]:
    for grp, g in group_df.groupby(attr):
        rows.append({"Attribute": attr, "Group": grp, "n": len(g),
                     "Actual churn rate": g.y.mean(), "Predicted churn rate": g.pred.mean(),
                     "Recall": recall_score(g.y, g.pred), "Precision": precision_score(g.y, g.pred)})
fair_df = pd.DataFrame(rows).round(3)
fair_df.to_csv("figures/fairness_table.csv", index=False)
print("Best model by test F1:", best_name)
fair_df

# %%
# Ethics experiment: remove sensitive attributes (gender, SeniorCitizen) and retrain the tuned Random Forest.
# If performance barely changes, the sensitive attributes are not needed and can be removed (data minimisation).
sensitive = ["gender", "SeniorCitizen"]
rf_fair = RandomForestClassifier(random_state=RANDOM_STATE, **rf_gs.best_params_)
rf_fair.fit(X_train.drop(columns=sensitive), y_train)
p = rf_fair.predict(X_test.drop(columns=sensitive))
pr = rf_fair.predict_proba(X_test.drop(columns=sensitive))[:, 1]
print("Tuned RF WITH sensitive attributes   : F1=%.4f  Recall=%.4f  AUC=%.4f" %
      (res_df.query("Model=='Random Forest' and Setting=='B: Tuned'")["F1"].iloc[0],
       res_df.query("Model=='Random Forest' and Setting=='B: Tuned'")["Recall"].iloc[0],
       res_df.query("Model=='Random Forest' and Setting=='B: Tuned'")["ROC_AUC"].iloc[0]))
print("Tuned RF WITHOUT gender & SeniorCitizen: F1=%.4f  Recall=%.4f  AUC=%.4f" %
      (f1_score(y_test, p), recall_score(y_test, p), roc_auc_score(y_test, pr)))

# %% [markdown]
# ## 7. Summary
# * The results table compares all three algorithms in both experimental settings (A: default, B: tuned).
# * Selection metric: F1 of the churn class (supported by recall and ROC-AUC) because of class imbalance.
# * See the report for discussion of results, AI-ethics strategies, post-deployment strategies, limitations and future work.
