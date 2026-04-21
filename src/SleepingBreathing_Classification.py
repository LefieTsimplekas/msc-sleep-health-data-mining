from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from .data_preprocessing import load_and_preprocess_sleep_data
except ImportError:
    from data_preprocessing import load_and_preprocess_sleep_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "Sleep_health_and_lifestyle_dataset.csv"

# ======================================
# Load and preprocess data
df = load_and_preprocess_sleep_data(DATASET_PATH)
df["Sleep Disorder"].value_counts().plot(kind="bar")
plt.show()
print(df["Sleep Disorder"].value_counts())
X = df.drop(columns=["Sleep Disorder"])

# ======================================
# Target encoding
map_y = {
    "None": 0,
    "Insomnia": 1,
    "Sleep Apnea": 2,
}
y = df["Sleep Disorder"].map(map_y).values

target_names = ["None", "Insomnia", "Sleep Apnea"]
cat_cols = [c for c in X.columns if X[c].dtype == "object"]
num_cols = [c for c in X.columns if c not in cat_cols]

# ======================================
# Preprocess (sparse ok for most, dense for GaussianNB)
preprocess_sparse = ColumnTransformer(
    [
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

preprocess_dense = ColumnTransformer(
    [
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ],
    sparse_threshold=0,
)

# ======================================
# Models initialization
models = {
    "C4.5 (Decision Tree, entropy)": DecisionTreeClassifier(criterion="entropy", random_state=123),
    "kNN": KNeighborsClassifier(n_neighbors=5, algorithm="brute"),
    "Naive Bayes (GaussianNB)": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=123),
    "AdaBoost": AdaBoostClassifier(random_state=123),
}
pipelines = {}
for name, model in models.items():
    if "Naive Bayes" in name:
        pipelines[name] = Pipeline([("prep", preprocess_dense), ("clf", model)])
    else:
        pipelines[name] = Pipeline([("prep", preprocess_sparse), ("clf", model)])

# ======================================
# Model evaluation with cross-validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
}
rows = []
for name, pipe in pipelines.items():
    cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    rows.append(
        {
            "Model": name,
            "CV Accuracy (mean)": np.mean(cvres["test_accuracy"]),
            "CV F1-macro (mean)": np.mean(cvres["test_f1_macro"]),
            "CV Precision-macro (mean)": np.mean(cvres["test_precision_macro"]),
            "CV Recall-macro (mean)": np.mean(cvres["test_recall_macro"]),
        }
    )
res = pd.DataFrame(rows).sort_values("CV F1-macro (mean)", ascending=False)
print(res.to_string(index=False))

# ======================================
# Hyperparameter tuning with RandomizedSearchCV
param_dists = {
    "kNN": {
        "clf__n_neighbors": np.arange(3, 41, 2),
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],
    },
    "Random Forest": {
        "clf__n_estimators": [200, 300, 500],
        "clf__max_depth": [None, 10, 20, 30],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__class_weight": [None, "balanced"],
    },
}
tuned_models = {}
tuned_cv_rows = []
for model_name in ["kNN", "Random Forest"]:
    search = RandomizedSearchCV(
        pipelines[model_name],
        param_dists[model_name],
        n_iter=30,
        scoring="f1_macro",
        cv=cv,
        random_state=123,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    tuned_models[model_name] = search.best_estimator_
    tuned_cv_rows.append({"Model": model_name, "Best CV F1-macro (tuned)": search.best_score_})
tuned_cv_df = pd.DataFrame(tuned_cv_rows)
print("\nTUNED CV RESULTS")
print(tuned_cv_df)

comparison_rows = []

# ======================================
# Baseline test
for model_name in ["kNN", "Random Forest"]:
    pipe = pipelines[model_name].fit(X_train, y_train)
    pred = pipe.predict(X_test)
    comparison_rows.append(
        {
            "Model": model_name,
            "Version": "Baseline",
            "Test F1-macro": f1_score(y_test, pred, average="macro"),
        }
    )

# ======================================
# Tuned test
for model_name, pipe in tuned_models.items():
    pred = pipe.predict(X_test)
    comparison_rows.append(
        {
            "Model": model_name,
            "Version": "Tuned",
            "Test F1-macro": f1_score(y_test, pred, average="macro"),
        }
    )

# ======================================
# Comparison
comparison_df = pd.DataFrame(comparison_rows)
print("\nBASELINE vs TUNED (TEST SET)")
print(comparison_df)
best_model_name = res.iloc[0]["Model"]
best_pipe = pipelines[best_model_name].fit(X_train, y_train)
y_pred = best_pipe.predict(X_test)
print("\nBEST:", best_model_name)
print(classification_report(y_test, y_pred, target_names=target_names))
print("Confusion Matrix(rows=true,cols=pred:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))
