# Sleep Health & Lifestyle — Data Mining Project (Python)

Project that applies **classification**, **clustering** and **association rule mining (Apriori)** on the *Sleep Health & Lifestyle* dataset.

## What’s inside
### Part A — Classification (Sleep Disorder Prediction)
Models implemented and compared:
- Decision Tree (C4.5-style, entropy)
- kNN
- Gaussian Naive Bayes
- Random Forest
- AdaBoost

Preprocessing:
- Missing target values are filled with `"None"`
- Blood Pressure split into `Systolic` / `Diastolic`
- Numerical scaling + one-hot encoding via `ColumnTransformer`
- Evaluation: train/test split + 5-fold Stratified CV
- Hyperparameter tuning (RandomizedSearchCV) for kNN & Random Forest

Script: `src/SleepingBreathing_Classification.py`

### Part B — Clustering
Numeric feature scaling + clustering methods:
- K-Means + Elbow + Silhouette
- Hierarchical (Ward) + dendrogram
- DBSCAN + k-distance graph

Script: `src/SleepingBreathing_Clustering.py`

### Part C — Association Rules (Apriori)
- Discretization of numeric features (Age, Sleep Duration, Stress, HR, etc.)
- One-hot encoding transactions
- Apriori frequent itemsets + association rules (confidence/lift)
- Exports CSV results in `outputs/`

Script: `src/SleepingBreathing_Apriori.py`

## Data
This repo does not include the dataset file.
Place the dataset as:
`data/Sleep_health_and_lifestyle_dataset.csv`

## How to run
```bash
pip install -r requirements.txt

python -m src.SleepingBreathing_Classification
python -m src.SleepingBreathing_Clustering
python -m src.SleepingBreathing_Apriori

## Notes

This project was originally developed in the context of an academic data mining course.
It is published here for educational and portfolio purposes.

The dataset is not included in this repository.
