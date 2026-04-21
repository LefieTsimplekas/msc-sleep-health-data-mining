# Sleep Health & Lifestyle Data Mining

Academic data mining project developed in the context of the **MSc in Business Analytics and Data Science**. The repository applies a set of core data mining techniques to the **Sleep Health and Lifestyle** dataset, combining predictive modeling, unsupervised learning, and association rule discovery.

## Project Context

This project was completed as part of coursework in data mining and analytics. Its objective is to explore how lifestyle and physiological variables relate to sleep disorder outcomes, and to demonstrate the practical application of different analytical techniques within a single end-to-end workflow.

The analysis focuses on three complementary tasks:

- classification of sleep disorder categories
- clustering of observations based on health and lifestyle features
- discovery of association rules through Apriori

## Objectives

- preprocess and structure the dataset for analysis
- compare multiple classification algorithms for sleep disorder prediction
- identify natural groupings in the dataset using clustering methods
- extract interpretable patterns and co-occurrence rules from discretized features
- present findings in a form suitable for academic reporting and reproducible experimentation

## Methods

### Classification

Implemented in `src/SleepingBreathing_Classification.py`.

Models evaluated:

- Decision Tree
- k-Nearest Neighbors
- Gaussian Naive Bayes
- Random Forest
- AdaBoost

Main steps:

- missing values in `Sleep Disorder` filled with `None`
- blood pressure split into `Systolic` and `Diastolic`
- numerical features scaled with `StandardScaler`
- categorical features encoded with `OneHotEncoder`
- train/test split and 5-fold stratified cross-validation
- hyperparameter tuning with `RandomizedSearchCV`

### Clustering

Implemented in `src/SleepingBreathing_Clustering.py`.

Methods applied:

- K-Means
- Hierarchical Clustering
- DBSCAN

Supporting techniques:

- elbow method
- silhouette analysis
- dendrogram inspection
- k-distance graph for DBSCAN parameter selection

### Association Rule Mining

Implemented in `src/SleepingBreathing_Apriori.py`.

Process:

- discretization of continuous variables into categorical intervals
- transaction encoding with `mlxtend`
- frequent itemset generation using Apriori
- extraction and filtering of rules using support, confidence, and lift

## Indicative Findings

Selected observations from the saved outputs include:

- the age group `56_65` appears strongly associated with `Sleep Apnea` across several positive association rules
- combinations involving age, heart rate, sleep quality, and daily steps recur in high-lift patterns
- one of the strongest saved rules is:
  `Age_group=56_65 -> Sleep Disorder=Sleep Apnea, Stress_cat=Low`
  with confidence `0.848` and lift `10.578`

These findings are included as indicative examples from the generated outputs and should be interpreted within the scope of the coursework dataset and methodology.

## Repository Structure

```text
.
|-- src/        Python source code
|-- data/       local dataset files
|-- outputs/    generated local results
|-- docs/       reports and exported figures
```

## Dataset

Expected dataset location:

`data/Sleep_health_and_lifestyle_dataset.csv`

The dataset is not tracked in the repository.

## Installation

```bash
pip install -r requirements.txt
```

Recommended virtual environment setup:

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the analyses with:

```bash
python -m src.SleepingBreathing_Classification
python -m src.SleepingBreathing_Clustering
python -m src.SleepingBreathing_Apriori
```

## Documentation

Supporting reports and exported figures are available in `docs/`.

## Academic Note

This repository is presented as an academic project from the **MSc in Business Analytics and Data Science** and is intended for educational and portfolio purposes.
