# Sleep Health & Lifestyle Data Mining

Portfolio-ready Python project that applies supervised and unsupervised data mining techniques to the **Sleep Health and Lifestyle** dataset. The repository combines **classification**, **clustering**, and **association rule mining** to explore patterns related to sleep disorders and health indicators.

## Project Overview

This project was developed as part of an academic data mining assignment and then reorganized into a cleaner repository structure for portfolio presentation. The work focuses on three complementary tasks:

- predicting sleep disorder categories with classification models
- identifying behavioral and physiological groupings with clustering
- discovering interpretable co-occurrence patterns with Apriori association rules

## Methods Used

### 1. Classification

File: `src/SleepingBreathing_Classification.py`

Models compared:

- Decision Tree
- k-Nearest Neighbors
- Gaussian Naive Bayes
- Random Forest
- AdaBoost

Pipeline features:

- missing target values filled with `None`
- blood pressure split into `Systolic` and `Diastolic`
- numerical scaling with `StandardScaler`
- categorical encoding with `OneHotEncoder`
- train/test split plus 5-fold stratified cross-validation
- RandomizedSearchCV tuning for kNN and Random Forest

### 2. Clustering

File: `src/SleepingBreathing_Clustering.py`

Techniques used:

- K-Means with elbow and silhouette analysis
- Hierarchical clustering with Ward linkage and dendrogram
- DBSCAN with k-distance inspection

### 3. Association Rules

File: `src/SleepingBreathing_Apriori.py`

Process:

- discretization of continuous variables into interpretable categories
- transaction encoding with `mlxtend`
- frequent itemset generation using Apriori
- rule filtering using confidence and lift

Generated CSV outputs are saved to `outputs/`.

## Project Structure

```text
.
|-- src/        Python source code
|-- data/       local dataset files (ignored by git)
|-- outputs/    generated CSV/XLSX results (ignored by git)
|-- docs/       reports and exported figures
```

## Key Findings

Based on the saved Apriori outputs in `outputs/`:

- age group `56_65` is strongly associated with `Sleep Apnea` in several high-lift rules
- combinations involving age, heart rate, sleep quality, and steps repeatedly appear in positive sleep-disorder association rules
- the strongest saved positive rule has lift above `10`, suggesting a notable co-occurrence pattern rather than a random match

Example from the saved results:

- `Age_group=56_65 -> Sleep Disorder=Sleep Apnea, Stress_cat=Low`
  with confidence `0.848` and lift `10.578`

## Dataset

Expected file location:

`data/Sleep_health_and_lifestyle_dataset.csv`

The dataset is intentionally excluded from version control to keep the repository lightweight.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Recommended: create a virtual environment first.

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

## Run

```bash
python -m src.SleepingBreathing_Classification
python -m src.SleepingBreathing_Clustering
python -m src.SleepingBreathing_Apriori
```

## Portfolio Notes

- the repository is organized for readability and reproducibility
- source code is separated from data, outputs, and documentation
- generated reports and figures are available in [`docs`](</c:/Users/lefte/Desktop/GitHub Projects/msc-sleep-helath-data-mining/docs>)
- the code has been updated to use repo-relative paths instead of fragile root-level file assumptions

## Current Limitation

I was able to reorganize and document the repository, but full runtime verification is still pending because the local Python launcher / virtual environment in this machine is currently broken. The project structure and script paths are ready, but recreating the environment before publishing would be a good final step.
