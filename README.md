# Credit Card Fraud Detector

A student Machine Learning project that detects fraudulent credit card transactions in a **highly imbalanced** dataset (only 0.17 % fraud) using **Python** and **scikit-learn**.

The project's main lesson: **accuracy is misleading** on imbalanced data. A model that never detects any fraud still scores 99.83 % accuracy. The project shows how to evaluate fraud models properly with precision, recall, F1, Average Precision and threshold analysis, and compares class weighting, random undersampling and SMOTE.

---

## Table of contents

1. [Project objectives](#1-project-objectives)
2. [Dataset](#2-dataset)
3. [The class imbalance problem](#3-the-class-imbalance-problem)
4. [Technologies used](#4-technologies-used)
5. [Project structure](#5-project-structure)
6. [Installation](#6-installation)
7. [Downloading the dataset](#7-downloading-the-dataset)
8. [Running the notebooks](#8-running-the-notebooks)
9. [Models implemented](#9-models-implemented)
10. [Imbalance-handling techniques](#10-imbalance-handling-techniques)
11. [Evaluation metrics](#11-evaluation-metrics)
12. [Results](#12-results)
13. [Final model and observations](#13-final-model-and-observations)
14. [Limitations and future improvements](#14-limitations-and-future-improvements)

---

## 1. Project objectives

- Explore a real, imbalanced dataset (EDA).
- Preprocess it **without data leakage**: stratified split, and scaling fitted on training data only.
- Build a **baseline** and show why accuracy fails on imbalanced data.
- Train **Logistic Regression** and **Random Forest** classifiers.
- Handle imbalance with **`class_weight='balanced'`**, **random undersampling** and **SMOTE**.
- Evaluate with **precision, recall, F1, ROC-AUC, Average Precision**, confusion matrices and curves.
- Study how the **classification threshold** trades precision for recall.
- Select, save and reload a **final model**.

## 2. Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle, by the Machine Learning Group of ULB).

- Transactions made by European cardholders over **two days in September 2013**.
- **284,807** transactions, **492** of them fraudulent (**0.173 %**).
- 30 input features:
  - `Time`: seconds since the first transaction in the dataset
  - `Amount`: transaction amount
  - `V1`–`V28`: anonymised features produced by **PCA** (for customer privacy)
- Target `Class`: `1` = fraud, `0` = legitimate.
- No missing values; **1,081 exact duplicate rows** (removed before splitting, in memory only).

## 3. The class imbalance problem

| Class | Count | Share |
|---|---:|---:|
| Legitimate (0) | 284,315 | 99.827 % |
| Fraud (1) | 492 | 0.173 % |

![Class distribution](reports/class_distribution.png)

A "model" that always predicts *legitimate* is **99.83 % accurate** but catches **zero** frauds. Because of this, the project never selects models by accuracy. The real question is: **how many frauds do we catch (recall), and how many of our alerts are real (precision)?**

## 4. Technologies used

| Tool | Purpose |
|---|---|
| Python 3 | Programming language |
| NumPy, pandas | Data handling |
| Matplotlib, Seaborn | Visualisation |
| scikit-learn | Preprocessing, models, metrics, pipelines |
| imbalanced-learn | `RandomUnderSampler`, `SMOTE`, imblearn `Pipeline` |
| joblib | Saving and loading models |
| Jupyter Notebook | Main development and learning environment |

Tested with Python 3.14, scikit-learn 1.9.1, imbalanced-learn 0.14.2, pandas 2.3.3, NumPy 2.3.5.

## 5. Project structure

```
CreditCard-FraudDetector/
│
├── data/
│   └── README.md                 # how to download creditcard.csv (the CSV itself is git-ignored)
│
├── notebooks/
│   ├── 01_EDA.ipynb                          # exploratory data analysis
│   ├── 02_Preprocessing.ipynb                # duplicates, stratified split, scaling, saves the split
│   ├── 03_Baseline_and_Model_Training.ipynb  # Dummy, Logistic Regression, Random Forest
│   ├── 04_Imbalance_Handling.ipynb           # random undersampling and SMOTE
│   └── 05_Model_Evaluation.ipynb             # comparison, curves, thresholds, final model
│
├── models/
│   ├── .gitkeep
│   └── final_model.joblib        # the selected model (other models are re-created by the notebooks)
│
├── reports/                      # figures and the model comparison table produced by the notebooks
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Installation

```bash
git clone https://github.com/armanmahmud28/CreditCard-FraudDetector.git
cd CreditCard-FraudDetector

# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# Install the dependencies
pip install -r requirements.txt
```

## 7. Downloading the dataset

The dataset (~150 MB) is **not** stored in this repository.

1. Open <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> and sign in.
2. Click **Download** and extract the zip file.
3. Place `creditcard.csv` at:

```
data/creditcard.csv
```

Check that the file has **284,807 rows**, **31 columns** and **492 frauds**. See [`data/README.md`](data/README.md) for details.

> For the results below, `creditcard.csv` was taken from TensorFlow's public copy of this same Kaggle file. It was checked to match the Kaggle description exactly (284,807 rows, 31 columns, 492 frauds).

## 8. Running the notebooks

Start Jupyter from the project root:

```bash
jupyter notebook
```

Then open `notebooks/` and run the notebooks **in order**, because each one uses files created by the previous ones:

| Order | Notebook | Creates |
|---|---|---|
| 1 | `01_EDA.ipynb` | EDA figures in `reports/` |
| 2 | `02_Preprocessing.ipynb` | `data/processed/train.csv`, `data/processed/test.csv` |
| 3 | `03_Baseline_and_Model_Training.ipynb` | 5 models in `models/` |
| 4 | `04_Imbalance_Handling.ipynb` | 2 more models in `models/` |
| 5 | `05_Model_Evaluation.ipynb` | comparison table, figures, `models/final_model.joblib` |

Or run everything from the command line (about 2 minutes on a laptop):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb 02_Preprocessing.ipynb 03_Baseline_and_Model_Training.ipynb 04_Imbalance_Handling.ipynb 05_Model_Evaluation.ipynb
```

All randomness is fixed with `random_state=42`, so re-running gives the same numbers.

### Using the saved model

```python
import joblib
import pandas as pd

model = joblib.load("models/final_model.joblib")

# X must contain the 30 raw columns: Time, V1..V28, Amount (no scaling needed)
X = pd.read_csv("data/processed/test.csv").drop(columns="Class")
fraud_probability = model.predict_proba(X)[:, 1]
prediction = model.predict(X)          # 1 = fraud, uses the default 0.5 threshold
```

> The model file was saved with scikit-learn 1.9.1. Loading it with a very different scikit-learn version may fail; in that case, re-run the notebooks to recreate it.

## 9. Models implemented

| Model | Idea |
|---|---|
| **DummyClassifier** (`most_frequent`) | Baseline that always predicts "legitimate" |
| **Logistic Regression** | Weighted sum of features → sigmoid → probability of fraud. Linear decision boundary. Needs feature scaling, so `Time` and `Amount` are standardised inside a `Pipeline`. |
| **Random Forest** | 100 decision trees, each trained on a bootstrap sample with random feature subsets. The trees' votes are averaged. Learns non-linear patterns and does not need scaling. |

Both real models were trained with default settings and with `class_weight='balanced'`. No hyperparameter search was used, to keep the focus on imbalance and evaluation.

### Avoiding data leakage

- Duplicates are removed **before** splitting, so no identical row is in both sets.
- 80 / 20 split with **`stratify=y`** and `random_state=42`. Train: 226,980 rows (378 frauds); test: 56,746 rows (95 frauds).
- `StandardScaler` is fitted on the **training data only**, inside a `Pipeline`.
- Undersampling and SMOTE run inside an **imbalanced-learn `Pipeline`**, so they are applied **only during `fit()` on the training data**. The test set keeps its real 0.17 % fraud rate.
- The test set is saved once and is the **same untouched set** for every model. Notebook 05 checks its size and fraud count.

## 10. Imbalance-handling techniques

| Technique | How it works | Pros | Cons |
|---|---|---|---|
| `class_weight='balanced'` | Mistakes on fraud cost ~600× more than mistakes on legitimate rows during training (weights 300.24 vs 0.50) | No data is changed; one parameter | Large precision drop for Logistic Regression |
| **Random undersampling** | Randomly removes legitimate rows until both classes have 378 rows (756 rows in total) | Simple and very fast | Throws away > 99 % of legitimate data |
| **SMOTE** | Creates synthetic frauds on the line between a fraud and one of its 5 nearest fraud neighbours, until classes are equal (+226,224 synthetic rows) | Keeps all real data | Synthetic points may not look like real fraud; slower training; more false alarms |

![SMOTE illustration](reports/smote_illustration.png)

## 11. Evaluation metrics

|  | Predicted legit | Predicted fraud |
|---|---|---|
| **Actually legit** | True Negative (TN) | False Positive (FP): false alarm |
| **Actually fraud** | False Negative (FN): **missed fraud** | True Positive (TP): fraud caught |

- **Precision** = TP / (TP + FP): how many alerts are real fraud.
- **Recall** = TP / (TP + FN): how many frauds are caught.
- **F1-score**: the harmonic mean of precision and recall.
- **ROC-AUC**: ranking quality using the false positive *rate*. It can look excellent on imbalanced data even when there are many false alarms.
- **Average Precision (AP)**: the area under the Precision-Recall curve. **This is our main threshold-independent metric.**

**False Negatives are the costliest error:** a missed fraud means lost money and a fraudster who can keep using the card. A false alarm only inconveniences a customer and costs some review time. But if there are too many false alarms, the alert system becomes useless.

## 12. Results

All results are on the **same untouched test set** (56,746 transactions, 95 frauds), at the default threshold of 0.5 unless stated otherwise. Source: [`reports/model_comparison.csv`](reports/model_comparison.csv).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg Precision | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (always legit) | 0.9983 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0017 | 0 | 0 | 95 |
| Logistic Regression | 0.9991 | 0.8485 | 0.5895 | 0.6957 | 0.9563 | 0.6923 | 56 | 10 | 39 |
| LR (balanced) | 0.9752 | 0.0562 | **0.8737** | 0.1057 | **0.9658** | 0.6719 | 83 | 1,393 | 12 |
| LR + Undersampling | 0.9731 | 0.0519 | **0.8737** | 0.0980 | 0.9559 | 0.6182 | 83 | 1,516 | 12 |
| LR + SMOTE | 0.9737 | 0.0530 | **0.8737** | 0.1000 | 0.9619 | 0.6769 | 83 | 1,482 | 12 |
| Random Forest | 0.9995 | **0.9718** | 0.7263 | **0.8313** | 0.9239 | 0.7876 | 69 | 2 | 26 |
| **RF (balanced)** ✅ | 0.9995 | 0.9452 | 0.7263 | 0.8214 | 0.9391 | **0.8012** | 69 | 4 | 26 |

![Confusion matrices](reports/confusion_matrices.png)

| Precision-Recall curves | ROC curves |
|---|---|
| ![PR curves](reports/precision_recall_curves.png) | ![ROC curves](reports/roc_curves.png) |

### Threshold experiment (RF balanced)

| Threshold | Precision | Recall | F1 | Frauds caught | False alarms | Frauds missed |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 (default) | 0.945 | 0.726 | 0.821 | 69 | 4 | 26 |
| 0.4 | 0.933 | 0.737 | 0.824 | 70 | 5 | 25 |
| 0.3 | 0.913 | 0.768 | 0.834 | 73 | 7 | 22 |
| 0.2 | 0.865 | 0.811 | 0.837 | 77 | 12 | 18 |
| 0.1 | 0.716 | 0.821 | 0.765 | 78 | 31 | 17 |

![Threshold trade-off](reports/threshold_tradeoff.png)

Lowering the threshold flags transactions the model is less sure about. Recall rises and precision falls. The thresholds were only *observed* on the test set; a real threshold should be chosen on a separate validation set.

## 13. Final model and observations

**Selected model: Random Forest with `class_weight='balanced'`** (saved as `models/final_model.joblib`, default threshold 0.5).

**Why:**

- It has the **highest Average Precision (0.801)**, the best overall precision-recall balance.
- It catches **69 of 95 frauds** with only **4 false alarms** among 56,651 legitimate transactions.
- Compared with the default Random Forest, it catches the same frauds at 0.5 and ranks frauds better at lower thresholds (77 vs 73 caught at 0.2).
- Compared with rebalanced Logistic Regression, it catches 14 fewer frauds but raises about **1,390 fewer false alarms**. In those models, 94 % of alerts are false.
- The two Random Forests are very close (AP 0.801 vs 0.788). With only 95 test frauds, either would be a reasonable choice.

**Key observations:**

1. **Accuracy is useless here.** The dummy model's 99.83 % beats three real models.
2. **Class weighting, undersampling and SMOTE gave almost the same result** for Logistic Regression: recall rose from 0.59 to 0.87, but precision fell from 0.85 to about 0.05. *Whether* you rebalance mattered more than *how*.
3. **`class_weight='balanced'` barely changed the Random Forest**: the same 69 frauds were caught, with 2 more false alarms.
4. **ROC-AUC can mislead on imbalanced data.** Balanced Logistic Regression has the highest ROC-AUC (0.966) but 1,393 false alarms. The Random Forests have a lower ROC-AUC because they give 11–14 frauds a probability of exactly 0, but they are far better in the high-precision region that matters in practice.
5. **The threshold is a business lever.** Going from 0.5 to 0.2 catches 8 more frauds for 8 more false alarms, but some frauds (17 at 0.1) are invisible to the model at any threshold.

## 14. Limitations and future improvements

**Limitations**

- The model still **misses 26 of 95 test frauds (27 %)** at the default threshold.
- Only **95 frauds** in the test set: one fraud changes recall by about 1 percentage point, so small differences between models are not reliable.
- The `V1`–`V28` features are anonymised, so the model's decisions are hard to explain in business terms.
- The data covers only two days from 2013. Fraud patterns change over time.
- The random split mixes time periods. In real use, a model is trained on the past and used on the future.

**Future improvements**

- Choose the threshold on a **validation set** (or with cross-validation), using real costs of missed fraud and false alarms.
- Use **stratified k-fold cross-validation** for more reliable model comparisons.
- Do some light tuning of Random Forest hyperparameters (`max_depth`, `min_samples_leaf`, `n_estimators`).
- Try gradient boosting (for example scikit-learn's `HistGradientBoostingClassifier`).
- Use a **time-based** train/test split.
- Add simple engineered features such as hour-of-day.

---

*Dataset credit: Machine Learning Group, Université Libre de Bruxelles (ULB), via Kaggle. See the Kaggle page for its license terms.*
