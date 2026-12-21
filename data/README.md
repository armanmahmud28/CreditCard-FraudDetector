# Dataset

This folder holds the dataset. The CSV file is **not** tracked by Git (it is ~150 MB and is listed in `.gitignore`).

## Download

1. Go to the Kaggle page: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
2. Sign in and click **Download**. You get a zip file.
3. Extract `creditcard.csv` and place it here:

```
data/creditcard.csv
```

The notebooks read the file from `../data/creditcard.csv`, so the name and location must match.

## Check that you have the right file

| Property | Expected value |
|---|---|
| Rows | 284,807 |
| Columns | 31 (`Time`, `V1`–`V28`, `Amount`, `Class`) |
| Fraud rows (`Class == 1`) | 492 |

## Generated files

`02_Preprocessing.ipynb` writes the train/test split to `data/processed/`. Those files are also ignored by Git and can be recreated at any time by re-running the notebook.

## Do not modify the original file

All cleaning (for example, removing duplicate rows) happens in memory inside the notebooks. `creditcard.csv` itself is never changed.
