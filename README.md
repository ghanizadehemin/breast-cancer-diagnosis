# Breast Cancer Diagnosis (Random Forest)

A machine learning project that classifies breast tumors as **benign (B)** or **malignant (M)** from measurements of cell nuclei, using a Random Forest classifier built with scikit-learn.

## Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). I downloaded the CSV version from Kaggle and trained the model on it.

- 569 samples, 30 numeric features (mean, standard error and "worst" value of 10 nucleus measurements such as radius, texture, perimeter, area and concavity)
- Target: `diagnosis` (M = malignant, B = benign)

The data file is not part of my own work. Credit goes to the dataset authors (Wolberg, Mangasarian, Street and Street) and the UCI repository. Please check the dataset page for its license and citation details.

## Method

1. Drop the unused `id` and empty `Unnamed: 32` columns and encode the label (M = 1, B = 0).
2. Stratified train/test split (85% / 15%, `random_state=42`).
3. Standardize features with `StandardScaler` (fitted on the training set only, to avoid data leakage).
4. Train a `RandomForestClassifier` with 100 trees.
5. Evaluate on the held-out test set (86 samples).

## Results

| Metric | Value |
|---|---|
| Accuracy | 98.84% |
| Malignant precision / recall | 1.00 / 0.97 |
| Benign precision / recall | 0.98 / 1.00 |

Confusion matrix (rows = true class, columns = predicted):

|  | Pred. benign | Pred. malignant |
|---|---|---|
| **True benign** | 54 | 0 |
| **True malignant** | 1 | 31 |

### Limitations

- **One missed malignant case.** The model classified 1 of the 32 malignant test samples as benign (a false negative, malignant recall 0.97). In cancer diagnosis this is the more serious kind of error, because a missed tumor can delay treatment, so recall on the malignant class matters more here than overall accuracy.
- **Small, single split.** The numbers come from one train/test split with only 86 test samples, so they are an estimate and not a guarantee of real-world performance. Cross-validation would give a more reliable picture.

## How to run

```bash
git clone https://github.com/ghanizadehemin/breast-cancer-diagnosis.git
cd breast-cancer-diagnosis
pip install -r requirements.txt
```

Place the dataset file as `data.csv` next to the notebook, then open `cancer_diagnosis.ipynb` in Jupyter and run all cells from top to bottom.

## Disclaimer

This is an educational project. It is **not** a medical device and must not be used for real diagnosis or treatment decisions.
