# Data

## Breast Cancer Wisconsin (Diagnostic)
Nothing to download: scikit-learn ships a copy (`sklearn.datasets.load_breast_cancer`).
569 patients (212 malignant), 30 features = 10 nuclear characteristics x {mean, SE, worst}.
Source: Wolberg, Mangasarian, Street & Street (1993), UCI Machine Learning Repository,
doi:10.24432/C5DW2B (CC BY 4.0).

## UCI Heart Disease
1. Download `heart+disease.zip` from https://archive.ics.uci.edu/dataset/45/heart+disease
2. Put it (still zipped) at `data/raw/heart/heart+disease.zip`.

The loader reads the four `processed.*.data` files (Cleveland 303, Hungary 294,
Switzerland 123, VA Long Beach 200 patients) and Peter Turney's cost files in
`costs/` (`heart-disease.expense`, `heart-disease.group`). Source: Janosi,
Steinbrunn, Pfisterer & Detrano (1989), doi:10.24432/C52P4X (CC BY 4.0).
The zip is not committed to git; everything else is derived from it at run time.

Cleaning decisions (see `onemoretest/heart_tests.py`): `?` is missing,
cholesterol = 0 is treated as "not measured", categorical codes are one-hot
encoded, and the label is `num > 0`.
