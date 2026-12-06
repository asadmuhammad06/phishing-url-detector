# Phishing URL Detector

A Python project for exploring URL-based phishing indicators, comparing
classification models, and serving predictions in a Streamlit application.

## Project status

- [x] Inspect and clean the source dataset.
- [x] Extract URL-based features.
- [x] Train and evaluate Gaussian Naive Bayes, KNN, and MLP classifiers.
- [x] Add model visualizations and an interactive Streamlit app.

## Dataset

Place `PhiUSIIL_Phishing_URL_Dataset.csv` in the project root. The dataset is
local-only and is excluded from Git along with generated artifacts.

The initial audit found 235,795 records and 56 columns. All records had the
expected number of fields; there were no missing cells or exact duplicate
records. The binary `label` column contains 100,945 records labeled `0` and
134,850 labeled `1`. There are 425 repeated URL occurrences; these are kept
because the full records differ, and none of the repeated URLs had conflicting
labels. One text cell had surrounding whitespace.

Clean the source CSV with:

```powershell
python -m phishing_detector.data
```

By default, this writes `artifacts/cleaned_dataset.csv`. The cleaner trims
surrounding text whitespace, validates required columns, missing values, and
binary labels, and removes exact duplicate records. It deliberately does not
collapse distinct records that happen to contain the same URL.

The feature extractor in `phishing_detector/features.py` derives numeric
lexical features from each URL, such as URL/host/path lengths, character
counts, HTTPS/IP-host flags, and suspicious keyword indicators. It does not
visit URLs or make DNS or other network requests.

## Setup

Use the project virtual environment and install dependencies with:

```powershell
python -m pip install -r requirements.txt
```

## Tests

Run the focused dataset-cleaning tests with:

```powershell
python -m unittest discover -s tests
```

After cleaning, train the classifiers and create local model and evaluation
artifacts with:

```powershell
python -m phishing_detector.modeling
```

Once training has completed, launch the application with:

```powershell
streamlit run app.py
```

Training uses a stratified 80/20 holdout split grouped by URL, so repeated
URLs cannot appear in both training and test sets. The reported precision,
recall, and F1 score treat label `0` (phishing) as the positive class.
Evaluation on 47,151 held-out records produced:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | 99.28% | 99.94% | 98.38% | 99.15% |
| KNN | 99.50% | 99.74% | 99.08% | 99.41% |
| MLP | 99.57% | 99.90% | 99.09% | 99.49% |

Confusion matrices, the model-comparison chart, fitted classifiers, and
full-precision metrics are written under `artifacts/models/` and are excluded
from Git. These results are from one held-out split and do not guarantee
performance on URLs or sources outside this dataset.
