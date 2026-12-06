# Phishing URL Detector

A Python project for exploring URL-based phishing indicators, comparing
classification models, and serving predictions in a Streamlit application.

## Project status

- [x] Inspect and clean the source dataset.
- [x] Extract URL-based features.
- [ ] Train and evaluate Gaussian Naive Bayes, KNN, and MLP classifiers.
- [ ] Add model visualizations and an interactive Streamlit app.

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
