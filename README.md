# AutoForge-ML

AutoForge-ML is a transparent AutoML assistant for tabular data. It will help a
user upload a CSV file, understand the data, train baseline machine-learning
models, and see a plain-language explanation of each automated decision.

## Current status

Phase 3: Deterministic data cleaning and decision log complete.

AutoForge-ML can now:
- Upload CSV files
- Read comma, semicolon, tab, and pipe-delimited files
- Try UTF-8, Latin-1, and CP1252 encodings
- Reject empty, header-only, and one-column datasets
- Preview the uploaded dataset
- Let the user choose a target column
- Validate that the target has usable, non-missing values
- Detect whether the task is classification or regression
- Summarize dataset overview (rows, columns, deep memory usage, duplicate rows, column-type counts)
- Profile every column (role, data type, missing counts/percentages, whitespace-only counts/percentages, unique counts/ratios, sample values)
- Analyze real-valued numerical columns (mean, std, min, quartiles, median, max, IQR, skewness, zeros, negatives, infinities, IQR outliers)
- Summarize complex-valued columns separately without discarding imaginary components
- Detect diagnostic data-quality warnings (missingness, whitespace-only values, constant columns, identifier-like columns, high cardinality, high correlation, skew, outliers, infinite values, duplicates)
- Profile classification targets (class counts, percentages, majority class, imbalance ratio/warning) and regression targets (valid count, quartiles, IQR, skewness, infinite count)
- Clean datasets deterministically on a separate copy without modifying the uploaded DataFrame or nested mutable objects
- Normalize whitespace-only strings to missing values without automatic numeric conversion
- Detect exact full-row duplicates by default (`report_only`), with optional `keep_first`, `keep_last`, and `drop_all` policies and preserved source row indices
- Handle positive and negative infinities in real-valued numerical columns (`to_nan`, `drop_rows`, or `report_only`) while leaving complex columns untouched
- Report missing values (preserved for Phase 4 imputation), constant columns, and unsupported/mixed columns without silently dropping or coercing them
- Record every applied, reported, and skipped operation in a JSON-serializable cleaning decision log and summary displayed in the Streamlit UI

## What you need

- Python 3.11 or newer
- Git

## First-time setup on Windows

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell says that scripts are disabled, run this once in the same
PowerShell window, then activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Run the app

With the virtual environment activated:

```powershell
streamlit run app.py
```

Streamlit will open AutoForge-ML in your browser.

## Run tests

With the virtual environment activated:

```powershell
python -m pytest
```

## Project layout

```text
app.py                 Streamlit application entry point
autoforge_ml/          Reusable pipeline code
tests/                 Automated checks
data/sample/           Small, permitted demonstration datasets
docs/                  Team decisions and project notes
outputs/               Generated reports and models (not committed)
```

## Team workflow

1. Create an Issue for a task.
2. Make a branch from `main`.
3. Make one focused change.
4. Open a Pull Request for the other teammate to review.
5. Merge it only after it works locally.

Never commit uploaded private datasets, trained-model files, passwords, or API
keys.
