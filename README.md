# Week 2: Prepare the Data

Data cleaning, missing-value imputation, one-hot encoding, feature scaling, and leak-free 80/20 train-test splitting on the Titanic dataset using `pandas` and `scikit-learn`.

## Links
* **Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1GAT8zhRLLlmKqVDXhmDfXlYGH9FCUrVw?usp=sharing)

## Repository Contents
* `Week2_Prepare_Data_Colab.ipynb` — Google Colab notebook covering missing-value handling, one-hot encoding, `StandardScaler` normalization, 80/20 stratified train-test split, and top 5 feature selection.
* `Week2_Prepare_Data_Report.pdf` / `Week2_Prepare_Data_Report.docx` — 3-page formatted report with code, screenshots, feature selection rationale, and Colab link.
* `screenshots/` — Pipeline output snapshot, before-vs-after scaling KDE plot, scaled statistics table, and feature correlation chart.
* `generate_deliverables.py` — Script to reproduce all screenshots, charts, DOCX, and PDF locally.
* `requirements.txt` — Python dependencies.

## Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_deliverables.py
```
