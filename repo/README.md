# Interpretable breast cancer prediction (DLBDSME01, Task 1)

CRISP-DM project: clean and explore the Wisconsin Diagnostic Breast Cancer data, compare seven models with nested
cross-validation, select an interpretable logistic regression, analyse its errors and serve it in a dashboard.

Run from the repository root:

    pip install -r requirements.txt
    python src/01_clean_eda.py        # cleaning, quality log, EDA figures
    python src/02_train_evaluate.py   # nested CV of all candidates (several minutes)
    python src/03_final_model.py      # final model, interpretation, error analysis, dashboard data
    # dashboard/dashboard.html is built from dashboard/template.html + dashboard_data.json

Random seed 42 everywhere. Raw data in data/raw/ is never modified.
