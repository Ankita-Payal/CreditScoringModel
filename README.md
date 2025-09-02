# Credit Scoring Model

Predict an individual's creditworthiness using past financial data. This project uses classification algorithms (Logistic Regression, Decision Tree, Random Forest) and evaluates models using Precision, Recall, F1-Score, and ROC-AUC.

## Structure
```
credit_scoring_project/
  data/credit_data.csv
  src/train.py
  models/LogisticRegression_pipeline.pkl
  reports/
    metrics_summary.json
    *_classification_report.txt
  figures/
    roc_curves.png
    rf_feature_importances.png (if RandomForest is best)
```
## Quickstart
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Train & evaluate (reproducible):
   ```bash
   python src/train.py --data ./data/credit_data.csv
   ```

## Notes
- Preprocessing uses `StandardScaler` for numeric features and `OneHotEncoder` for categorical ones.
- The best model here (by ROC-AUC) was **LogisticRegression** on the synthetic dataset.
