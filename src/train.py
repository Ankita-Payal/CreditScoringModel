import argparse
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def build_preprocessor():
    numeric_features = ["income","age","employment_length","debt_to_income","num_delinquencies",
                        "credit_utilization","credit_history_years","num_open_accounts",
                        "has_mortgage","has_auto_loan","payment_history_score","inquiries_last_6m"]
    categorical_features = ["region"]
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        ]
    )
    return preprocess, numeric_features, categorical_features

def main(data_path):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["creditworthy"])
    y = df["creditworthy"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    preprocess, _, _ = build_preprocessor()

    models = {
        "LogisticRegression": LogisticRegression(max_iter=200),
        "DecisionTree": DecisionTreeClassifier(random_state=42, max_depth=None),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    metrics_summary = {}
    best_name, best_pipe, best_score = None, None, -1

    for name, clf in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocess), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:,1]
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        metrics_summary[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc)
        }

        with open("reports/{}_classification_report.txt".format(name), "w") as f:
            f.write(classification_report(y_test, y_pred))

        if roc_auc > best_score:
            best_score = roc_auc
            best_name = name
            best_pipe = pipe

    with open("reports/metrics_summary.json", "w") as f:
        json.dump({"best_model": best_name, "metrics": metrics_summary}, f, indent=2)

    joblib.dump(best_pipe, "models/{}_pipeline.pkl".format(best_name))
    print("Best model:", best_name)
    print(json.dumps(metrics_summary[best_name], indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    args = parser.parse_args()
    main(args.data)
