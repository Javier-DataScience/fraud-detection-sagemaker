import joblib
from sklearn.metrics import roc_auc_score, average_precision_score
from data import load_split
from pathlib import Path

MODEL_PATH = Path("/home/sagemaker-user/mle_sagemaker_project/models/model.pkl")

def evaluate():
    X_test, y_test = load_split("test")

    model = joblib.load(MODEL_PATH)
    preds = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, preds)
    pr_auc = average_precision_score(y_test, preds)

    print(f"Test ROC-AUC: {roc_auc:.4f}")
    print(f"Test PR-AUC: {pr_auc:.4f}")

if __name__ == "__main__":
    evaluate()
