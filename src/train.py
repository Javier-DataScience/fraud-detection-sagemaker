import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score
from data import load_split
from pathlib import Path

MODEL_PATH = Path("/home/sagemaker-user/mle_sagemaker_project/models/model.pkl")

def train():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        class_weight=None,
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )

    model.fit(X_train, y_train)

    val_preds = model.predict_proba(X_val)[:, 1]
    pr_auc = average_precision_score(y_val, val_preds)

    print(f"Validation PR-AUC: {pr_auc:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("Modelo guardado en:", MODEL_PATH)

if __name__ == "__main__":
    train()
