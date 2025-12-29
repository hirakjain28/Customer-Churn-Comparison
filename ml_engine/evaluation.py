from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "roc_auc": None
    }

    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            metrics["roc_auc"] = roc_auc_score(y_test, y_prob)
        except Exception:
            metrics["roc_auc"] = None

    return metrics


# ------------------ PLOTTING ------------------

def plot_confusion_matrix(cm, model_name):
    plt.figure(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix – {model_name}")
    plt.tight_layout()
    plt.show()


def plot_roc_curve(auc_score, model_name):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(4, 3))
    plt.text(
        0.5, 0.5,
        f"ROC-AUC = {auc_score:.3f}",
        ha="center",
        va="center",
        fontsize=12
    )
    plt.axis("off")
    plt.title(f"ROC Summary – {model_name}")
    plt.tight_layout()
    plt.show()
    
def get_feature_importance(model, feature_names, top_n=10):
    """
    Returns top N important features for tree-based models.
    """
    if not hasattr(model, "feature_importances_"):
        return None

    import pandas as pd

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="importance", ascending=False
    ).head(top_n)

    return importance_df

