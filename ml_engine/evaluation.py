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
import numpy as np


# ------------------ METRICS ------------------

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


# ------------------ PLOTTING (RETURN FIGURES ONLY) ------------------

def plot_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(4, 3))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix – {model_name}")

    plt.tight_layout()
    return fig


def plot_roc_curve(roc_auc, model_name):
    fig, ax = plt.subplots(figsize=(4, 3))

    ax.text(
        0.5, 0.5,
        f"ROC-AUC = {roc_auc:.3f}",
        ha="center",
        va="center",
        fontsize=14
    )

    ax.set_title(f"ROC Summary – {model_name}")
    ax.axis("off")

    plt.tight_layout()
    return fig

# ------------------ FEATURE IMPORTANCE ------------------

def get_feature_importance(model, feature_names, top_n=10):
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
