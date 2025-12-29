from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


def get_models():
    """
    Returns a dictionary of ML models for churn prediction
    """

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
        ),

        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42
        )
    }

    return models
