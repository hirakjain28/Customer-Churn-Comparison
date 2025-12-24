from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def get_model(model_name, X_train, y_train):
    """
    model_name: string chosen by user or controller
    """
    if model_name == "Logistic Regression":
        return train_logistic_regression(X_train, y_train)

    elif model_name == "Decision Tree":
        return train_decision_tree(X_train, y_train)

    elif model_name == "Random Forest":
        return train_random_forest(X_train, y_train)

    else:
        raise ValueError("Unsupported model selected")
