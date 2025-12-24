from ml_engine.preprocessing import load_data, preprocess_data
from ml_engine.models import get_model
from ml_engine.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve
)


class MLController:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metrics = None
        self.confusion_matrix = None
        self.roc_fig = None
        self.cm_fig = None

    def run_pipeline(self, model_name):
        """
        Runs the full ML pipeline:
        Data Loading -> Preprocessing -> Training -> Evaluation
        """

        # Paths
        train_path = "data/raw/customer_churn_dataset-training-master.csv"
        test_path = "data/raw/customer_churn_dataset-testing-master.csv"

        # 1. Load Data
        train_df, test_df = load_data(train_path, test_path)

        # 2. Preprocess Data
        X_train, X_test, y_train, y_test, preprocessor = preprocess_data(
            train_df, test_df
        )

        self.preprocessor = preprocessor

        # 3. Train Model
        model = get_model(model_name, X_train, y_train)
        self.model = model

        # 4. Evaluate Model
        metrics, cm, y_prob = evaluate_model(model, X_test, y_test)

        self.metrics = metrics
        self.confusion_matrix = cm

        # 5. Generate Plots
        self.cm_fig = plot_confusion_matrix(cm)

        if y_prob is not None:
            self.roc_fig = plot_roc_curve(y_test, y_prob)
        else:
            self.roc_fig = None

        return {
            "metrics": metrics,
            "confusion_matrix_fig": self.cm_fig,
            "roc_curve_fig": self.roc_fig
        }
