import pandas as pd

from ml_engine.preprocessing import load_data, preprocess_data
from ml_engine.models import get_models
from ml_engine.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curve,
    get_feature_importance
)



class MLController:
    def __init__(self):
        self.preprocessor = None
        self.all_results = {}   # stores metrics for all trained models

    def run_pipeline(self, selected_model_name):
        """
        Runs the full ML pipeline:
        Data Loading -> Preprocessing -> Training -> Evaluation
        """

        # -------------------------
        # 1. Load Data
        # -------------------------
        train_path = "data/raw/customer_churn_dataset-training-master.csv"
        test_path = "data/raw/customer_churn_dataset-testing-master.csv"

        train_df, test_df = load_data(train_path, test_path)

        # -------------------------
        # 2. Preprocess Data
        # -------------------------
        X_train, X_test, y_train, y_test, preprocessor = preprocess_data(
            train_df, test_df
        )
        self.preprocessor = preprocessor
        feature_names = preprocessor.get_feature_names_out()


        # -------------------------
        # 3. Train Model
        # -------------------------
        models = get_models()
        if selected_model_name not in models:
            raise ValueError(f"Model '{selected_model_name}' not found")

        model = models[selected_model_name]

        print(f"[INFO] Training model: {selected_model_name}")
        model.fit(X_train, y_train)
        print(f"[INFO] Training completed: {selected_model_name}")
        
        feature_importance = None
        
        if selected_model_name in ["Random Forest", "Gradient Boosting"]:
            feature_importance = get_feature_importance(
                model,
                feature_names,
                top_n=10
            )
        
        business_insights = []

        if feature_importance is not None:
            for _, row in feature_importance.iterrows():
                feature = row["feature"]
                importance = row["importance"]

                if "tenure" in feature.lower():
                    business_insights.append(
                        "Customers with shorter tenure are more likely to churn. "
                        "Retention programs should focus on new customers."
                    )

                elif "monthly" in feature.lower() or "charges" in feature.lower():
                    business_insights.append(
                        "Higher monthly charges increase churn risk. "
                        "Discounts or personalized pricing may help retain customers."
                    )

                elif "contract" in feature.lower():
                    business_insights.append(
                        "Customers on short-term contracts churn more. "
                        "Encouraging long-term contracts can improve retention."
                    )

                elif "payment" in feature.lower():
                    business_insights.append(
                        "Payment method influences churn. "
                        "Simplifying payment options may reduce churn."
                    )
                    
        business_insights = list(set(business_insights))



        # -------------------------
        # 4. Evaluate Model
        # -------------------------
        results = evaluate_model(model, X_test, y_test)

        metrics = results
        cm = results["confusion_matrix"]
        roc_auc = results["roc_auc"]

        # -------------------------
        # 5. Store results for comparison
        # -------------------------
        self.all_results[selected_model_name] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"]
        }

        comparison_df = pd.DataFrame.from_dict(
            self.all_results,
            orient="index"
        )

        # -------------------------
        # 6. Best model selection
        # -------------------------
        comparison_df["primary_score"] = comparison_df.apply(
            lambda row: row["roc_auc"]
            if pd.notna(row["roc_auc"])
            else row["f1_score"],
            axis=1
        )

        best_model_name = comparison_df["primary_score"].idxmax()
        best_model_score = comparison_df.loc[best_model_name, "primary_score"]

        # -------------------------
        # 7. Generate Plots
        # -------------------------
        plot_confusion_matrix(cm, selected_model_name)

        if roc_auc is not None:
            plot_roc_curve(roc_auc, selected_model_name)
            
        print(feature_importance)
        print(business_insights)
        
        # -------------------------
        # 8. Return results to GUI
        # -------------------------
        return {
            "metrics": metrics,
            "confusion_matrix": cm,
            "roc_auc": roc_auc,
            "comparison_table": comparison_df,
            "best_model": best_model_name,
            "best_score": best_model_score,
            "feature_importance": feature_importance,
            "business_insights": business_insights
        }
        
