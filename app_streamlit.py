import streamlit as st
from app.controller import MLController
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# -------------------------------
# Controller
# -------------------------------
if "ml_controller" not in st.session_state:
    st.session_state.ml_controller = MLController()

ml_controller = st.session_state.ml_controller

# -------------------------------
# Session State Initialization
# -------------------------------
if "single_results" not in st.session_state:
    st.session_state.single_results = None

if "comparison_results" not in st.session_state:
    st.session_state.comparison_results = None


# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction System",
    layout="wide"
)

# -------------------------------
# Header
# -------------------------------
st.title("Customer Churn Prediction System")
st.caption("Machine Learning Model Comparison Dashboard")
st.divider()

# -------------------------------
# Sidebar Controls (ONLY place for buttons)
# -------------------------------
st.sidebar.header("Controls")

selected_model = st.sidebar.selectbox(
    "Select Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Support Vector Machine",
        "Neural Network (MLP)"
    ]
)

# ---- Train & Evaluate (SINGLE MODEL) ----
if st.sidebar.button("Train & Evaluate"):
    with st.spinner("Training and evaluating model..."):
        try:
            st.session_state.single_results = ml_controller.run_pipeline(selected_model)
            st.success("Single model evaluation completed")
        except Exception as e:
            st.error(str(e))


# ---- Run Full Comparison ----
if st.sidebar.button("Run Full Comparison"):
    with st.spinner("Running full model comparison..."):
        results = ml_controller.run_full_comparison()
        st.success("Full model comparison completed")

        st.session_state.comparison_results = results
        st.session_state.best_model = results.get("best_model")



# -------------------------------
# Metrics & Recommendation
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Model Performance Metrics")

    if st.session_state.single_results:
        metrics = st.session_state.single_results["metrics"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        c2.metric("Precision", f"{metrics['precision']:.4f}")
        c3.metric("Recall", f"{metrics['recall']:.4f}")

        c1.metric("F1 Score", f"{metrics['f1_score']:.4f}")
        c2.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] else "N/A"
        )
    else:
        st.info("Run a single model to see performance metrics.")


with col2:
    st.subheader("Recommended Model")

    if st.session_state.comparison_results:
        best_model, score = st.session_state.comparison_results["best_model"]
        st.success(f"⭐ Best Model: {best_model} (ROC-AUC: {score:.4f})")
    else:
        st.info("Best model will appear after full comparison.")


st.divider()

# -------------------------------
# Model Comparison Table
# -------------------------------
st.subheader("Model Comparison")

if st.session_state.comparison_results:
    st.dataframe(
        st.session_state.comparison_results["comparison_df"],
        use_container_width=True
    )
else:
    st.info("Run full comparison to see model comparison.")


# -------------------------------
# Plots
# -------------------------------
col3, col4 = st.columns(2)

with col3:
    st.subheader("Confusion Matrix")

    if st.session_state.single_results:
        cm = st.session_state.single_results.get("confusion_matrix")

        if cm is not None and cm.shape == (2, 2):
            fig, ax = plt.subplots()
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"],
                ax=ax
            )
            st.pyplot(fig)
        else:
            st.warning("Confusion matrix not available.")
    else:
        st.info("Run a single model to view confusion matrix.")


with col4:
    st.subheader("ROC Curve")

    # Show ROC only if SINGLE model results exist
    if st.session_state.single_results:

        results = st.session_state.single_results
        roc_auc = results["metrics"].get("roc_auc")

        if isinstance(roc_auc, (int, float)):
            st.metric("ROC-AUC Score", f"{roc_auc:.4f}")
        else:
            st.warning("ROC-AUC not available for this model.")

    else:
        st.info("Run a single model to view ROC-AUC score.")
    
st.divider()


# =========================================================
# Explainability & Business Insights
# =========================================================

st.subheader("Explainability & Business Insights")

# ---------------------------------
# Check if SINGLE model results exist
# ---------------------------------
if st.session_state.single_results:

    results = st.session_state.single_results

    # =====================================================
    # FEATURE IMPORTANCE (Tree-based models)
    # =====================================================
    if results.get("feature_importance") is not None:

        fi_df = results["feature_importance"]

        st.markdown("### 🔍 Top Influential Features")

        fig, ax = plt.subplots(figsize=(6, 4))

        sns.barplot(
            data=fi_df,
            x="importance",
            y="feature",
            palette="Blues_r",
            ax=ax
        )

        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Feature")
        ax.set_title("Feature Importance")

        st.pyplot(fig)

    else:
        st.info("Feature importance available only for tree-based models.")

    # =====================================================
    # BUSINESS INTERPRETATION TEXT
    # =====================================================
    if results.get("business_insights"):

        st.markdown("### 🧠 Business Interpretation")

        for insight in results["business_insights"]:
            st.success(f"• {insight}")

else:
    st.info("Run a single model to see explainability and business insights.")


# =========================================================
# Executive Summary
# =========================================================

st.subheader("📋 Executive Summary")

if st.session_state.single_results and \
   st.session_state.single_results.get("executive_summary"):

    st.info(st.session_state.single_results["executive_summary"])

else:
    st.info("Run a single model to generate executive summary.")


# -------------------------------
# Real-Time Prediction Interface
# -------------------------------
st.divider()
st.subheader("🔮 Predict Customer Churn (Live)")

if st.session_state.get("best_model") is not None:

    st.markdown("Enter customer details:")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        total_charges = st.number_input("Total Charges", 0.0, 10000.0, 2500.0)

    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    if st.button("Predict Churn"):

        try:
            prediction = ml_controller.predict_single_customer({
                "tenure": tenure,
                "Total Spend": total_charges
            })

            if prediction == 1:
                st.error("⚠️ High Risk: Customer likely to churn")
            else:
                st.success("✅ Customer likely to stay")

        except Exception as e:
            st.error(str(e))

else:
    st.info("Run full model comparison first to enable live predictions.")
