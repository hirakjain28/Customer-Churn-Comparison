# 📊 Customer Churn Prediction – Interactive ML Model Comparison System

An end-to-end **machine learning application** that preprocesses large-scale customer data, trains and evaluates multiple classification models, and presents results through a **clean, interactive desktop GUI** built using Python and Tkinter.

This project focuses on **model comparison, evaluation, and interpretability**, rather than just fitting a single model.

---

## 🚀 Project Highlights

- Handles **large real-world dataset** (~500K records)
- Implements a **complete ML pipeline**
- Supports **multiple machine learning models**
- Displays **evaluation metrics and visualizations**
- Interactive **GUI for model selection and comparison**
- Clean, modular, and scalable project architecture

---

## 🧠 Problem Statement

Customer churn is a major challenge for subscription-based businesses.  
The goal of this project is to **predict whether a customer will churn** and to **compare the performance of different machine learning models** under the same preprocessing and evaluation conditions.

---

## 📂 Dataset

- **Source:** Kaggle – Customer Churn Dataset  
- **Size:** ~500,000 records  
- **Type:** Tabular, real-world business data  

### Target Variable

- `Churn`
  - `0` → No churn
  - `1` → Churn

---

## ⚙️ Machine Learning Pipeline

The system follows an **industry-grade machine learning workflow**:

1. Data loading and validation  
2. Handling missing values  
3. Feature preprocessing  
   - Numerical imputation (median)
   - Categorical imputation (most frequent)
   - One-hot encoding
   - Feature scaling  
4. Model training  
5. Model evaluation  
6. Visualization and GUI presentation  

---

## 🤖 Models Implemented

The following models are trained and evaluated using the same preprocessing pipeline:

- Logistic Regression  
- Decision Tree Classifier  
- Random Forest Classifier  

Each model can be selected dynamically from the GUI.

---

## 📈 Evaluation Metrics

Models are evaluated using standard classification metrics:

- Accuracy  
- Precision  
- Recall  
- F1-score  
- ROC-AUC  
- Confusion Matrix  
- ROC Curve  

These metrics help in understanding both **predictive performance** and **error distribution**.

---

## 🖥️ Graphical User Interface (GUI)

The project includes a **desktop GUI built using Tkinter** that allows users to:

- Select a machine learning model
- Train and evaluate the model with a single click
- View evaluation metrics in real time
- Visualize confusion matrix and ROC curve
- Observe training status updates

The GUI is designed to be **clean, centered, and screenshot-ready**, making the results easy to understand and present.

---

## 🏗️ Project Structure

```text
Customer-Churn-Comparison/
│
├── data/
│   └── raw/
│       ├── customer_churn_dataset-training-master.csv
│       └── customer_churn_dataset-testing-master.csv
│
├── ml_engine/
│   ├── preprocessing.py
│   ├── models.py
│   └── evaluation.py
│
├── app/
│   └── controller.py
│
├── gui/
│   └── main_gui.py
│
├── main.py
└── README.md
```

---

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2️⃣ Run the Application

```bash
streamlit run app_streamlit.py
```

> **Note:**  
> The project uses module-based imports, so it must be run using  
> `python -m main` instead of `python main.py`.

---

## 🧪 Implementation Details

- Uses **pipelines and column transformers** for safe preprocessing
- Prevents data leakage
- Handles missing values correctly in real-world datasets
- Uses **threading** to keep the GUI responsive during model training
- Clean separation of concerns:
  - Machine learning logic
  - Controller logic
  - GUI logic

---

## 📌 Key Learnings

- Handling missing values in large datasets
- Designing reusable and scalable ML pipelines
- Comparing ML models fairly
- Integrating machine learning systems with GUI applications
- Python package structure and modular design
- Presenting ML results in a user-friendly way

---

## 🔮 Future Enhancements

- Model comparison table (side-by-side metrics)
- Feature importance visualization
- Export predictions and metrics to CSV
- Hyperparameter tuning
- Support for additional ML models
- GUI theme customization

---

## 👤 Author

**Hirak Jain**  
B.Tech – Computer Science & Engineering (Data Science)

---

## ⭐ Acknowledgements

- Kaggle for providing the dataset  
- Scikit-learn documentation  
- Open-source Python community  

---

### 📢 Final Note

This project was built to demonstrate **real-world machine learning understanding**, focusing on **pipeline design, model comparison, evaluation, and presentation**, which are crucial skills in practical ML applications.
