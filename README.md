# Customer Churn Prediction System

An end-to-end Machine Learning web application built with **Python**, **Scikit-learn**, **Pandas**, **Plotly**, **Seaborn/Matplotlib**, and **Streamlit** to analyze telecom customer churn, compare ML classifiers, and predict individual or batch churn risk with actionable retention recommendations.

## Project Files

| File | Description |
| :--- | :--- |
| `app.py` | Complete Streamlit application (EDA, model training/evaluation, live predictor, batch CSV scoring) |
| `customer_churn_dataset.csv` | Dataset containing 1,500 customer records across 18 attributes |
| `requirements.txt` | Python package dependencies |
| `Customer_Churn_Project_Report.pdf` | Project report with overview, methodology, and UI/output screenshots |

## Features

- **Overview & Exploratory Data Analysis (EDA):** KPI metrics, churn breakdown by contract type, monthly charges, internet service, tenure distribution, and interactive dataset filtering.
- **Model Training & Evaluation:** Stratified 80/20 train-test split with a `ColumnTransformer` preprocessing pipeline (`StandardScaler` + `OneHotEncoder`) comparing:
  - Logistic Regression
  - Random Forest Classifier
  - Gradient Boosting Classifier
- **Evaluation Diagnostics:** Accuracy, Precision, Recall, F1-Score, ROC-AUC comparison table, Confusion Matrix heatmap, ROC curves, and top churn drivers.
- **Live Churn Predictor:** Interactive customer simulator outputting churn probability gauge, risk tier (`Low`, `Moderate`, `High`), and tailored retention actions.
- **Batch Prediction:** Upload a CSV file of customers and download scored churn predictions.

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
