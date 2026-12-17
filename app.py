"""Customer Churn Prediction System — Streamlit ML Application."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "customer_churn_dataset.csv"

NUMERIC_FEATURES = [
    "SeniorCitizen",
    "TenureMonths",
    "MonthlyCharges",
    "TotalCharges",
    "SupportTickets",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    """Load the customer churn CSV dataset from disk."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(
        df["MonthlyCharges"]
    )
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create a preprocessing transformer for numeric and categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


@st.cache_resource
def train_and_evaluate_models(
    df: pd.DataFrame,
) -> Tuple[
    Dict[str, Pipeline],
    pd.DataFrame,
    Dict[str, Dict[str, np.ndarray]],
    str,
]:
    """Train Logistic Regression, Random Forest, and Gradient Boosting pipelines."""
    X = df[FEATURE_COLUMNS]
    y = (df["Churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42
        ),
    }

    trained_pipelines: Dict[str, Pipeline] = {}
    metrics_rows: List[Dict[str, float | str]] = []
    eval_artifacts: Dict[str, Dict[str, np.ndarray]] = {}

    for name, estimator in estimators.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)

        trained_pipelines[name] = pipeline
        eval_artifacts[name] = {
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": roc_auc,
        }
        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
                "Precision": round(precision_score(y_test, y_pred) * 100, 2),
                "Recall": round(recall_score(y_test, y_pred) * 100, 2),
                "F1-Score": round(f1_score(y_test, y_pred) * 100, 2),
                "ROC-AUC": round(roc_auc * 100, 2),
            }
        )

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(by="ROC-AUC", ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(metrics_df.iloc[0]["Model"])
    return trained_pipelines, metrics_df, eval_artifacts, best_model_name


def extract_feature_importance(pipeline: Pipeline, top_n: int = 12) -> pd.DataFrame:
    """Extract top feature importances or absolute coefficients from a pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", ": ")
        for name in feature_names
    ]

    if hasattr(classifier, "feature_importances_"):
        scores = classifier.feature_importances_
    else:
        scores = np.abs(classifier.coef_[0])

    importance_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": scores})
        .sort_values(by="Importance", ascending=False)
        .head(top_n)
    )
    return importance_df


def generate_retention_recommendations(customer: Dict[str, object]) -> List[str]:
    """Return actionable retention tips based on customer risk attributes."""
    tips: List[str] = []
    if customer["Contract"] == "Month-to-month":
        tips.append(
            "Offer a discounted 1-year or 2-year contract upgrade to lock in retention."
        )
    if int(customer["TenureMonths"]) < 12:
        tips.append(
            "Enroll the customer in a first-year onboarding and loyalty check-in program."
        )
    if int(customer["SupportTickets"]) >= 3:
        tips.append(
            "Prioritize proactive technical escalation to resolve recurring support tickets."
        )
    if (
        customer["InternetService"] != "No"
        and customer["OnlineSecurity"] == "No"
        and customer["TechSupport"] == "No"
    ):
        tips.append(
            "Bundle complimentary Online Security or Tech Support for 3 months."
        )
    if customer["PaymentMethod"] == "Electronic check":
        tips.append(
            "Provide a small billing credit for switching to automatic bank/card payments."
        )
    if float(customer["MonthlyCharges"]) >= 80.0:
        tips.append(
            "Review plan tier and offer a tailored bundle discount to reduce bill shock."
        )
    if not tips:
        tips.append(
            "Maintain current engagement and reward loyalty with periodic perk offers."
        )
    return tips


def render_overview_tab(df: pd.DataFrame) -> None:
    """Render dataset KPIs, exploratory charts, and interactive table."""
    total_customers = len(df)
    churned_count = int((df["Churn"] == "Yes").sum())
    churn_rate = (churned_count / total_customers) * 100
    avg_monthly = df["MonthlyCharges"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned_count:,}")
    col3.metric("Overall Churn Rate", f"{churn_rate:.1f}%")
    col4.metric("Avg. Monthly Charge", f"${avg_monthly:.2f}")

    st.divider()

    chart_left, chart_right = st.columns(2)
    with chart_left:
        contract_churn = (
            df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
        )
        fig_contract = px.bar(
            contract_churn,
            x="Contract",
            y="Count",
            color="Churn",
            barmode="group",
            title="Customer Churn by Contract Type",
            color_discrete_map={"No": "#2563EB", "Yes": "#EF4444"},
        )
        fig_contract.update_layout(height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_contract, width="stretch")

    with chart_right:
        fig_charges = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            title="Monthly Charges Distribution by Churn Status",
            color_discrete_map={"No": "#2563EB", "Yes": "#EF4444"},
        )
        fig_charges.update_layout(height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_charges, width="stretch")

    chart_bottom_left, chart_bottom_right = st.columns(2)
    with chart_bottom_left:
        internet_rate = (
            df.assign(Churned=(df["Churn"] == "Yes").astype(int))
            .groupby("InternetService", as_index=False)["Churned"]
            .mean()
        )
        internet_rate["ChurnRate (%)"] = (internet_rate["Churned"] * 100).round(1)
        fig_internet = px.bar(
            internet_rate,
            x="InternetService",
            y="ChurnRate (%)",
            text="ChurnRate (%)",
            title="Churn Rate (%) by Internet Service",
            color="InternetService",
        )
        fig_internet.update_traces(textposition="outside")
        fig_internet.update_layout(
            height=340, showlegend=False, margin=dict(t=45, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_internet, width="stretch")

    with chart_bottom_right:
        fig_tenure = px.histogram(
            df,
            x="TenureMonths",
            color="Churn",
            nbins=24,
            barmode="overlay",
            title="Customer Tenure (Months) vs Churn",
            color_discrete_map={"No": "#2563EB", "Yes": "#EF4444"},
            opacity=0.7,
        )
        fig_tenure.update_layout(height=340, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_tenure, width="stretch")

    st.subheader("Dataset Explorer")
    filter_col1, filter_col2 = st.columns(2)
    contract_filter = filter_col1.multiselect(
        "Filter by Contract",
        options=sorted(df["Contract"].unique()),
        default=sorted(df["Contract"].unique()),
    )
    churn_filter = filter_col2.multiselect(
        "Filter by Churn Status",
        options=["Yes", "No"],
        default=["Yes", "No"],
    )
    filtered_df = df[
        df["Contract"].isin(contract_filter) & df["Churn"].isin(churn_filter)
    ]
    st.caption(f"Showing {len(filtered_df):,} of {len(df):,} customer records.")
    st.dataframe(filtered_df.head(50), width="stretch", height=280)


def render_model_evaluation_tab(
    pipelines: Dict[str, Pipeline],
    metrics_df: pd.DataFrame,
    eval_artifacts: Dict[str, Dict[str, np.ndarray]],
    best_model_name: str,
) -> None:
    """Render model comparison metrics, ROC curves, confusion matrix, and feature importance."""
    st.success(
        f"Best Performing Model: **{best_model_name}** "
        f"(ROC-AUC: {metrics_df.iloc[0]['ROC-AUC']}%, Accuracy: {metrics_df.iloc[0]['Accuracy']}%)"
    )

    st.subheader("Model Performance Comparison (80/20 Stratified Split)")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    selected_model = st.selectbox(
        "Inspect Detailed Diagnostics For:",
        options=list(pipelines.keys()),
        index=list(pipelines.keys()).index(best_model_name),
    )

    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader(f"Confusion Matrix — {selected_model}")
        cm = eval_artifacts[selected_model]["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Predicted No", "Predicted Yes"],
            yticklabels=["Actual No", "Actual Yes"],
            ax=ax,
        )
        ax.set_ylabel("Actual Label")
        ax.set_xlabel("Predicted Label")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with right_col:
        st.subheader("ROC Curves (All Models)")
        fig_roc = go.Figure()
        for model_name, art in eval_artifacts.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=art["fpr"],
                    y=art["tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC={art['roc_auc']:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random Baseline",
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=380,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.subheader(f"Top Churn Drivers — {selected_model}")
    importance_df = extract_feature_importance(pipelines[selected_model], top_n=12)
    fig_imp = px.bar(
        importance_df.sort_values(by="Importance", ascending=True),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Viridis",
    )
    fig_imp.update_layout(
        height=400, coloraxis_showscale=False, margin=dict(t=20, b=20, l=20, r=20)
    )
    st.plotly_chart(fig_imp, width="stretch")


def render_predictor_tab(
    pipelines: Dict[str, Pipeline], best_model_name: str
) -> None:
    """Render interactive single-customer churn risk predictor."""
    st.subheader("Simulate Customer Profile & Predict Churn Risk")

    model_choice = st.selectbox(
        "Select Prediction Model",
        options=list(pipelines.keys()),
        index=list(pipelines.keys()).index(best_model_name),
        key="predictor_model_choice",
    )

    with st.form("churn_prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            tenure_months = st.slider("Tenure (Months)", 1, 72, 6)
            contract = st.selectbox(
                "Contract Type", ["Month-to-month", "One year", "Two year"]
            )
            monthly_charges = st.slider(
                "Monthly Charges ($)", 18.0, 120.0, 85.5, step=0.5
            )
            support_tickets = st.slider("Support Tickets (Last 6M)", 0, 9, 3)
            senior_citizen = st.selectbox(
                "Senior Citizen", options=[0, 1], format_func=lambda v: "Yes" if v else "No"
            )

        with c2:
            internet_service = st.selectbox(
                "Internet Service", ["Fiber optic", "DSL", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["Yes", "No", "No phone service"]
            )

        with c3:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            gender = st.selectbox("Gender", ["Female", "Male"])

        total_charges = round(monthly_charges * tenure_months, 2)
        submitted = st.form_submit_button(
            "Predict Customer Churn", type="primary", width="stretch"
        )

    customer_record = {
        "Gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "TenureMonths": tenure_months,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "SupportTickets": support_tickets,
    }

    if submitted or "last_prediction_shown" not in st.session_state:
        st.session_state["last_prediction_shown"] = True
        input_df = pd.DataFrame([customer_record])[FEATURE_COLUMNS]
        pipeline = pipelines[model_choice]
        churn_prob = float(pipeline.predict_proba(input_df)[0][1])
        risk_pct = churn_prob * 100

        if churn_prob >= 0.60:
            risk_tier = "HIGH CHURN RISK"
            st.error(
                f"Prediction: **Likely to Churn** ({risk_tier}) — Churn Probability: **{risk_pct:.1f}%**"
            )
        elif churn_prob >= 0.35:
            risk_tier = "MODERATE CHURN RISK"
            st.warning(
                f"Prediction: **Watchlist Customer** ({risk_tier}) — Churn Probability: **{risk_pct:.1f}%**"
            )
        else:
            risk_tier = "LOW CHURN RISK"
            st.success(
                f"Prediction: **Likely to Stay** ({risk_tier}) — Churn Probability: **{risk_pct:.1f}%**"
            )

        res_col1, res_col2 = st.columns([1, 1.3])
        with res_col1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    number={"suffix": "%"},
                    title={"text": "Churn Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#1E293B"},
                        "steps": [
                            {"range": [0, 35], "color": "#BBF7D0"},
                            {"range": [35, 60], "color": "#FEF08A"},
                            {"range": [60, 100], "color": "#FECACA"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=270, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with res_col2:
            st.markdown("#### Recommended Retention Actions")
            for tip in generate_retention_recommendations(customer_record):
                st.markdown(f"- {tip}")
            st.caption(
                f"Estimated Cumulative Spend: **${total_charges:,.2f}** over {tenure_months} months."
            )


def render_batch_tab(
    df: pd.DataFrame, pipelines: Dict[str, Pipeline], best_model_name: str
) -> None:
    """Render CSV batch prediction workflow."""
    st.subheader("Batch Customer Scoring")
    st.write(
        "Upload a customer CSV file matching the dataset feature columns to score churn risk in bulk."
    )

    sample_template = df[FEATURE_COLUMNS].head(25).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Sample Input CSV (25 Customers)",
        data=sample_template,
        file_name="sample_customers_to_score.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [col for col in FEATURE_COLUMNS if col not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
            return

        pipeline = pipelines[best_model_name]
        probs = pipeline.predict_proba(batch_df[FEATURE_COLUMNS])[:, 1]
        preds = np.where(probs >= 0.5, "Yes", "No")

        scored_df = batch_df.copy()
        scored_df["Churn_Prediction"] = preds
        scored_df["Churn_Probability (%)"] = np.round(probs * 100, 2)

        churn_predicted = int((preds == "Yes").sum())
        st.success(
            f"Scored {len(scored_df)} customers using **{best_model_name}** — "
            f"{churn_predicted} flagged as likely to churn."
        )
        st.dataframe(scored_df.head(50), width="stretch")

        csv_out = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scored Predictions CSV",
            data=csv_out,
            file_name="churn_predictions_output.csv",
            mime="text/csv",
        )


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction System",
        page_icon="📊",
        layout="wide",
    )

    st.title("📊 Customer Churn Prediction System")
    st.caption(
        "End-to-End Machine Learning Application | Built with Python, Scikit-learn, Plotly & Streamlit"
    )

    if not DATA_PATH.exists():
        st.error(f"Dataset file not found at: {DATA_PATH}")
        st.stop()

    df = load_dataset(DATA_PATH)
    pipelines, metrics_df, eval_artifacts, best_model_name = train_and_evaluate_models(
        df
    )

    with st.sidebar:
        st.header("Project Summary")
        st.write(f"**Dataset:** `{DATA_PATH.name}`")
        st.write(f"**Records:** {len(df):,} customers")
        st.write(f"**Features:** {len(FEATURE_COLUMNS)} input features")
        st.write(f"**Best Model:** {best_model_name}")
        st.write(f"**Test ROC-AUC:** {metrics_df.iloc[0]['ROC-AUC']}%")
        st.divider()
        st.markdown(
            "**Pipeline:**\n"
            "1. StandardScaler (numeric)\n"
            "2. OneHotEncoder (categorical)\n"
            "3. Stratified 80/20 split\n"
            "4. 3-Model Evaluation"
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Overview & EDA",
            "🤖 Model Evaluation",
            "🎯 Live Churn Predictor",
            "📂 Batch Prediction",
        ]
    )

    with tab1:
        render_overview_tab(df)
    with tab2:
        render_model_evaluation_tab(
            pipelines, metrics_df, eval_artifacts, best_model_name
        )
    with tab3:
        render_predictor_tab(pipelines, best_model_name)
    with tab4:
        render_batch_tab(df, pipelines, best_model_name)


if __name__ == "__main__":
    main()
