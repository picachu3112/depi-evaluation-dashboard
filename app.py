import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from utils.data_loader import load_evaluation_data
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ML Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS - DARK THEME
# ==========================================

st.markdown("""
<style>

    /* Main Application */
    .stApp {
        background-color: #0E1117;
        color: #F1F5F9;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1E2B3E;
        border-right: 1px solid #334155;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 2rem 1rem;
    }

    /* Sidebar Branding */
    [data-testid="stSidebar"] h2 {
        color: #F8FAFC;
        font-size: 1.55rem;
        font-weight: 750;
        padding-left: 5px;
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #A8B6C8;
        padding-left: 5px;
    }

    /* Navigation Container */
    [data-testid="stSidebar"] [data-testid="stRadio"] {
        margin-top: 12px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none;
    }

    /* Navigation Items */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 8px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 10px 13px;
        margin: 0;
        transition: all 0.2s ease;
    }

    /* Hide Radio Circle */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Navigation Text */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {
        color: #CBD5E1;
        font-size: 15px;
        font-weight: 500;
    }

    /* Hover Effect */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background-color: #293B52;
    }

    /* Selected Navigation Item */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background-color: #40536B;
        border-color: #526981;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
        color: #FFFFFF;
        font-weight: 700;
    }

    /* Titles */
    h1, h2, h3 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }

    .main-title {
        font-size: 34px;
        font-weight: 750;
        color: #F8FAFC;
        margin-bottom: 8px;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
    }

    .nav-title {
        color: #94A3B8;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.2px;
    }

    /* Metric Cards */
    [data-testid="stMetric"] {
        background-color: #1A2232;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px;
    }

    [data-testid="stMetricLabel"] {
        color: #94A3B8;
    }

    [data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-weight: 700;
    }

    /* Select Boxes */
    [data-testid="stSelectbox"] label {
        color: #CBD5E1;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }

    /* Dividers */
    hr {
        border-color: #334155;
    }

    /* Captions */
    .stCaption {
        color: #94A3B8;
    }

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 📊 ML Dashboard")

    st.caption("Model Evaluation Platform")

    st.divider()

    st.markdown(
        '<p class="nav-title">MAIN MENU</p>',
        unsafe_allow_html=True
    )

    selected_page = st.radio(
        "Navigation",
        [
            "Overview",
            "Model Comparison",
            "Confusion Matrix",
            "ROC & PR Curves",
            "Error Analysis"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("DEPI Machine Learning Project")
    st.caption("Version 1.0")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">ML Evaluation Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Evaluate, compare, and analyze machine learning models.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader(selected_page)


# ==========================================
# LOAD EVALUATION DATA
# ==========================================

data = load_evaluation_data()

comparison = data["final_comparison"]


# ==========================================
# CALCULATE KPIs
# ==========================================

total_models = comparison["Model"].nunique()

best_accuracy = comparison["Accuracy"].max()

best_auc = comparison["AUC"].max()

best_f1 = comparison["F1"].max()


# ==========================================
# OVERVIEW PAGE
# ==========================================

if selected_page == "Overview":

    st.info(f"You are currently viewing: {selected_page}")

    st.subheader("Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Models",
            value=total_models
        )

    with col2:
        st.metric(
            label="Best Accuracy",
            value=f"{best_accuracy:.2%}"
        )

    with col3:
        st.metric(
            label="Best AUC",
            value=f"{best_auc:.2%}"
        )

    with col4:
        st.metric(
            label="Best F1-Score",
            value=f"{best_f1:.2%}"
        )

    st.divider()

    # Model Performance Comparison

    st.subheader("Model Performance Comparison")

    performance_data = comparison.melt(
        id_vars="Model",
        value_vars=["Accuracy", "AUC", "F1"],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        performance_data,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Performance Metrics Across Models",
        text_auto=".2%",
        color_discrete_sequence=[
            "#3B9AE8",
            "#91C982",
            "#A78BFA"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        yaxis=dict(
            range=[0, 1],
            gridcolor="#334155"
        ),
        xaxis=dict(
            gridcolor="#334155"
        ),
        legend_title="Evaluation Metric",
        margin=dict(t=60, b=40),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Training vs Testing Performance

    st.subheader("Training vs Testing Performance")

    results = data["model_results_5models"]

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "AUC",
            "F1",
            "Precision",
            "Recall"
        ]
    )

    fig = px.bar(
        results,
        x="Model",
        y=selected_metric,
        color="Split",
        barmode="group",
        title=f"{selected_metric}: Training vs Testing",
        text_auto=".2%",
        color_discrete_sequence=[
            "#3B9AE8",
            "#F08A8A"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        yaxis=dict(
            range=[0, 1],
            gridcolor="#334155"
        ),
        xaxis=dict(
            gridcolor="#334155"
        ),
        margin=dict(t=60, b=40),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# CONFUSION MATRIX PAGE
# ==========================================

elif selected_page == "Confusion Matrix":

    st.info(
        "Confusion Matrix values are reconstructed "
        "from the rounded evaluation metrics."
    )

    st.subheader("Confusion Matrix Analysis")

    # Reconstructed Confusion Matrix values
    # Rows: Actual | Columns: Predicted
    # Class 1 = Churn
    # Class 0 = Non-Churn

    confusion_matrices = {

        "KNN": {
            "TN": 6864,
            "FP": 27017,
            "FN": 348,
            "TP": 30145
        },

        "Logistic Regression": {
            "TN": 6323,
            "FP": 27558,
            "FN": 201,
            "TP": 30292
        },

        "SVM": {
            "TN": 2950,
            "FP": 30931,
            "FN": 121,
            "TP": 30372
        },

        "Decision Tree": {
            "TN": 2022,
            "FP": 31859,
            "FN": 50,
            "TP": 30443
        },

        "Gradient Boosting": {
            "TN": 1943,
            "FP": 31938,
            "FN": 40,
            "TP": 30453
        }

    }

    # Model Selection

    selected_model = st.selectbox(
        "Select Model",
        list(confusion_matrices.keys())
    )

    matrix = confusion_matrices[selected_model]

    st.divider()

    # Confusion Matrix Heatmap

    st.subheader(f"{selected_model} - Confusion Matrix")

    confusion_data = [
        [matrix["TN"], matrix["FP"]],
        [matrix["FN"], matrix["TP"]]
    ]


    fig = go.Figure(
        data=go.Heatmap(
            z=confusion_data,
            x=["Predicted Non-Churn", "Predicted Churn"],
            y=["Actual Non-Churn", "Actual Churn"],

            text=[
                [
                    f'TN<br>{matrix["TN"]:,}',
                    f'FP<br>{matrix["FP"]:,}'
                ],
                [
                    f'FN<br>{matrix["FN"]:,}',
                    f'TP<br>{matrix["TP"]:,}'
                ]
            ],

            texttemplate="%{text}",
            textfont=dict(
                size=20,
                color="white"
            ),

            colorscale=[
                [0, "#1E3A5F"],
                [0.5, "#2878A5"],
                [1, "#34A0A4"]
            ],

            xgap=3,
            ygap=3,

            showscale=True,

            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Count: %{z:,}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        margin=dict(t=40, b=50, l=50, r=30),
        height=480
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.divider()

    # Confusion Matrix Values

    st.subheader("Confusion Matrix Components")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "True Negative (TN)",
            f'{matrix["TN"]:,}'
        )

    with col2:
        st.metric(
            "False Positive (FP)",
            f'{matrix["FP"]:,}'
        )

    with col3:
        st.metric(
            "False Negative (FN)",
            f'{matrix["FN"]:,}'
        )

    with col4:
        st.metric(
            "True Positive (TP)",
            f'{matrix["TP"]:,}'
        )

    st.divider()

    # Model Metrics

    st.subheader("Model Performance Metrics")

    model_row = comparison[
        comparison["Model"] == selected_model
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Accuracy",
            f'{model_row["Accuracy"]:.2%}'
        )

    with col2:
        st.metric(
            "Precision",
            f'{model_row["Precision"]:.2%}'
        )

    with col3:
        st.metric(
            "Recall",
            f'{model_row["Recall"]:.2%}'
        )

    st.divider()

    # Explanation

    st.subheader("Understanding the Results")

    st.markdown("""
    - **True Negative (TN):** Customers correctly predicted as Non-Churn.
    - **False Positive (FP):** Customers predicted as Churn but actually Non-Churn.
    - **False Negative (FN):** Customers predicted as Non-Churn but actually Churn.
    - **True Positive (TP):** Customers correctly predicted as Churn.
    """)

    st.warning(
        "These values are reconstructed estimates, not original "
        "per-customer predictions. Use them for an approximate "
        "Confusion Matrix visualization, not as an exact record "
        "of the model's predictions."
    )


# ==========================================
# OTHER PAGES - COMING SOON
# ==========================================


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

elif selected_page == "Model Comparison":

    st.info("Compare all machine learning models across different evaluation metrics.")

    st.subheader("Model Performance Comparison")

    # ------------------------------------------
    # PERFORMANCE METRICS
    # ------------------------------------------

    metrics = [
        "Accuracy",
        "AUC",
        "F1",
        "Precision",
        "Recall"
    ]

    selected_metrics = st.multiselect(
        "Select Metrics to Compare",
        metrics,
        default=["Accuracy", "AUC", "F1"]
    )

    if selected_metrics:

        performance_data = comparison.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            performance_data,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            title="Performance Metrics Across Models",
            text_auto=".2%",
            color_discrete_sequence=[
                "#3B9AE8",
                "#91C982",
                "#A78BFA",
                "#F59E0B",
                "#F08A8A"
            ]
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font=dict(
                color="#F1F5F9",
                family="Arial"
            ),
            yaxis=dict(
                range=[0, 1],
                gridcolor="#334155"
            ),
            xaxis=dict(
                gridcolor="#334155"
            ),
            legend_title="Metric",
            margin=dict(t=60, b=40),
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning("Please select at least one metric.")

    st.divider()

    # ------------------------------------------
    # OVERALL MODEL RANKING
    # ------------------------------------------

    st.subheader("Overall Model Ranking")

    ranking_data = comparison.sort_values(
        "Overall rank",
        ascending=True
    )

    fig = px.bar(
        ranking_data,
        x="Overall rank",
        y="Model",
        orientation="h",
        color="Overall rank",
        text="Overall rank",
        title="Models Ranked by Overall Performance",
        color_continuous_scale=[
            "#34D399",
            "#3B9AE8",
            "#F59E0B",
            "#F08A8A"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        xaxis=dict(
            title="Overall Rank",
            dtick=1,
            gridcolor="#334155"
        ),
        yaxis=dict(
            title="Model",
            autorange="reversed"
        ),
        coloraxis_showscale=False,
        margin=dict(t=60, b=40),
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------
    # TRAINING VS PREDICTION TIME
    # ------------------------------------------

    st.subheader("Training vs Prediction Time")

    time_data = comparison.melt(
        id_vars="Model",
        value_vars=[
            "Fit time (s)",
            "Predict time (s)"
        ],
        var_name="Time Type",
        value_name="Time (seconds)"
    )

    fig = px.bar(
        time_data,
        x="Model",
        y="Time (seconds)",
        color="Time Type",
        barmode="group",
        text_auto=".2f",
        title="Model Training and Prediction Time",
        color_discrete_sequence=[
            "#3B9AE8",
            "#F59E0B"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        yaxis=dict(
            title="Time (seconds)",
            gridcolor="#334155"
        ),
        xaxis=dict(
            gridcolor="#334155"
        ),
        margin=dict(t=60, b=40),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------
    # CROSS VALIDATION VS TEST PERFORMANCE
    # ------------------------------------------

    st.subheader("Cross Validation vs Test Performance")

    cv_data = comparison[
        ["Model", "Train CV Accuracy", "Accuracy"]
    ].melt(
        id_vars="Model",
        value_vars=[
            "Train CV Accuracy",
            "Accuracy"
        ],
        var_name="Evaluation",
        value_name="Accuracy Score"
    )

    fig = px.bar(
        cv_data,
        x="Model",
        y="Accuracy Score",
        color="Evaluation",
        barmode="group",
        text_auto=".2%",
        title="Cross Validation vs Test Accuracy",
        color_discrete_sequence=[
            "#3B9AE8",
            "#F08A8A"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(
            color="#F1F5F9",
            family="Arial"
        ),
        yaxis=dict(
            range=[0, 1],
            gridcolor="#334155"
        ),
        xaxis=dict(
            gridcolor="#334155"
        ),
        margin=dict(t=60, b=40),
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ------------------------------------------
    # DETAILED MODEL COMPARISON
    # ------------------------------------------

    st.subheader("Detailed Model Comparison")

    display_columns = [
        "Model",
        "Accuracy",
        "AUC",
        "F1",
        "Precision",
        "Recall",
        "Train CV Accuracy",
        "Fit time (s)",
        "Predict time (s)",
        "Overall rank"
    ]

    st.dataframe(
        comparison[display_columns].sort_values(
            "Overall rank"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ------------------------------------------
    # BEST MODEL INSIGHTS
    # ------------------------------------------

    st.subheader("Best Model Insights")

    best_accuracy_model = comparison.loc[
        comparison["Accuracy"].idxmax()
    ]

    best_auc_model = comparison.loc[
        comparison["AUC"].idxmax()
    ]

    best_f1_model = comparison.loc[
        comparison["F1"].idxmax()
    ]

    best_speed_model = comparison.loc[
        comparison["Fit time (s)"].idxmin()
    ]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Best Accuracy",
            best_accuracy_model["Model"],
            f'{best_accuracy_model["Accuracy"]:.2%}'
        )

    with col2:
        st.metric(
            "Best AUC",
            best_auc_model["Model"],
            f'{best_auc_model["AUC"]:.2%}'
        )

    with col3:
        st.metric(
            "Best F1-Score",
            best_f1_model["Model"],
            f'{best_f1_model["F1"]:.2%}'
        )

    with col4:
        st.metric(
            "Fastest Training",
            best_speed_model["Model"],
            f'{best_speed_model["Fit time (s)"]:.2f} seconds'
        )



# ==========================================
# ROC & PR CURVES PAGE
# ==========================================

elif selected_page == "ROC & PR Curves":

    st.info(
        "Explore model performance using interactive "
        "ROC and Precision-Recall curves."
    )

    # ------------------------------------------
    # LOAD ORIGINAL PREDICTION SCORES
    # ------------------------------------------

    curve_data = pd.read_csv("data/roc_pr_scores.csv")

    actual = curve_data["Actual_Churn"]

    models = [
        "Logistic Regression",
        "Decision Tree",
        "Gradient Boosting",
        "KNN",
        "SVM"
    ]

    # ------------------------------------------
    # CURVE SETTINGS
    # ------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        curve_type = st.selectbox(
            "Select Curve Type",
            [
                "ROC Curve",
                "Precision-Recall Curve"
            ]
        )

    with col2:

        selected_models = st.multiselect(
            "Select Models",
            models,
            default=models
        )

    if not selected_models:

        st.warning("Please select at least one model.")

    else:

        fig = go.Figure()

        # ------------------------------------------
        # ROC CURVE
        # ------------------------------------------

        if curve_type == "ROC Curve":

            for model in selected_models:

                scores = curve_data[model]

                fpr, tpr, thresholds = roc_curve(
                    actual,
                    scores
                )

                model_auc = auc(fpr, tpr)

                fig.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{model} (AUC = {model_auc:.4f})",
                        hovertemplate=(
                            "False Positive Rate: %{x:.4f}<br>"
                            "True Positive Rate: %{y:.4f}"
                            "<extra></extra>"
                        )
                    )
                )

            # Random Classifier Baseline

            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Classifier",
                    line=dict(
                        color="gray",
                        dash="dash"
                    )
                )
            )

            fig.update_layout(
                title="ROC Curve Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1])
            )

        # ------------------------------------------
        # PRECISION-RECALL CURVE
        # ------------------------------------------

        else:

            for model in selected_models:

                scores = curve_data[model]

                precision, recall, thresholds = precision_recall_curve(
                    actual,
                    scores
                )

                avg_precision = average_precision_score(
                    actual,
                    scores
                )

                fig.add_trace(
                    go.Scatter(
                        x=recall,
                        y=precision,
                        mode="lines",
                        name=f"{model} (AP = {avg_precision:.4f})",
                        hovertemplate=(
                            "Recall: %{x:.4f}<br>"
                            "Precision: %{y:.4f}"
                            "<extra></extra>"
                        )
                    )
                )

            # Random Classifier Baseline

            baseline = actual.mean()

            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[baseline, baseline],
                    mode="lines",
                    name="Random Classifier",
                    line=dict(
                        color="gray",
                        dash="dash"
                    )
                )
            )

            fig.update_layout(
                title="Precision-Recall Curve Comparison",
                xaxis_title="Recall",
                yaxis_title="Precision",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1])
            )

        # ------------------------------------------
        # COMMON CHART DESIGN
        # ------------------------------------------

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#0E1117",
            font=dict(
                color="#F1F5F9",
                family="Arial"
            ),
            legend_title="Models",
            hovermode="closest",
            margin=dict(
                t=70,
                b=50,
                l=50,
                r=30
            ),
            height=600
        )

        fig.update_xaxes(
            gridcolor="#334155"
        )

        fig.update_yaxes(
            gridcolor="#334155"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # ------------------------------------------
    # CURVE INFORMATION
    # ------------------------------------------

    st.subheader("Understanding the Curves")

    if curve_type == "ROC Curve":

        st.markdown("""
        - **True Positive Rate (TPR):** Measures how many actual
          churn customers were correctly identified.
        - **False Positive Rate (FPR):** Measures how many
          non-churn customers were incorrectly classified as churn.
        - **AUC:** Measures the model's ability to distinguish
          between the two classes. Higher is generally better.
        """)

    else:

        st.markdown("""
        - **Precision:** How many customers predicted as churn
          actually churned.
        - **Recall:** How many actual churn customers were identified.
        - **Average Precision (AP):** Summarizes the
          Precision-Recall curve. Higher is generally better.
        """)


# ==========================================
# ERROR ANALYSIS PAGE
# ==========================================

elif selected_page == "Error Analysis":

    st.info(
        "Analyze incorrect predictions and explore "
        "the characteristics of misclassified customers."
    )

    # LOAD DATA
    curve_data = pd.read_csv("data/roc_pr_scores.csv")
    test_data = pd.read_csv("data/test_cleaned.csv")

    # ORIGINAL THRESHOLDS
    thresholds = {
        "Logistic Regression": 0.5,
        "Decision Tree": 0.5,
        "Gradient Boosting": 0.5,
        "KNN": 0.5,
        "SVM": 0
    }

    models = list(thresholds.keys())

        # MODEL SELECTION
    selected_model = st.selectbox(
        "Select Model",
        models
    )

    # CLASSIFICATION THRESHOLD
    threshold = thresholds[selected_model]

    # ACTUAL AND PREDICTED VALUES
    actual = curve_data["Actual_Churn"].astype(int)
    scores = curve_data[selected_model]

    predicted = (scores >= threshold).astype(int)

    # ERROR CLASSIFICATION
    test_data = test_data.copy()

    test_data["Predicted_Churn"] = predicted

    test_data["Error_Type"] = "Correct"

    test_data.loc[
        (actual == 0) & (predicted == 1),
        "Error_Type"
    ] = "False Positive"

    test_data.loc[
        (actual == 1) & (predicted == 0),
        "Error_Type"
    ] = "False Negative"

    test_data.loc[
        (actual == 1) & (predicted == 1),
        "Error_Type"
    ] = "True Positive"

    test_data.loc[
        (actual == 0) & (predicted == 0),
        "Error_Type"
    ] = "True Negative"

        # ERROR ANALYSIS METRICS

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    total_errors = fp + fn
    total_customers = len(test_data)
    error_rate = (total_errors / total_customers) * 100

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("True Positives", f"{tp:,}")
    col2.metric("True Negatives", f"{tn:,}")
    col3.metric("False Positives", f"{fp:,}")
    col4.metric("False Negatives", f"{fn:,}")
    col5.metric("Error Rate", f"{error_rate:.2f}%")

        # ERROR TYPE DISTRIBUTION

    st.divider()
    st.subheader("Error Type Distribution")

    error_counts = (
        test_data["Error_Type"]
        .value_counts()
        .reindex(
            ["True Positive", "True Negative",
             "False Positive", "False Negative"],
            fill_value=0
        )
        .reset_index()
    )

    error_counts.columns = ["Error Type", "Count"]

    fig = px.bar(
        error_counts,
        x="Error Type",
        y="Count",
        color="Error Type",
        text="Count",
        title=f"{selected_model} - Prediction Outcomes"
    )

    fig.update_traces(
        textposition="outside",
        texttemplate="%{text:,}"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        font=dict(color="#F1F5F9", family="Arial"),
        showlegend=False,
        height=450
    )

    fig.update_yaxes(gridcolor="#334155")

    st.plotly_chart(fig, use_container_width=True)

        # MISCLASSIFIED CUSTOMERS

    st.divider()
    st.subheader("Misclassified Customers")

    errors = test_data[
        test_data["Error_Type"].isin(
            ["False Positive", "False Negative"]
        )
    ].copy()

    col1, col2 = st.columns(2)

    with col1:
        error_filter = st.selectbox(
            "Filter by Error Type",
            ["All Errors", "False Positive", "False Negative"]
        )

    with col2:
        search_id = st.text_input(
            "Search Customer ID",
            placeholder="Enter Customer ID..."
        )

    if error_filter != "All Errors":
        errors = errors[
            errors["Error_Type"] == error_filter
        ]

    if search_id.strip():
        errors = errors[
            errors["CustomerID"].astype(str).str.contains(
                search_id.strip(),
                case=False,
                na=False
            )
        ]

    display_columns = [
        "CustomerID",
        "Age",
        "Tenure",
        "Support Calls",
        "Payment Delay",
        "Subscription Type",
        "Contract Length",
        "Churn",
        "Predicted_Churn",
        "Error_Type"
    ]

    st.caption(f"Showing {len(errors):,} misclassified customers")

    st.dataframe(
        errors[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.success(
        f"Successfully loaded {len(test_data):,} customer records."
    )