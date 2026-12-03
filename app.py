import streamlit as st
from streamlit_echarts import st_echarts, JsCode
from utils.data_loader import load_evaluation_data
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)


def render_grouped_bar_chart(
    categories,
    series,
    key,
    height="480px",
    percent=False,
    x_rotate=0,
    label_precision=None
):
    """Render a consistently formatted grouped bar chart."""

    palette = ["#3B9AE8", "#91C982", "#A78BFA", "#F59E0B", "#F08A8A"]

    # Default precision: 1 decimal for percentages, 2 for other values
    precision = label_precision if label_precision is not None else (
        1 if percent else 2
    )

    chart_series = []

    for index, item in enumerate(series):

        values = item["data"]

        if percent:
            values = [
                float(value) * 100 if pd.notna(value) else None
                for value in values
            ]
        else:
            values = [
                float(value) if pd.notna(value) else None
                for value in values
            ]

        label_formatter = JsCode(
            f"""
            function(params) {{
                if (params.value === null || params.value === undefined) {{
                    return '';
                }}
                return Number(params.value).toFixed({precision}){' + "%" ' if percent else ''};
            }}
            """
        )

        chart_series.append({
            "name": item["name"],
            "type": "bar",
            "data": values,
            "barMaxWidth": 42,

            "itemStyle": {
                "color": palette[index % len(palette)],
                "borderRadius": [5, 5, 0, 0]
            },

            "label": {
                "show": True,
                "position": "top",
                "color": "#E2E8F0",
                "fontSize": 10,
                "formatter": label_formatter
            }
        })

    options = {
        "backgroundColor": "transparent",

        "tooltip": {
            "trigger": "axis",
            "axisPointer": {
                "type": "shadow"
            },
            "valueFormatter": JsCode(
                "function(value) { return Number(value).toFixed(4)" +
                (" + '%'; }" if percent else "; }")
            )
        },

        "legend": {
            "data": [item["name"] for item in series],
            "textStyle": {
                "color": "#CBD5E1"
            },
            "top": 8
        },

        "grid": {
            "left": "4%",
            "right": "4%",
            "bottom": "22%",
            "top": "18%",
            "containLabel": True
        },

        "xAxis": {
            "type": "category",
            "data": list(categories),

            "axisLabel": {
                "color": "#CBD5E1",
                "interval": 0,
                "rotate": 0,
                "align": "center",
                "width": 105,
                "overflow": "break",
                "lineHeight": 14
            },

            "axisLine": {
                "lineStyle": {
                    "color": "#475569"
                }
            }
        },

        "yAxis": {
            "type": "value",
            "min": 0,
            **({"max": 100} if percent else {}),

            "axisLabel": {
                "color": "#94A3B8",
                "formatter": "{value}%" if percent else "{value}"
            },

            "splitLine": {
                "lineStyle": {
                    "color": "#334155"
                }
            }
        },

        "series": chart_series
    }

    st_echarts(
        options=options,
        height=height,
        key=key
    )

def render_horizontal_bar_chart(categories, values, key, height="400px"):
    """Render a horizontal ranking chart with Apache ECharts."""
    options = {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": "4%", "right": "8%", "bottom": "5%", "top": "5%", "containLabel": True},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": max(values) + 1 if values else 1,
            "interval": 1,
            "name": "Overall Rank",
            "axisLabel": {"color": "#CBD5E1"},
            "splitLine": {"lineStyle": {"color": "#334155"}}
        },
        "yAxis": {
            "type": "category",
            "inverse": True,
            "data": list(categories),
            "axisLabel": {"color": "#CBD5E1"},
            "axisLine": {"lineStyle": {"color": "#475569"}}
        },
        "series": [{
            "name": "Overall Rank",
            "type": "bar",
            "data": list(values),
            "barMaxWidth": 30,
            "itemStyle": {"color": "#3B9AE8", "borderRadius": [0, 5, 5, 0]},
            "label": {"show": True, "position": "right", "color": "#F1F5F9", "formatter": "{c}"}
        }]
    }
    st_echarts(options=options, height=height, key=key)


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

    /* ==========================================
       SIDEBAR DESIGN
    ========================================== */

    /* Sidebar Background */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #172337 0%,
            #111B2B 100%
        );
        border-right: 1px solid #26364D;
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
        color: #94A3B8;
        padding-left: 5px;
    }


/* Sidebar Navigation Buttons */
[data-testid="stSidebar"] [data-testid="stButton"] {
    width: 100%;
    margin-top: 7px;
}

[data-testid="stSidebar"] [data-testid="stButton"] > button {
    width: 100%;
    min-height: 48px;
    display: flex;
    align-items: center;
    justify-content: flex-start;

    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;

    padding: 10px 14px;

    color: #AFC0D4;
    font-size: 14px;
    font-weight: 500;

    transition: all 0.25s ease;
}

/* Hover Effect */
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
    background-color: #263850;
    border-color: #416487;
    color: #FFFFFF;
    transform: translateX(5px);
}

/* Active Button */
[data-testid="stSidebar"] [data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, #28496B, #233B57);
    border: 1px solid #416487;
    color: #FFFFFF;
    font-weight: 700;
    box-shadow: 0 3px 12px rgba(0, 0, 0, 0.15);
}

/* Smooth Focus */
[data-testid="stSidebar"] [data-testid="stButton"] > button:focus-visible {
    outline: 2px solid #60A5FA;
    outline-offset: 2px;
}


    /* Hover Effect */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
        background-color: #263850;
        border-color: #354B66;
        transform: translateX(3px);
    }

    /* Active Navigation Button */
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(
            90deg,
            #28496B,
            #233B57
        );
        border: 1px solid #416487;
        box-shadow: 0 3px 12px rgba(0, 0, 0, 0.15);
    }

    /* Active Navigation Text */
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

    st.markdown("## 📊 Model Evaluation")
    st.caption("Model Evaluation Platform")
    st.divider()

    st.markdown(
        '<p class="nav-title">PAGES</p>',
        unsafe_allow_html=True
    )

    pages = [
        "Overview",
        "Model Comparison",
        "Confusion Matrix",
        "ROC & PR Curves",
        "Error Analysis"
    ]

    if "selected_page" not in st.session_state:
        st.session_state.selected_page = "Overview"

    for page in pages:
        if st.button(
            page,
            key=f"nav_{page}",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.selected_page == page
                else "secondary"
            )
        ):
            st.session_state.selected_page = page
            st.rerun()

    selected_page = st.session_state.selected_page

    st.divider()
    st.caption("DEPI Machine Learning Project")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Models Evaluation</div>',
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

    # ------------------------------------------
    # MODEL PERFORMANCE COMPARISON
    # ------------------------------------------

    st.subheader("Model Performance Comparison")

    render_grouped_bar_chart(
        categories=comparison["Model"].tolist(),
        series=[
            {
                "name": "Accuracy",
                "data": comparison["Accuracy"].tolist()
            },
            {
                "name": "AUC",
                "data": comparison["AUC"].tolist()
            },
            {
                "name": "F1",
                "data": comparison["F1"].tolist()
            }
        ],
        key="overview_model_performance",
        height="480px",
        percent=True,
        x_rotate=15
    )

    st.divider()

    # ------------------------------------------
    # TRAINING VS TESTING PERFORMANCE
    # ------------------------------------------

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
        ],
        key="training_testing_metric"
    )

    # Keep one category for each model
    model_names = results["Model"].drop_duplicates().tolist()

    # Build one aligned data series for each split
    split_names = results["Split"].dropna().unique().tolist()

    training_testing_series = []

    for split in split_names:

        split_data = results[
            results["Split"] == split
        ].drop_duplicates(
            subset="Model",
            keep="first"
        ).set_index("Model")

        values = (
            split_data[selected_metric]
            .reindex(model_names)
            .tolist()
        )

        training_testing_series.append({
            "name": str(split),
            "data": values
        })

    render_grouped_bar_chart(
        categories=model_names,
        series=training_testing_series,
        key="overview_training_testing",
        height="480px",
        percent=True,
        x_rotate=0,
        label_precision=1
    )


# ==========================================
# CONFUSION MATRIX PAGE
# ==========================================

elif selected_page == "Confusion Matrix":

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


    heatmap_data = [
        {
            "name": "TN",
            "value": [0, 0, matrix["TN"]],
            "label": {"show": True, "formatter": f'TN\n{matrix["TN"]:,}', "color": "#FFFFFF", "fontSize": 19, "fontWeight": "bold"},
            "itemStyle": {"borderColor": "#0E1117", "borderWidth": 3}
        },
        {
            "name": "FP",
            "value": [1, 0, matrix["FP"]],
            "label": {"show": True, "formatter": f'FP\n{matrix["FP"]:,}', "color": "#FFFFFF", "fontSize": 19, "fontWeight": "bold"},
            "itemStyle": {"borderColor": "#0E1117", "borderWidth": 3}
        },
        {
            "name": "FN",
            "value": [0, 1, matrix["FN"]],
            "label": {"show": True, "formatter": f'FN\n{matrix["FN"]:,}', "color": "#FFFFFF", "fontSize": 19, "fontWeight": "bold"},
            "itemStyle": {"borderColor": "#0E1117", "borderWidth": 3}
        },
        {
            "name": "TP",
            "value": [1, 1, matrix["TP"]],
            "label": {"show": True, "formatter": f'TP\n{matrix["TP"]:,}', "color": "#FFFFFF", "fontSize": 19, "fontWeight": "bold"},
            "itemStyle": {"borderColor": "#0E1117", "borderWidth": 3}
        }
    ]

    heatmap_options = {
        "backgroundColor": "transparent",
        "tooltip": {
            "position": "top",
        
        },
        "grid": {"left": "18%", "right": "12%", "top": "10%", "bottom": "18%"},
        "xAxis": {
            "type": "category",
            "data": ["Predicted Non-Churn", "Predicted Churn"],
            "splitArea": {"show": True},
            "axisLabel": {"color": "#CBD5E1", "fontSize": 12},
            "axisLine": {"lineStyle": {"color": "#475569"}}
        },
        "yAxis": {
            "type": "category",
            "data": ["Actual Non-Churn", "Actual Churn"],
            "inverse": True,
            "splitArea": {"show": True},
            "axisLabel": {"color": "#CBD5E1", "fontSize": 12},
            "axisLine": {"lineStyle": {"color": "#475569"}}
        },
        "visualMap": {
            "min": 0,
            "max": max(confusion_data[0] + confusion_data[1]),
            "calculable": False,
            "orient": "vertical",
            "right": "2%",
            "top": "center",
            "textStyle": {"color": "#CBD5E1"},
            "inRange": {"color": ["#1E3A5F", "#2878A5", "#34A0A4"]}
        },
        "series": [{
            "name": "Confusion Matrix",
            "type": "heatmap",
            "data": heatmap_data,
            "label": {"show": True},
            "emphasis": {"itemStyle": {"shadowBlur": 10, "shadowColor": "rgba(0, 0, 0, 0.5)"}}
        }]
    }

    st_echarts(
        options=heatmap_options,
        height="480px",
        key="confusion_matrix_heatmap"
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


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

elif selected_page == "Model Comparison":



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

        render_grouped_bar_chart(
            categories=comparison["Model"].tolist(),
            series=[
                {
                    "name": metric,
                    "data": comparison[metric].tolist()
                }
                for metric in selected_metrics
            ],
            key="comparison_selected_metrics",
            height="480px",
            percent=True,
            x_rotate=0,
            label_precision=1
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

    render_horizontal_bar_chart(
        categories=ranking_data["Model"].tolist(),
        values=ranking_data["Overall rank"].astype(float).tolist(),
        key="overall_model_ranking",
        height="400px"
    )

    st.divider()

    # ------------------------------------------
    # TRAINING VS PREDICTION TIME
    # ------------------------------------------

    st.subheader("Training vs Prediction Time")

    render_grouped_bar_chart(
        categories=comparison["Model"].tolist(),
        series=[
            {"name": "Fit time (s)", "data": comparison["Fit time (s)"].tolist()},
            {"name": "Predict time (s)", "data": comparison["Predict time (s)"].tolist()}
        ],
        key="training_prediction_time",
        height="460px",
        percent=False,
        x_rotate=15
    )

    st.divider()

    # ------------------------------------------
    # CROSS VALIDATION VS TEST PERFORMANCE
    # ------------------------------------------

    st.subheader("Cross Validation vs Test Performance")

    render_grouped_bar_chart(
        categories=comparison["Model"].tolist(),
        series=[
            {"name": "Train CV Accuracy", "data": comparison["Train CV Accuracy"].tolist()},
            {"name": "Test Accuracy", "data": comparison["Accuracy"].tolist()}
        ],
        key="cv_vs_test_performance",
        height="460px",
        percent=True,
        x_rotate=15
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

        curve_series = []
        curve_colors = ["#3B9AE8", "#91C982", "#A78BFA", "#F59E0B", "#F08A8A"]

        # ------------------------------------------
        # ROC CURVE
        # ------------------------------------------

        if curve_type == "ROC Curve":

            for index, model in enumerate(selected_models):

                scores = curve_data[model]

                fpr, tpr, thresholds = roc_curve(
                    actual,
                    scores
                )

                model_auc = auc(fpr, tpr)

                curve_series.append({
                    "name": f"{model} (AUC = {model_auc:.4f})",
                    "type": "line",
                    "data": [[float(x), float(y)] for x, y in zip(fpr, tpr)],
                    "showSymbol": False,
                    "symbol": "none",
                    "lineStyle": {"width": 3, "color": curve_colors[index % len(curve_colors)]},
                    "emphasis": {"focus": "series"}
                })

            curve_series.append({
                "name": "Random Classifier",
                "type": "line",
                "data": [[0, 0], [1, 1]],
                "showSymbol": False,
                "lineStyle": {"color": "#94A3B8", "type": "dashed", "width": 2}
            })

            chart_title = "ROC Curve Comparison"
            x_axis_name = "False Positive Rate"
            y_axis_name = "True Positive Rate"

        # ------------------------------------------
        # PRECISION-RECALL CURVE
        # ------------------------------------------

        else:

            for index, model in enumerate(selected_models):

                scores = curve_data[model]

                precision, recall, thresholds = precision_recall_curve(
                    actual,
                    scores
                )

                avg_precision = average_precision_score(
                    actual,
                    scores
                )

                curve_series.append({
                    "name": f"{model} (AP = {avg_precision:.4f})",
                    "type": "line",
                    "data": [[float(x), float(y)] for x, y in zip(recall, precision)],
                    "showSymbol": False,
                    "symbol": "none",
                    "lineStyle": {"width": 3, "color": curve_colors[index % len(curve_colors)]},
                    "emphasis": {"focus": "series"}
                })

            baseline = float(actual.mean())

            curve_series.append({
                "name": "Random Classifier",
                "type": "line",
                "data": [[0, baseline], [1, baseline]],
                "showSymbol": False,
                "lineStyle": {"color": "#94A3B8", "type": "dashed", "width": 2}
            })

            chart_title = "Precision-Recall Curve Comparison"
            x_axis_name = "Recall"
            y_axis_name = "Precision"

        curve_options = {
            "backgroundColor": "transparent",
            "title": {
                "text": chart_title,
                "left": "center",
                "textStyle": {"color": "#F1F5F9", "fontSize": 17, "fontWeight": "bold"}
            },
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},"tooltip": {
            "trigger": "axis",
                "axisPointer": {
                "type": "cross"
                    },
            "valueFormatter": JsCode(
            "function(value) { return Number(value).toFixed(4); }"
                        )
                        },
            "legend": {
                "type": "scroll",
                "top": 38,
                "textStyle": {"color": "#CBD5E1"}
            },
            "grid": {"left": "8%", "right": "5%", "bottom": "18%", "top": "18%", "containLabel": True},
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": x_axis_name,
                "nameLocation": "middle",
                "nameGap": 32,
                "axisLabel": {"color": "#CBD5E1", "formatter": "{value}"},
                "splitLine": {"lineStyle": {"color": "#334155"}}
            },
            "yAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "name": y_axis_name,
                "nameLocation": "middle",
                "nameGap": 42,
                "axisLabel": {"color": "#CBD5E1", "formatter": "{value}"},
                "splitLine": {"lineStyle": {"color": "#334155"}}
            },
            "series": curve_series
        }

        st_echarts(
            options=curve_options,
            height="600px",
            key="roc_pr_curve_chart"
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

    error_palette = {
        "True Positive": "#34D399",
        "True Negative": "#3B9AE8",
        "False Positive": "#F59E0B",
        "False Negative": "#F08A8A"
    }

    error_options = {
        "backgroundColor": "transparent",
        "title": {
            "text": f"{selected_model} - Prediction Outcomes",
            "left": "center",
            "textStyle": {"color": "#F1F5F9", "fontSize": 16, "fontWeight": "bold"}
        },
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": "5%", "right": "5%", "bottom": "12%", "top": "18%", "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": error_counts["Error Type"].tolist(),
            "axisLabel": {
                            "color": "#CBD5E1",
                            "interval": 0,
                            "rotate": 0,
                            "width": 100,
                            "overflow": "break",
                            "lineHeight": 14
                        },
            "axisLine": {"lineStyle": {"color": "#475569"}}
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": "#94A3B8"},
            "splitLine": {"lineStyle": {"color": "#334155"}}
        },
        "series": [{
            "name": "Customers",
            "type": "bar",
            "barMaxWidth": 65,
            "data": [
                {"value": int(row["Count"]), "itemStyle": {"color": error_palette.get(row["Error Type"], "#3B9AE8"), "borderRadius": [5, 5, 0, 0]}}
                for _, row in error_counts.iterrows()
            ],
            "label": {"show": True, "position": "top", "color": "#F1F5F9", "formatter": "{c}"}
        }]
    }

    st_echarts(
        options=error_options,
        height="450px",
        key="error_type_distribution"
    )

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