import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILENAME = "Telco-Customer-Churn.csv"
MODEL_FILENAME = "pipeline.pkl"

def _find_file(filename: str, prefer_subdirs=("data", "dataset", "datasets")) -> Path | None:
    script = Path(__file__).resolve()
    roots = [
        script.parent,
        script.parent.parent,
        script.parent.parent.parent,
        Path.cwd(),
    ]
    subdirs = [""] + list(prefer_subdirs) + ["models", "model", "artifacts"]
    for root in roots:
        for sub in subdirs:
            p = (root / sub / filename) if sub else (root / filename)
            if p.exists():
                return p
    conventional = [
        script.parent / "data" / filename,
        script.parent.parent / "data" / filename,
        Path.cwd() / "data" / filename,
    ]
    for p in conventional:
        if p.exists():
            return p

    return None

@st.cache_data
def load_data() -> pd.DataFrame:
    data_path = _find_file(DATA_FILENAME, prefer_subdirs=("data", "dataset", "datasets"))
    if data_path is None:
        st.error(
            "❌ Could not find the dataset file.\n\n"
            "I looked for **Telco-Customer-Churn.csv** in:\n"
            "- `app/`, `project_root/`, parent folders, and your current working directory\n"
            "- subfolders: `data/`, `dataset/`, `datasets/`\n\n"
            "➡️ Please place the file in one of these locations (recommended: `project_root/data/`)."
        )
        st.stop()

    df = pd.read_csv(data_path)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    return df


@st.cache_resource
def load_pipeline():
    pipeline_path = _find_file(MODEL_FILENAME, prefer_subdirs=("models", "model", "artifacts"))
    if pipeline_path is None:
        st.error(
            "❌ Model pipeline not found.\n\n"
            f"Expected **{MODEL_FILENAME}** in `models/`, `model/`, or `artifacts/` "
            "under your app/project directories.\n\n"
            "➡️ Put the trained pipeline at `project_root/models/pipeline.pkl`."
        )
        st.stop()

    try:
        pipe = joblib.load(pipeline_path)
        return pipe
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        st.stop()

def display_prediction(probability: float) -> None:
    if probability >= 0.5:
        color = "#d9534f"
        message = "High Risk of Churn"
    else:
        color = "#5cb85c"
        message = "Low Risk of Churn"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={"text": message, "font": {"size": 24}},
            number={"suffix": "%", "font": {"size": 30}},
            gauge={
                "axis": {"range": [None, 100], "tickwidth": 1, "tickcolor": "white"},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 2,
                "bordercolor": "gray",
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        height=300,
        margin=dict(t=20, b=10, l=10, r=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def generate_input_features(df: pd.DataFrame, base_customer: dict, key_prefix: str) -> dict:
    inputs: dict = {}

    col1, col2, col3 = st.columns(3)

    demographics = ["gender", "SeniorCitizen", "Partner", "Dependents"]
    services = [
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    contract_billing = [
        "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges", "tenure"
    ]

    def create_widget(col_name, val, container):
        if col_name not in df.columns:
            return None

        if df[col_name].dtype == "object" and col_name != "customerID":
            unique_vals = df[col_name].dropna().unique().tolist()
            try:
                index = unique_vals.index(val)
            except ValueError:
                index = 0 if unique_vals else None
            return container.selectbox(
                col_name,
                options=unique_vals,
                index=index,
                key=f"{key_prefix}_{col_name}",
            )
        elif np.issubdtype(df[col_name].dtype, np.number) and col_name != "SeniorCitizen":
            try:
                default_val = float(val)
            except Exception:
                default_val = float(df[col_name].median())
            return container.number_input(
                col_name,
                value=default_val,
                step=1.0 if col_name in ("tenure",) else 0.1,
                key=f"{key_prefix}_{col_name}",
            )
        elif col_name == "SeniorCitizen":
            options = [0, 1]
            idx = 1 if str(val) in ("1", "True", "true") else 0
            return container.selectbox(
                col_name,
                options=options,
                index=idx,
                format_func=lambda x: "Yes" if x == 1 else "No",
                key=f"{key_prefix}_{col_name}",
            )
        return None

    with col1:
        st.subheader("Demographics")
        for col in demographics:
            if col in base_customer:
                inputs[col] = create_widget(col, base_customer[col], st)

    with col2:
        st.subheader("Services")
        for col in services:
            if col in base_customer:
                inputs[col] = create_widget(col, base_customer[col], st)

    with col3:
        st.subheader("Contract & Billing")
        for col in contract_billing:
            if col in base_customer:
                inputs[col] = create_widget(col, base_customer[col], st)

    if "customerID" in base_customer:
        inputs["customerID"] = base_customer["customerID"]

    return inputs
df = load_data()
pipe = load_pipeline()

with st.sidebar:
    st.image(
        "https://www.nicepng.com/png/full/810-8105444_customer-churn-png.png",
        use_column_width=True
    )
    st.title("Navigation")
    mode = st.radio(
        "Choose your mode:",
        ["Overview", "Single Predict", "Batch Predict", "What-if Simulator"],  # keep hyphenated label
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("Created by Jeberson Raj")

# --------------------------- #
# Main Layout
# --------------------------- #
st.title("📈 Customer Churn Prediction Dashboard")
st.markdown("An interactive tool to predict customer churn and simulate what-if scenarios.")

# --------------------------- #
# Modes
# --------------------------- #
if mode == "Overview":
    st.header("🏢 Company Overview")

    total_customers = len(df)
    churn_rate = df["Churn"].map({"Yes": 1, "No": 0}).mean() if "Churn" in df.columns else np.nan
    avg_monthly_charges = df["MonthlyCharges"].mean() if "MonthlyCharges" in df.columns else np.nan

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Total Customers", f"{total_customers:,}")
    m_col2.metric("Churn Rate", f"{churn_rate:.2%}" if pd.notnull(churn_rate) else "N/A")
    m_col3.metric("Avg. Monthly Charges", f"${avg_monthly_charges:.2f}" if pd.notnull(avg_monthly_charges) else "N/A")

    st.markdown("---")

    c_col1, c_col2 = st.columns((1, 2))
    with c_col1:
        st.subheader("Churn Distribution")
        if "Churn" in df.columns:
            churn_counts = df["Churn"].value_counts()
            fig_pie = px.pie(
                values=churn_counts.values,
                names=churn_counts.index,
                hole=0.3
            )
            fig_pie.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("`Churn` column not found in data.")

    with c_col2:
        st.subheader("Churn by Contract Type")
        if {"Contract", "Churn"}.issubset(df.columns):
            df_agg = df.groupby(["Contract", "Churn"]).size().reset_index(name="count")
            fig_bar = px.bar(
                df_agg,
                x="Contract",
                y="count",
                color="Churn",
                barmode="group",
                title="Churn Rates by Contract Duration",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("`Contract` or `Churn` column missing; cannot plot.")

    st.subheader("Feature Analysis")
    selectable_columns = df.columns.tolist()
    default_index = selectable_columns.index("tenure") if "tenure" in selectable_columns else 0
    feature = st.selectbox("Select a feature to analyze:", options=selectable_columns, index=default_index)

    if df[feature].dtype == "object":
        fig_hist = px.histogram(df, x=feature, color=df["Churn"] if "Churn" in df.columns else None,
                                barmode="group", title=f"Distribution of {feature}")
    else:
        fig_hist = px.histogram(df, x=feature, color=df["Churn"] if "Churn" in df.columns else None,
                                marginal="box", title=f"Distribution of {feature}")
    st.plotly_chart(fig_hist, use_container_width=True)

elif mode == "Single Predict":
    st.header("👤 Predict Churn for a Single Customer")
    st.markdown("Fill in the customer's details below to get a churn probability score.")
    base_cols = [c for c in df.columns if c != "Churn"]
    sample_customer = df[base_cols].iloc[0].to_dict()

    with st.form("single_predict_form"):
        inputs = generate_input_features(df, sample_customer, key_prefix="single")
        submit_button = st.form_submit_button("Predict Churn")

    if submit_button:
        X_new = pd.DataFrame([inputs])
        if "SeniorCitizen" in X_new.columns:
            X_new["SeniorCitizen"] = X_new["SeniorCitizen"].astype(int)

        proba = float(pipe.predict_proba(X_new)[:, 1][0])
        display_prediction(proba)

elif mode == "Batch Predict":
    st.header("📂 Batch Prediction from CSV File")
    st.markdown("Upload a CSV file with customer data to get churn predictions for all of them.")

    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            bdf = pd.read_csv(uploaded_file)
            required_cols = [c for c in df.columns if c != "Churn"]
            missing = [c for c in required_cols if c not in bdf.columns]
            if missing:
                st.error(f"Error: CSV is missing columns: {missing}\n\n"
                         f"Required columns are: {required_cols}")
            else:
                if "TotalCharges" in bdf.columns:
                    bdf["TotalCharges"] = pd.to_numeric(bdf["TotalCharges"], errors="coerce") \
                        .fillna(df["TotalCharges"].median() if "TotalCharges" in df.columns else 0)

                if "SeniorCitizen" in bdf.columns:
                    bdf["SeniorCitizen"] = pd.to_numeric(bdf["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

                preds = pipe.predict_proba(bdf[required_cols])[:, 1]
                bdf["churn_probability"] = preds
                bdf["churn_prediction"] = np.where(preds >= 0.5, "Yes", "No")

                st.success("Predictions complete!")
                st.dataframe(bdf.head(50))

                csv = bdf.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"An error occurred while processing the file: {e}")

elif mode == "What-if Simulator":
    st.header("🤔 What-If Simulator")
    st.markdown("Select a customer and tweak their features to see how it impacts their churn probability.")

    if "customerID" not in df.columns:
        st.error("`customerID` column not found in the dataset.")
    else:
        customer_ids = df["customerID"].unique().tolist()
        selected_id = st.selectbox("Select a Customer ID to start with:", options=customer_ids)

        if selected_id:
            base_customer = df.loc[df["customerID"] == selected_id, [c for c in df.columns if c != "Churn"]].iloc[0].to_dict()

            base_df = pd.DataFrame([base_customer])
            if "SeniorCitizen" in base_df.columns:
                base_df["SeniorCitizen"] = pd.to_numeric(base_df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
            base_proba = float(pipe.predict_proba(base_df)[:, 1][0])

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Customer")
                st.metric("Churn Probability", f"{base_proba:.2%}")
                st.dataframe(pd.DataFrame([base_customer]).T.rename(columns={0: "Value"}))

            with col2:
                st.subheader("Tweaked Customer")

                with st.form("tweak_form"):
                    tweaked_inputs = generate_input_features(df, base_customer, key_prefix="tweak")
                    tweak_submit = st.form_submit_button("Recalculate Probability")

                if tweak_submit:
                    tweaked_df = pd.DataFrame([tweaked_inputs])
                    if "SeniorCitizen" in tweaked_df.columns:
                        tweaked_df["SeniorCitizen"] = tweaked_df["SeniorCitizen"].astype(int)

                    tweaked_proba = float(pipe.predict_proba(tweaked_df)[:, 1][0])
                    delta_proba = tweaked_proba - base_proba

                    st.metric(
                        "New Churn Probability",
                        f"{tweaked_proba:.2%}",
                        f"{delta_proba:+.2%}",
                    )
                    st.dataframe(pd.DataFrame([tweaked_inputs]).T.rename(columns={0: "Value"}))

st.markdown(
    """
    <style>
    /* Main app background */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #1a1a2e;
        border-right: 2px solid #e94560;
    }
    section[data-testid="stSidebar"] * {
        color: #FAFAFA;
    }
    /* Metric styling */
    div[data-testid="stMetric"] {
        background-color: #16213e;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #0f3460;
    }
    /* Button styling */
    .stButton>button {
        background-color: #e94560;
        color: white;
        border-radius: 5px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #c43751;
        color: white;
    }
    /* Titles and Headers */
    h1, h2, h3 {
        color: #e94560;
    }
    </style>
    """,
    unsafe_allow_html=True
)
