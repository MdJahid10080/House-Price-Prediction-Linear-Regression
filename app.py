import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# Page setup and visual theme
# ------------------------------------------------------------
st.set_page_config(
    page_title="EstateIQ | House Price Estimator",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #17251f;
        --muted: #68776f;
        --forest: #153d32;
        --leaf: #b8e0c7;
        --cream: #f5f4ee;
        --line: #e3e8e1;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: radial-gradient(circle at 85% 4%, #e4efe6 0, transparent 26%), var(--cream); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,244,238,.88); }
    [data-testid="stSidebar"] { background: #142f28; }
    [data-testid="stSidebar"] * { color: #f2f5ef !important; }
    .hero {
        background: linear-gradient(115deg, #153d32 0%, #245746 62%, #47785d 100%);
        color: #f8f8f1; padding: 2.2rem 2.4rem; border-radius: 24px;
        box-shadow: 0 18px 45px rgba(21,61,50,.16); margin: .5rem 0 1.5rem;
        position: relative; overflow: hidden;
    }
    .hero:after {
        content: "⌂"; position: absolute; right: 3rem; top: -.8rem;
        font-size: 9rem; line-height: 1; color: rgba(255,255,255,.09);
        font-family: 'Manrope', sans-serif;
    }
    .eyebrow { text-transform: uppercase; letter-spacing: .18em; font-size: .72rem; font-weight: 700; color: #c5e4ce; }
    .hero h1 { font-family: 'Manrope', sans-serif; font-size: clamp(2rem, 4vw, 3.25rem); line-height: 1.08; margin: .45rem 0 .65rem; color: #fff; }
    .hero p { color: #e0eee4; max-width: 680px; margin: 0; font-size: 1rem; }
    .section-kicker { color: #648071; text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; }
    .result-card {
        background: #fff; border: 1px solid var(--line); border-radius: 20px;
        padding: 1.5rem 1.7rem; box-shadow: 0 12px 32px rgba(27,48,38,.07);
    }
    .result-label { color: var(--muted); font-size: .82rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; }
    .result-value { color: var(--forest); font-family: 'Manrope', sans-serif; font-size: clamp(2rem, 4vw, 3rem); font-weight: 800; margin: .35rem 0; }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,.78); border: 1px solid var(--line);
        padding: 1rem 1.1rem; border-radius: 16px;
    }
    .stButton > button, .stFormSubmitButton > button {
        background: #153d32; color: white; border: 0; border-radius: 12px;
        padding: .68rem 1.2rem; font-weight: 700; min-height: 2.8rem;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover { background: #245746; color: white; border: 0; }
    [data-testid="stForm"] { background: rgba(255,255,255,.72); border: 1px solid var(--line); padding: 1.2rem; border-radius: 18px; }
    .small-note { color: var(--muted); font-size: .83rem; }
    </style>
    """,
    unsafe_allow_html=True
)

DATASET_FILE = "House_Price_Dataset_2500_Rows (1).xlsx"
TARGET = "SalePrice"

NUMERIC_ARTIFACT = "numeric_features.pkl"
CATEGORICAL_ARTIFACT = "categorical_features.pkl"
MODEL_ARTIFACT = "house_price_model.pkl"
ENCODER_ARTIFACT = "house_price_encoder.pkl"
FEATURE_ORDER_ARTIFACT = "model_features.pkl"

REQUIRED_COLUMNS = [
    "Area", "Bedrooms", "Bathrooms", "Floors", "Garage", "Age",
    "Location_Score", "Distance_to_City", "School_Rating",
    "Crime_Rate", "Furnished", "SalePrice"
]


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_ARTIFACT)
    encoder = joblib.load(ENCODER_ARTIFACT)
    numeric_features = joblib.load(NUMERIC_ARTIFACT)
    categorical_features = joblib.load(CATEGORICAL_ARTIFACT)
    model_features = joblib.load(FEATURE_ORDER_ARTIFACT)
    return model, encoder, numeric_features, categorical_features, model_features


@st.cache_data
def load_dataset():
    data = pd.read_excel(DATASET_FILE)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))
    data = data.drop_duplicates().dropna(subset=[TARGET]).copy()
    return data


def prepare_features(input_frame, encoder, numeric_features, categorical_features, model_features):
    if categorical_features:
        encoded_values = encoder.transform(input_frame[categorical_features])
        encoded_frame = pd.DataFrame(
            encoded_values.toarray(),
            columns=encoder.get_feature_names_out(categorical_features),
            index=input_frame.index
        )
    else:
        encoded_frame = pd.DataFrame(index=input_frame.index)

    numeric_frame = input_frame[numeric_features].copy()
    combined = pd.concat([numeric_frame, encoded_frame], axis=1)
    return combined.reindex(columns=model_features, fill_value=0)


@st.cache_data
def evaluate_model(_model, _encoder, data, numeric_features, categorical_features, model_features):
    features = data.drop(columns=[TARGET])
    target = data[TARGET]
    _, X_test, _, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    X_test_ready = prepare_features(
        X_test, _encoder, numeric_features, categorical_features, model_features
    )
    predictions = _model.predict(X_test_ready)
    mse = mean_squared_error(y_test, predictions)
    return {
        "mae": mean_absolute_error(y_test, predictions),
        "rmse": np.sqrt(mse),
        "r2": r2_score(y_test, predictions),
        "actual": y_test.reset_index(drop=True),
        "predicted": pd.Series(predictions)
    }


try:
    model, encoder, numeric_features, categorical_features, model_features = load_artifacts()
    data = load_dataset()
except Exception as error:
    st.error("The app could not load its dataset or model files.")
    st.code(str(error))
    st.info("Check that the Excel dataset and all five .pkl files are present in the repository root.")
    st.stop()

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Real estate intelligence · Linear Regression</div>
      <h1>Find the value<br>behind every home.</h1>
      <p>Explore the property market and estimate a home's sale price using the trained House Price Prediction model.</p>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.markdown("## ESTATEIQ")
    st.caption("HOUSE PRICE INTELLIGENCE")
    page = st.radio("Navigate", ["Price estimator", "Model insights", "Project notes"])
    st.divider()
    st.caption("Model: Linear Regression")
    st.caption("Dataset: 2,500-row housing dataset")

if page == "Price estimator":
    left, right = st.columns([1.25, 0.85], gap="large")

    with left:
        st.markdown('<div class="section-kicker">01 / Property profile</div>', unsafe_allow_html=True)
        st.subheader("Tell us about the property")
        st.write("Adjust the details below to generate an estimated sale price.")
        with st.form("property_form"):
            c1, c2 = st.columns(2)
            input_values = {}

            for index, feature in enumerate(numeric_features):
                column = c1 if index % 2 == 0 else c2
                series = pd.to_numeric(data[feature], errors="coerce").dropna()
                lower = float(series.min())
                upper = min(float(series.max()), 5000.0) if feature == "Area" else float(series.max())
                default = float(series.median())
                is_integer = bool(np.all(np.isclose(series, np.round(series))))
                label = feature.replace("_", " ")
                if is_integer:
                    input_values[feature] = column.number_input(
                        label, min_value=int(lower), max_value=int(upper),
                        value=int(round(default)), step=1
                    )
                else:
                    input_values[feature] = column.number_input(
                        label, min_value=float(lower), max_value=float(upper),
                        value=float(default), step=0.5, format="%.1f"
                    )

            for feature in categorical_features:
                categories = list(encoder.categories_[categorical_features.index(feature)])
                if not categories:
                    st.error("No known categories were found for " + feature + ".")
                    st.stop()
                input_values[feature] = st.selectbox(
                    feature.replace("_", " "), categories
                )

            submitted = st.form_submit_button("Estimate house price  →", use_container_width=True)

        if submitted:
            property_frame = pd.DataFrame([input_values], columns=numeric_features + categorical_features)
            ready = prepare_features(
                property_frame, encoder, numeric_features, categorical_features, model_features
            )
            estimated_price = float(model.predict(ready)[0])
            st.session_state["latest_prediction"] = estimated_price
            st.session_state["latest_property"] = input_values

    with right:
        st.markdown('<div class="section-kicker">02 / Your estimate</div>', unsafe_allow_html=True)
        st.subheader("Estimated sale price")
        if "latest_prediction" in st.session_state:
            price = st.session_state["latest_prediction"]
            st.markdown(
                f'<div class="result-card"><div class="result-label">Model estimate</div>'
                f'<div class="result-value">{price:,.0f}</div>'
                f'<div class="small-note">Displayed in the same price units as the training dataset.</div></div>',
                unsafe_allow_html=True
            )
            st.success("Estimate generated successfully.")
            with st.expander("Review submitted property details"):
                st.dataframe(
                    pd.DataFrame([st.session_state["latest_property"]]).T.rename(columns={0: "Value"}),
                    use_container_width=True
                )
        else:
            st.markdown(
                '<div class="result-card"><div class="result-label">Waiting for property details</div>'
                '<div class="result-value">— — —</div>'
                '<div class="small-note">Complete the form and select Estimate house price to see the model result.</div></div>',
                unsafe_allow_html=True
            )

        st.write("")
        st.info("The estimate is a machine-learning prediction, not a property valuation or a guaranteed sale price.")

    st.divider()
    st.markdown('<div class="section-kicker">Market snapshot</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Properties in dataset", f"{len(data):,}")
    m2.metric("Average sale price", f"{data[TARGET].mean():,.0f}")
    m3.metric("Median sale price", f"{data[TARGET].median():,.0f}")

elif page == "Model insights":
    st.markdown('<div class="section-kicker">Model performance</div>', unsafe_allow_html=True)
    st.title("How the model performs")
    try:
        scores = evaluate_model(
            model, encoder, data, numeric_features, categorical_features, model_features
        )
        k1, k2, k3 = st.columns(3)
        k1.metric("Mean absolute error", f"{scores['mae']:,.1f}")
        k2.metric("Root mean squared error", f"{scores['rmse']:,.1f}")
        k3.metric("R² score", f"{scores['r2']:.3f}")
        st.caption("Metrics are recalculated on the same 80/20 test split (random_state=42) used in the notebook.")
        chart_data = pd.DataFrame({
            "Actual": scores["actual"],
            "Predicted": scores["predicted"]
        })
        st.subheader("Actual vs predicted")
        st.scatter_chart(chart_data, x="Actual", y="Predicted", use_container_width=True)
    except Exception as error:
        st.warning("Model metrics could not be calculated: " + str(error))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average price by bedrooms")
        st.bar_chart(data.groupby("Bedrooms")[TARGET].mean())
    with c2:
        st.subheader("Area and sale price")
        st.scatter_chart(data, x="Area", y=TARGET, use_container_width=True)

    with st.expander("Preview dataset"):
        st.dataframe(data.head(30), use_container_width=True)

else:
    st.markdown('<div class="section-kicker">About this project</div>', unsafe_allow_html=True)
    st.title("A transparent, data-led estimate")
    st.write(
        "This application uses the saved Linear Regression model and the same OneHotEncoder "
        "that were fitted in the project notebook. Numerical and categorical inputs are "
        "assembled in the exact feature order expected by the model."
    )
    st.subheader("Model workflow")
    st.markdown(
        """
        1. Load the housing dataset.
        2. Clean missing values and duplicate records.
        3. Explore distributions and feature relationships.
        4. One-hot encode categorical columns.
        5. Train Linear Regression on the training split.
        6. Evaluate with MAE, RMSE, and R².
        7. Save the model and preprocessing artifacts for reuse.
        """
    )
    st.subheader("Input features")
    st.write(", ".join(numeric_features + categorical_features))
    st.caption("The prediction is limited by the quality, coverage, and patterns in the training data.")
