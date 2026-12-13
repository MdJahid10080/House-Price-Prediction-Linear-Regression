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
    page_title="HOMESCAPE | House Price Intelligence",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
    :root { --ink:#182b27; --muted:#718079; --forest:#173d34; --forest-2:#245648; --sage:#dce8dd; --brass:#c18b55; --cream:#f6f4ed; --line:#e4e7df; }
    html, body, [class*='css'] { font-family:'DM Sans',sans-serif; color:var(--ink); }
    .stApp { background:radial-gradient(ellipse at 92% 0%,rgba(196,213,194,.42),transparent 28%),linear-gradient(180deg,#f8f7f1 0%,#f1f2eb 100%); }
    [data-testid='stHeader'] { background:rgba(248,247,241,.82); }
    [data-testid='stToolbar'] { right:1rem; }
    [data-testid='stSidebar'] { background:linear-gradient(165deg,#102b26 0%,#173d34 58%,#214d40 100%); border-right:1px solid rgba(255,255,255,.08); }
    [data-testid='stSidebar'] * { color:#f4f3e9 !important; }
    [data-testid='stSidebar'] [data-testid='stRadio'] label { padding:.42rem .55rem; border-radius:9px; }
    [data-testid='stSidebar'] [data-testid='stRadio'] label:hover { background:rgba(255,255,255,.08); }
    .hero { background:linear-gradient(112deg,#102b26 0%,#1a4338 56%,#315e4b 100%); color:#f8f6ee; padding:2.65rem 2.8rem; border:1px solid rgba(255,255,255,.08); border-radius:26px; box-shadow:0 22px 55px rgba(20,49,40,.16); margin:.45rem 0 2rem; position:relative; overflow:hidden; }
    .hero:before { content:''; position:absolute; inset:0; opacity:.15; background-image:linear-gradient(rgba(255,255,255,.13) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.13) 1px,transparent 1px); background-size:42px 42px; mask-image:linear-gradient(110deg,black,transparent 78%); }
    .hero:after { content:'⌂'; position:absolute; right:5%; top:-2.3rem; font-size:13rem; line-height:1; color:rgba(226,194,151,.13); font-family:'Playfair Display',serif; transform:rotate(-8deg); }
    .hero > * { position:relative; z-index:1; }
    .eyebrow,.section-kicker { text-transform:uppercase; letter-spacing:.19em; font-size:.68rem; font-weight:700; }
    .eyebrow { color:#dfbd91; }
    .hero h1 { font-family:'Playfair Display',serif; font-size:clamp(2.5rem,5vw,4.1rem); font-weight:600; letter-spacing:-.035em; line-height:1.02; margin:.65rem 0 .85rem; color:#fffdf6; }
    .hero p { color:#dce8df; max-width:650px; margin:0; font-size:1.02rem; line-height:1.7; }
    .section-kicker { color:#9a7048; margin-bottom:.35rem; }
    h1,h2,h3 { color:var(--ink); letter-spacing:-.025em; }
    h2,h3 { font-family:'Playfair Display',serif !important; font-weight:600 !important; }
    .result-card { background:linear-gradient(145deg,#fffefa 0%,#f5f5ed 100%); border:1px solid #e4e5da; border-radius:22px; padding:1.65rem 1.75rem; box-shadow:0 14px 38px rgba(30,49,39,.07); min-height:190px; }
    .result-label { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.16em; font-weight:700; }
    .result-value { color:var(--forest); font-family:'Playfair Display',serif; font-size:clamp(2.2rem,4vw,3.35rem); font-weight:700; margin:.55rem 0; letter-spacing:-.04em; }
    div[data-testid='stMetric'] { background:rgba(255,255,250,.82); border:1px solid var(--line); padding:1.05rem 1.15rem; border-radius:17px; box-shadow:0 5px 18px rgba(30,49,39,.035); }
    div[data-testid='stMetricLabel'] { color:#718079; }
    div[data-testid='stMetricValue'] { color:#173d34; font-family:'Playfair Display',serif; }
    .stButton > button,.stFormSubmitButton > button { background:#173d34; color:#fffdf6; border:1px solid #173d34; border-radius:11px; padding:.72rem 1.25rem; font-weight:700; min-height:2.85rem; transition:all .18s ease; box-shadow:0 5px 13px rgba(23,61,52,.12); }
    .stButton > button:hover,.stFormSubmitButton > button:hover { background:#c18b55; border-color:#c18b55; color:#172c26; transform:translateY(-1px); }
    [data-testid='stForm'] { background:rgba(255,255,250,.76); border:1px solid #e4e7df; padding:1.35rem; border-radius:20px; box-shadow:0 10px 30px rgba(30,49,39,.045); }
    [data-testid='stTextInput'] input,[data-testid='stNumberInput'] input,[data-testid='stSelectbox'] div[data-baseweb='select'] { border-radius:10px; }
    [data-testid='stExpander'] { background:rgba(255,255,250,.65); border:1px solid var(--line); border-radius:13px; }
    [data-testid='stAlert'] { border-radius:13px; }
    hr { border-color:#e1e5dc; }
    .small-note { color:var(--muted); font-size:.83rem; line-height:1.55; }
    footer { visibility:hidden; }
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
    st.markdown("## HOMESCAPE")
    st.caption("PROPERTY INTELLIGENCE")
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
