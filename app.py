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
    :root { --ink:#202a25; --muted:#788079; --green:#173d32; --green2:#245444; --sage:#e7ede5; --cream:#f7f6f1; --line:#e9e8e1; --gold:#b58a5a; }
    html,body,[class*='css'] { font-family:'DM Sans',sans-serif; color:var(--ink); }
    .stApp { background:#f8f7f3; }
    [data-testid='stHeader'] { background:rgba(248,247,243,.92); }
    [data-testid='stSidebar'] { background:#fbfaf6; border-right:1px solid #eae9e2; }
    [data-testid='stSidebar'] * { color:#27332d !important; }
    [data-testid='stSidebar'] [data-testid='stRadio'] label { padding:.55rem .7rem; border-radius:10px; font-size:.92rem; }
    [data-testid='stSidebar'] [data-testid='stRadio'] label:hover { background:#edf1e9; }
    /* Simple text navigation: remove the redundant radio circles */
    [data-testid='stSidebar'] [data-testid='stRadio'] [role='radio'] > div:first-child {
        display:none !important;
    }
    [data-testid='stSidebar'] [data-testid='stRadio'] [role='radio'] {
        gap:0 !important;
        padding:.62rem .8rem !important;
        border-radius:10px !important;
    }
    [data-testid='stSidebar'] [data-testid='stRadio'] [role='radio'][aria-checked='true'] {
        background:#e6eee5 !important;
        font-weight:700 !important;
    }
    [data-testid='stSidebar'] [data-testid='stLinkButton'] a {
        display:flex !important;
        justify-content:center !important;
        align-items:center !important;
        width:100% !important;
        min-height:2.8rem !important;
        padding:.65rem .8rem !important;
        border-radius:10px !important;
        background:#173d32 !important;
        border:1px solid #245444 !important;
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
        font-weight:700 !important;
        text-decoration:none !important;
    }
    [data-testid='stSidebar'] [data-testid='stLinkButton'] a * {
        color:#ffffff !important;
        -webkit-text-fill-color:#ffffff !important;
    }
    [data-testid='stSidebar'] [data-testid='stRadio'] [aria-checked='true'] { background:#e6eee5; font-weight:700; }
    [data-testid='stSidebar'] [data-testid='stMarkdownContainer'] h2 { font-family:'Playfair Display',serif !important; letter-spacing:.12em; color:#173d32; }
    .brandbar { display:flex; align-items:center; justify-content:center; gap:13px; padding:.25rem 0 1.2rem; border-bottom:1px solid #ecebe4; margin-bottom:1.3rem; }
    .brandmark { width:38px; height:38px; border-radius:50%; display:grid; place-items:center; background:#173d32; color:#f8f7f1; font-size:1.35rem; }
    .brandname { font-family:'Playfair Display',serif; font-size:1.55rem; letter-spacing:.1em; color:#1b332b; line-height:1.05; }
    .brandtag { color:#8a806e; font-size:.58rem; letter-spacing:.28em; text-align:center; margin-top:3px; }
    .hero { background:linear-gradient(110deg,#f0f2e9,#fbfaf6 72%); color:#1d3028; padding:1.7rem 2rem; border:1px solid #e8e9df; border-radius:19px; box-shadow:0 7px 24px rgba(35,48,39,.035); margin:.25rem 0 1.5rem; position:relative; overflow:hidden; }
    .hero:after { content:'⌂'; position:absolute; right:4%; top:-2.2rem; font-size:10rem; line-height:1; color:rgba(23,61,50,.055); font-family:'Playfair Display',serif; }
    .eyebrow,.section-kicker { text-transform:uppercase; letter-spacing:.16em; font-size:.66rem; font-weight:700; color:#9a7953; }
    .hero h1 { font-family:'Playfair Display',serif; font-size:clamp(2rem,3.5vw,3rem); font-weight:600; letter-spacing:-.025em; line-height:1.08; margin:.35rem 0 .5rem; color:#173d32; }
    .hero p { color:#6e7971; max-width:680px; margin:0; font-size:.94rem; line-height:1.65; }
    h1,h2,h3 { color:#202a25; letter-spacing:-.02em; }
    h2,h3 { font-family:'Playfair Display',serif !important; font-weight:600 !important; }
    .section-kicker { color:#8d795e; margin-bottom:.3rem; }
    .result-card { background:#fffefa; border:1px solid #e9e8e1; border-radius:18px; padding:1.45rem 1.55rem; box-shadow:0 8px 24px rgba(30,43,35,.045); min-height:180px; }
    .result-label { color:#7b847d; font-size:.7rem; text-transform:uppercase; letter-spacing:.14em; font-weight:700; }
    .result-value { color:#173d32; font-family:'Playfair Display',serif; font-size:clamp(2rem,3.7vw,3rem); font-weight:700; margin:.45rem 0; letter-spacing:-.03em; }
    div[data-testid='stMetric'] { background:#fffefa; border:1px solid #e9e8e1; padding:.95rem 1.05rem; border-radius:15px; box-shadow:0 5px 18px rgba(30,43,35,.03); }
    div[data-testid='stMetricLabel'] { color:#7b847d; }
    div[data-testid='stMetricValue'] { color:#173d32; font-family:'Playfair Display',serif; }
    .stButton > button,.stFormSubmitButton > button { background:#173d32; color:#fff; border:1px solid #173d32; border-radius:10px; padding:.65rem 1.15rem; font-weight:700; min-height:2.7rem; transition:all .18s ease; }
    .stButton > button:hover,.stFormSubmitButton > button:hover { background:#b58a5a; border-color:#b58a5a; color:#fff; }
    [data-testid='stForm'] { background:#fffefa; border:1px solid #e9e8e1; padding:1.2rem; border-radius:17px; box-shadow:0 7px 22px rgba(30,43,35,.035); }
    [data-testid='stExpander'] { background:#fffefa; border:1px solid #e9e8e1; border-radius:12px; }
    [data-testid='stAlert'] { border-radius:12px; }
    hr { border-color:#e9e8e1; }
    .small-note { color:#7b847d; font-size:.82rem; line-height:1.55; }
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
    <div class="brandbar"><div class="brandmark">⌂</div><div><div class="brandname">HOMESCAPE</div><div class="brandtag">PROPERTY INTELLIGENCE</div></div></div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">A smarter view of residential property</div>
      <h1>Discover your property's<br>estimated market value.</h1>
      <p>Explore property insights and generate a data-driven estimate using our house price prediction model.</p>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    appearance_left, appearance_right = st.columns(2)
    with appearance_left:
        if st.button("LIGHT", key="light_mode", use_container_width=True):
            st.session_state["homespace_theme"] = "Light"
    with appearance_right:
        if st.button("DARK", key="dark_mode", use_container_width=True):
            st.session_state["homespace_theme"] = "Dark"

    st.markdown("## HOMESCAPE")
    st.caption("RESIDENTIAL PROPERTY")
    st.divider()
    navigation = {
        "⌂  Dashboard": "Dashboard",
        "⌂  Residences": "Residences",
        "▦  Projects": "Projects",
        "▢  Bookings": "Bookings",
        "♧  Leads": "Leads",
        "◷  Reports": "Reports",
        "⚙  Settings": "Settings",
    }
    selected_nav = st.radio(
        "Navigate",
        list(navigation.keys()),
        label_visibility="collapsed",
        key="homespace_navigation"
    )
    page = navigation[selected_nav]
    st.divider()
    st.link_button(
        "View GitHub Repository ↗",
        "https://github.com/MdJahid10080/House-Price-Prediction-Linear-Regression",
        use_container_width=True
    )

if st.session_state.get("homespace_theme") == "Dark":
    st.markdown(
        """
        <style>
        /* HOMESCAPE dark mode: unified surfaces, readable text and native controls */
        :root, html, body { color-scheme:dark !important; }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stMainBlockContainer"], section.main {
            background:#111a15 !important;
            color:#f2f4ed !important;
        }
        [data-testid="stHeader"] { background:#111a15 !important; }
        [data-testid="stSidebar"] {
            background:#0c1510 !important;
            border-right:1px solid #304338 !important;
        }
        [data-testid="stSidebar"] * { color:#f2f4ed !important; }

        /* All normal text and headings */
        [data-testid="stMain"] p, [data-testid="stMain"] li,
        [data-testid="stMain"] label, [data-testid="stMain"] small,
        [data-testid="stMain"] span, [data-testid="stMain"] strong,
        [data-testid="stMain"] em, [data-testid="stMain"] code,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] *,
        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] * {
            color:#f2f4ed !important;
        }
        h1,h2,h3,h4,h5,h6 { color:#fffdf5 !important; }
        .brandname,.hero h1 { color:#f1f3e9 !important; }
        .brandbar { border-color:#34483a !important; }
        .hero {
            background:linear-gradient(115deg,#20382b,#18271e) !important;
            border:1px solid #3a5141 !important;
        }
        .hero p,.small-note,.result-label,.section-kicker,
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] * { color:#c4d0c4 !important; }

        /* Form panels, result cards, metrics, alerts and expanders */
        .result-card, [data-testid="stForm"],
        [data-testid="stExpander"], [data-testid="stDataFrame"],
        [data-testid="stTable"], [data-testid="stAlert"],
        [data-testid="stNotification"], [data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stMetric"] {
            background:#1c2a21 !important;
            border:1px solid #3a5141 !important;
            color:#f2f4ed !important;
        }
        [data-testid="stAlert"] > div,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
            background:#24362a !important;
            color:#f2f4ed !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stNotification"] *,
        [data-testid="stExpander"] *,
        [data-testid="stDataFrame"] *,
        [data-testid="stTable"] * { color:#f2f4ed !important; }
        [data-testid="stAlert"] svg { fill:#dce9d8 !important; }
        .result-value, div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] * { color:#e2ecd9 !important; }

        /* Text boxes, number inputs, steppers, dropdowns and menus */
        input, textarea,
        [data-baseweb="input"], [data-baseweb="input"] input,
        [data-baseweb="textarea"], [data-baseweb="textarea"] textarea,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            background:#17241c !important;
            color:#ffffff !important;
            -webkit-text-fill-color:#ffffff !important;
            border-color:#607565 !important;
            caret-color:#e5c18d !important;
        }
        [data-testid="stNumberInput"] button,
        [data-testid="stNumberInput"] button *,
        [data-baseweb="select"] > div,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span,
        [data-baseweb="popover"] > div,
        [role="listbox"], [role="option"] {
            background:#17241c !important;
            color:#ffffff !important;
            -webkit-text-fill-color:#ffffff !important;
            border-color:#607565 !important;
        }
        [role="option"]:hover, [aria-selected="true"] {
            background:#34513d !important;
            color:#ffffff !important;
        }
        [data-testid="stNumberInput"] button:hover,
        [data-testid="stNumberInput"] button:focus {
            background:#34513d !important;
            color:#ffffff !important;
        }
        [data-testid="stSelectbox"] label,
        [data-testid="stNumberInput"] label,
        [data-testid="stTextInput"] label,
        [data-testid="stRadio"] label,
        [data-testid="stCheckbox"] label { color:#f2f4ed !important; }

        /* Appearance controls: force visible labels and consistent dark surfaces */
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button,
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button p,
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button span,
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button div {
            background:#26372c !important;
            color:#fffdf5 !important;
            -webkit-text-fill-color:#fffdf5 !important;
            opacity:1 !important;
            visibility:visible !important;
            font-size:.88rem !important;
            font-weight:700 !important;
            line-height:1.2 !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
            min-height:2.8rem !important;
            border:1px solid #617666 !important;
            border-radius:11px !important;
            box-shadow:none !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover {
            background:#3a5542 !important;
            border-color:#d0aa78 !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover * {
            background:transparent !important;
            color:#ffffff !important;
            -webkit-text-fill-color:#ffffff !important;
        }

        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button {
            min-height:2.8rem !important;
            background:#1c2a21 !important;
            color:#f2f4ed !important;
            -webkit-text-fill-color:#f2f4ed !important;
            border:1px solid #607565 !important;
            border-radius:12px !important;
            font-weight:700 !important;
            opacity:1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button *,
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button p {
            color:#f2f4ed !important;
            -webkit-text-fill-color:#f2f4ed !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button:hover {
            background:#34513d !important;
            border-color:#c39a68 !important;
        }

        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button {
            min-height:2.8rem !important;
            background:#1c2a21 !important;
            color:#f2f4ed !important;
            -webkit-text-fill-color:#f2f4ed !important;
            border:1px solid #607565 !important;
            border-radius:12px !important;
            font-weight:700 !important;
            opacity:1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button *,
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button p {
            color:#f2f4ed !important;
            -webkit-text-fill-color:#f2f4ed !important;
        }
        [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton > button:hover {
            background:#34513d !important;
            border-color:#c39a68 !important;
        }

        /* Buttons, tabs, navigation, focus states and dividers */
        .stButton > button, .stFormSubmitButton > button,
        [data-testid="stDownloadButton"] button {
            background:#c39a68 !important;
            color:#142017 !important;
            border:1px solid #c39a68 !important;
        }
        .stButton > button *, .stFormSubmitButton > button *,
        [data-testid="stDownloadButton"] button * {
            color:#142017 !important;
            -webkit-text-fill-color:#142017 !important;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            background:#dfbd8e !important;
            border-color:#dfbd8e !important;
        }
        [data-testid="stTabs"] button,
        [data-testid="stExpander"] summary { color:#f2f4ed !important; }
        [data-testid="stRadio"] label { color:#f2f4ed !important; }
        /* Dark sidebar navigation and repository link */
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] {
            background:transparent !important;
            color:#f2f4ed !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"][aria-checked="true"] {
            background:#34483a !important;
            color:#ffffff !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] [role="radio"] * {
            color:#f2f4ed !important;
            -webkit-text-fill-color:#f2f4ed !important;
        }
        [data-testid="stSidebar"] [data-testid="stLinkButton"] a {
            background:#c39a68 !important;
            border-color:#c39a68 !important;
            color:#142017 !important;
            -webkit-text-fill-color:#142017 !important;
        }
        [data-testid="stSidebar"] [data-testid="stLinkButton"] a * {
            color:#142017 !important;
            -webkit-text-fill-color:#142017 !important;
        }
        button:focus-visible, input:focus, textarea:focus {
            outline:2px solid #d5ad78 !important;
            outline-offset:2px !important;
        }
        hr { border-color:#34483a !important; }
        </style>
        """,
        unsafe_allow_html=True
    )

if page in ("Dashboard", "Residences"):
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

elif page == "Reports":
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

elif page == "Projects":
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

elif page == "Bookings":
    st.markdown('<div class="section-kicker">Workspace</div>', unsafe_allow_html=True)
    st.title("Bookings")
    st.info("Booking management is not part of this house-price prediction project yet.")

elif page == "Leads":
    st.markdown('<div class="section-kicker">Workspace</div>', unsafe_allow_html=True)
    st.title("Leads")
    st.info("Lead management is not part of this house-price prediction project yet.")

elif page == "Settings":
    st.markdown('<div class="section-kicker">Preferences</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.write("Choose the appearance of your HOMESCAPE workspace using the sun and moon controls at the top of the sidebar.")
    st.write("Model: Linear Regression")
    st.write("Input range: Area is capped at 5,000.")
