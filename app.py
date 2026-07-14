import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Smartphone Price Prediction",
    page_icon="📱",
    layout="wide"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
<style>

.stApp{
    background: linear-gradient(to right, #eef2f3, #d9e4f5);
}

h1{
    text-align:center;
    color:#1565C0;
}

div.stButton > button{
    background-color:#1565C0;
    color:white;
    width:100%;
    height:55px;
    border-radius:12px;
    font-size:20px;
    font-weight:bold;
    border:none;
}

div.stButton > button:hover{
    background-color:#0D47A1;
    color:white;
}

.prediction{
    /* new design: soft gradient, subtle shadow, prominent price */
    background: linear-gradient(90deg, #fff9e6, #ffecc2);
    padding:22px 28px;
    border-radius:14px;
    text-align:center;
    font-size:20px;
    font-weight:700;
    color:#0b2f6b;
    border-left: 6px solid #1565C0;
    box-shadow: 0 8px 20px rgba(16,24,40,0.08);
}

.prediction .price-value{
    display:block;
    margin-top:8px;
    color:#b71c1c;
    font-size:34px;
    font-weight:900;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ---------------- #

col1, col2, col3 = st.columns([1,2,1])

st.markdown("<h1>📱 Smartphone Price Prediction</h1>", unsafe_allow_html=True)

# Add requested illustrative image (wider and shorter)
st.markdown(
    '<div style="text-align:center;">'
    '<img src="https://www.ai2.upv.es/wp-content/uploads/2022/04/stochastic-seasonal-models.jpg" '
    'alt="Stochastic seasonal models" width="900" height="300" '
    'style="object-fit:cover;border-radius:6px;"/>'
    '</div>',
    unsafe_allow_html=True
)

st.write("### Enter Specifications to Predict the Price of a Smartphone")

# ---------------- LOAD MODEL ---------------- #

model = joblib.load("cellphone_price_prediction_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- INPUTS ---------------- #

# Determine feature order from scaler/model if available, else fall back to CSV header
try:
    df_header = pd.read_csv('Cellphone.csv', nrows=1)
    csv_cols = df_header.columns.tolist()
except Exception:
    csv_cols = []

feature_cols = [c for c in csv_cols if c != 'Price']
feature_order = None
for src in (scaler, model):
    try:
        if hasattr(src, 'feature_names_in_'):
            feature_order = list(src.feature_names_in_)
            break
    except Exception:
        continue
if feature_order is None:
    feature_order = feature_cols

# Put first 12 fields first, remaining fields after
first_fields = feature_order[:12]
last_fields = feature_order[12:]

# helper to create reasonable widgets based on CSV samples
def _make_widget(col_name, example_df):
    # nice display names for known columns
    def get_display_name(c):
        mapping = {
            'resoloution': 'Resolution',
            'ppi': 'PPI',
            'cpu core': 'CPU Cores',
            'cpu freq': 'CPU Frequency (GHz)',
            'internal mem': 'Internal Storage (GB)',
            'Front_Cam': 'Front Camera (MP)',
            'RearCam': 'Rear Camera (MP)',
            'battery': 'Battery (mAh)',
            'thickness': 'Thickness (mm)',
            'weight': 'Weight (g)',
            'ram': 'RAM (GB)',
            'Product_id': 'Product ID',
            'Price': 'Price (target)',
            'Sale': 'Sale'
        }
        if c in mapping:
            return mapping[c]
        # generic formatting: replace underscores, titlecase
        return c.replace('_', ' ').title()

    display_label = get_display_name(col_name)
    series = example_df[col_name]

    # numeric
    if np.issubdtype(series.dtype, np.number):
        minv = float(series.min())
        maxv = float(series.max())
        meanv = float(series.mean())
        # integer-like
        if np.all(np.floor(series.fillna(0)) == series.fillna(0)):
            try:
                return st.number_input(display_label, value=int(round(meanv)), min_value=int(round(minv)), max_value=int(round(maxv)))
            except Exception:
                return st.number_input(display_label, value=meanv)
        else:
            step = (maxv - minv) / 100 if maxv > minv else 0.1
            return st.slider(display_label, min_value=minv, max_value=maxv, value=meanv, step=step)
    # fallback
    return st.text_input(display_label, value='')

# load a small sample for widget ranges
try:
    sample_df = pd.read_csv('Cellphone.csv', usecols=feature_order, nrows=200)
except Exception:
    # fallback minimal DataFrame
    sample_df = pd.DataFrame({c: [0] for c in feature_order})

inputs = {}
col_a, col_b = st.columns(2)
with col_a:
    for i, col in enumerate(first_fields):
        if i % 2 == 0:
            inputs[col] = _make_widget(col, sample_df)
with col_b:
    for i, col in enumerate(first_fields):
        if i % 2 == 1:
            inputs[col] = _make_widget(col, sample_df)

# remaining fields at the end
for col in last_fields:
    inputs[col] = _make_widget(col, sample_df)

st.write("")

# ---------------- PREDICTION ---------------- #

if st.button("🔮 Predict Price"):

    # assemble inputs in the same order used for training
    input_order = feature_order
    input_list = []
    for col in input_order:
        val = inputs.get(col)
        # coerce to numeric where possible
        try:
            val_num = float(val)
        except Exception:
            try:
                val_num = float(str(val).replace(',',''))
            except Exception:
                val_num = 0.0
        input_list.append(val_num)

    input_data = np.array([input_list])

    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled)

    st.markdown(
        f"""
        <div class="prediction">
            <div>💰 Estimated Smartphone Price</div>
            <div class="price-value">${prediction[0]:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

