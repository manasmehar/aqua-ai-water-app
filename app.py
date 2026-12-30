from datetime import datetime
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Page Configuration
st.set_page_config(
    page_title="AquaAI - Water Quality Predictor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Modern Ocean Theme & Mobile Responsiveness
st.markdown(
    """
<style>
    .main-banner {
        background: linear-gradient(135deg, #0077b6 0%, #00b4d8 50%, #90e0ef 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 119, 182, 0.3);
        margin-bottom: 20px;
    }
    .main-banner h1 {
        color: white;
        margin: 0;
        font-size: 2.2rem;
    }
    .main-banner p {
        color: #f0f8ff;
        font-size: 1.05rem;
        margin-top: 8px;
    }
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Load Model & Preprocessors
@st.cache_resource
def load_assets():
  def load_file(filename):
    try:
      return joblib.load(filename)
    except Exception:
      with open(filename, "rb") as f:
        return pickle.load(f)

  imputer = load_file("imputer.pkl")
  scaler = load_file("scaler.pkl")
  model = tf.keras.models.load_model("water_model.keras", compile=False)
  return imputer, scaler, model


imputer, scaler, model = load_assets()


# Version-safe preprocessing function (avoids sklearn version mismatch errors)
def preprocess_data(X):
  X_clean = np.array(X, dtype=float, copy=True)
  if hasattr(imputer, "statistics_"):
    nan_mask = np.isnan(X_clean)
    if nan_mask.any():
      X_clean[nan_mask] = np.take(imputer.statistics_, np.where(nan_mask)[1])
  if hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
    return (X_clean - scaler.mean_) / scaler.scale_
  return scaler.transform(X_clean)


# Default Values
defaults = {
    "ph": 7.08,
    "hardness": 196.37,
    "solids": 20927.83,
    "chloramines": 7.12,
    "sulfate": 333.78,
    "conductivity": 426.21,
    "organic_carbon": 14.28,
    "trihalomethanes": 66.40,
    "turbidity": 3.97,
}

for key, val in defaults.items():
  if key not in st.session_state:
    st.session_state[key] = val

# Sidebar: Quick Presets & Info
with st.sidebar:
  st.markdown("## ⚡ Quick Test Presets")
  st.caption("Tap a button to auto-fill real water samples:")

  if st.button("✅ Safe Drinking Water", use_container_width=True):
    st.session_state.update({
        "ph": 7.12,
        "hardness": 156.70,
        "solids": 18767.65,
        "chloramines": 8.61,
        "sulfate": 365.47,
        "conductivity": 401.42,
        "organic_carbon": 13.85,
        "trihalomethanes": 86.15,
        "turbidity": 3.36,
    })
    st.rerun()

  if st.button("⚠️ Contaminated Water", use_container_width=True):
    st.session_state.update({
        "ph": 3.71,
        "hardness": 129.42,
        "solids": 18630.05,
        "chloramines": 6.63,
        "sulfate": 333.00,
        "conductivity": 592.88,
        "organic_carbon": 15.18,
        "trihalomethanes": 56.32,
        "turbidity": 4.50,
    })
    st.rerun()

  if st.button("🧪 High Turbidity Sample", use_container_width=True):
    st.session_state.update({
        "ph": 8.85,
        "hardness": 245.10,
        "solids": 31200.00,
        "chloramines": 9.40,
        "sulfate": 410.50,
        "conductivity": 540.00,
        "organic_carbon": 18.20,
        "trihalomethanes": 92.10,
        "turbidity": 6.15,
    })
    st.rerun()

  if st.button("🔄 Reset Defaults", use_container_width=True):
    st.session_state.update(defaults)
    st.rerun()

  st.divider()
  st.markdown("### 📱 Mobile & Web App")
  st.info(
      "Powered by an Artificial Neural Network (ANN) trained on 9"
      " physicochemical water quality indicators."
  )

# Top Gradient Banner
st.markdown(
    """
<div class="main-banner">
    <h1>💧 AquaAI: Smart Water Potability System</h1>
    <p>Deep Learning Powered Water Safety Analyzer & WHO Standard Benchmark</p>
</div>
""",
    unsafe_allow_html=True,
)

# Mode Selection Tabs (Single Sample vs Batch CSV)
mode_tab1, mode_tab2 = st.tabs(
    ["🔬 Single Water Sample Test", "📂 Bulk CSV File Prediction"]
)

with mode_tab1:
  st.subheader("🧪 Enter Water Parameters")
  col1, col2, col3 = st.columns(3)

  with col1:
    ph = st.number_input(
        "pH Level (0 - 14)",
        min_value=0.0,
        max_value=14.0,
        key="ph",
        help="WHO Safe Range: 6.5 - 8.5",
    )
    hardness = st.number_input(
        "Hardness (mg/L)",
        min_value=0.0,
        key="hardness",
        help="Calcium & Magnesium concentration",
    )
    solids = st.number_input(
        "Total Solids / TDS (ppm)",
        min_value=0.0,
        key="solids",
        help="Total dissolved minerals in water",
    )

  with col2:
    chloramines = st.number_input(
        "Chloramines (ppm)",
        min_value=0.0,
        key="chloramines",
        help="Disinfectant level (WHO limit: < 4 ppm)",
    )
    sulfate = st.number_input(
        "Sulfate (mg/L)",
        min_value=0.0,
        key="sulfate",
        help="Naturally occurring mineral sulfate",
    )
    conductivity = st.number_input(
        "Conductivity (μS/cm)",
        min_value=0.0,
        key="conductivity",
        help="Electrical conductivity (WHO: < 400)",
    )

  with col3:
    organic_carbon = st.number_input(
        "Organic Carbon (ppm)",
        min_value=0.0,
        key="organic_carbon",
        help="Total organic carbon content",
    )
    trihalomethanes = st.number_input(
        "Trihalomethanes (μg/L)",
        min_value=0.0,
        key="trihalomethanes",
        help="Chemical byproduct (WHO limit: < 80)",
    )
    turbidity = st.number_input(
        "Turbidity (NTU)",
        min_value=0.0,
        key="turbidity",
        help="Water clarity (WHO limit: < 5.0 NTU)",
    )

  st.write("")
  if st.button(
      "🚀 Run AI Water Analysis", type="primary", use_container_width=True
  ):
    input_data = np.array(
        [[
            ph,
            hardness,
            solids,
            chloramines,
            sulfate,
            conductivity,
            organic_carbon,
            trihalomethanes,
            turbidity,
        ]],
        dtype=float,
    )

    input_scaled = preprocess_data(input_data)
    prob = float(model.predict(input_scaled, verbose=0)[0][0])

    is_potable = prob >= 0.5
    confidence = prob * 100 if is_potable else (1 - prob) * 100
    safety_score = int(prob * 100)

    st.divider()
    st.subheader("📊 AI Diagnostic Summary")

    r1, r2, r3 = st.columns([2, 1, 1])
    with r1:
      if is_potable:
        st.success("### ✅ POTABLE (Safe for Drinking)")
        st.write(
            "The AI model confirms this water sample aligns with safe drinking"
            " water standards."
        )
      else:
        st.error("### ❌ NOT POTABLE (Unsafe to Drink)")
        st.write(
            "Warning: This water sample is predicted unsafe. Filtration or"
            " purification is required."
        )

    with r2:
      st.metric("AI Confidence", f"{confidence:.1f}%")
      st.progress(int(confidence))

    with r3:
      st.metric("Potability Score", f"{safety_score} / 100")
      st.progress(safety_score)

    # Smart Parameter Health Alerts
    st.subheader("🩺 Parameter Health Check (WHO Guidelines)")
    warnings = []
    if ph < 6.5 or ph > 8.5:
      warnings.append(
          f"**pH ({ph})** is outside the WHO safe range (6.5 - 8.5)."
      )
    if turbidity > 5.0:
      warnings.append(
          f"**Turbidity ({turbidity} NTU)** is high (> 5.0 NTU), indicating"
          " cloudiness/particles."
      )
    if trihalomethanes > 80.0:
      warnings.append(
          f"**Trihalomethanes ({trihalomethanes} μg/L)** exceeds the 80 μg/L"
          " safety threshold."
      )
    if conductivity > 400.0:
      warnings.append(
          f"**Conductivity ({conductivity} μS/cm)** is above the 400 μS/cm"
          " standard."
      )

    if warnings:
      for w in warnings:
        st.warning(f"⚠️ {w}")
    else:
      st.info(
          "✨ Key critical indicators (pH, Turbidity, Trihalomethanes) are"
          " within standard limits."
      )

    # Comparison Table & Visual Chart
    comparison_df = pd.DataFrame({
        "Parameter": [
            "pH",
            "Hardness",
            "Chloramines",
            "Sulfate",
            "Conductivity",
            "Organic Carbon",
            "Trihalomethanes",
            "Turbidity",
        ],
        "Your Sample": [
            ph,
            hardness,
            chloramines,
            sulfate,
            conductivity,
            organic_carbon,
            trihalomethanes,
            turbidity,
        ],
        "Dataset Avg": [7.08, 196.37, 7.12, 333.78, 426.21, 14.28, 66.40, 3.97],
        "WHO Guideline": [
            "6.5 - 8.5",
            "< 200 mg/L",
            "< 4.0 ppm",
            "< 250 mg/L",
            "< 400 μS/cm",
            "< 4.0 ppm",
            "< 80 μg/L",
            "< 5.0 NTU",
        ],
    })

    t1, t2 = st.tabs(["📊 Interactive Bar Chart", "📋 Full Comparison Table"])
    with t1:
      st.bar_chart(
          comparison_df.set_index("Parameter")[["Your Sample", "Dataset Avg"]],
          color=["#0077b6", "#90e0ef"],
      )
    with t2:
      st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # Downloadable Report
    status_label = (
        "POTABLE (SAFE TO DRINK)" if is_potable else "NOT POTABLE (UNSAFE)"
    )
    report_lines = [
        "AQUAAI WATER POTABILITY REPORT",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "==================================================",
        f"RESULT: {status_label}",
        f"Potability Score: {safety_score}/100",
        f"Model Confidence: {confidence:.2f}%",
        "",
        "TESTED PARAMETERS:",
        f"- pH: {ph}",
        f"- Hardness: {hardness} mg/L",
        f"- Solids (TDS): {solids} ppm",
        f"- Chloramines: {chloramines} ppm",
        f"- Sulfate: {sulfate} mg/L",
        f"- Conductivity: {conductivity} uS/cm",
        f"- Organic Carbon: {organic_carbon} ppm",
        f"- Trihalomethanes: {trihalomethanes} ug/L",
        f"- Turbidity: {turbidity} NTU",
        "==================================================",
    ]
    report_text = "\n".join(report_lines)

    st.download_button(
        label="📥 Download Official Lab Report (.txt)",
        data=report_text,
        file_name="AquaAI_Water_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )

with mode_tab2:
  st.subheader("📂 Test Multiple Water Samples via CSV")
  st.write(
      "Upload a CSV file containing the 9 water quality columns to predict"
      " potability for all rows at once."
  )
  uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
  if uploaded_file is not None:
    try:
      df_batch = pd.read_csv(uploaded_file)
      required_cols = [
          "ph",
          "Hardness",
          "Solids",
          "Chloramines",
          "Sulfate",
          "Conductivity",
          "Organic_carbon",
          "Trihalomethanes",
          "Turbidity",
      ]
      if all(col in df_batch.columns for col in required_cols):
        X_batch = df_batch[required_cols].values.astype(float)
        X_scaled = preprocess_data(X_batch)
        preds = model.predict(X_scaled, verbose=0).flatten()

        df_batch["Potability_Prediction"] = [
            "✅ Potable" if p >= 0.5 else "❌ Not Potable" for p in preds
        ]
        df_batch["Confidence_%"] = [
            round((p if p >= 0.5 else 1 - p) * 100, 1) for p in preds
        ]
        st.success(f"Successfully analyzed {len(df_batch)} water samples!")
        st.dataframe(df_batch, use_container_width=True)
        st.download_button(
            label="📥 Download Batch Predictions (.csv)",
            data=df_batch.to_csv(index=False),
            file_name="Batch_Water_Predictions.csv",
            mime="text/csv",
        )
      else:
        st.error(f"CSV must contain these exact columns: {required_cols}")
    except Exception as e:
      st.error(f"Error reading file: {e}")
