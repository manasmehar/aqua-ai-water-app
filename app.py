from datetime import datetime
import pickle
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

# Page Configuration
st.set_page_config(
    page_title="AquaAI - Water Quality Predictor",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS: Modern Ocean Theme + Hide GitHub, Fork, Menu & Footer
st.markdown(
    """
    <style>
    /* Hide GitHub icon, Fork button, and Toolbar actions on Web & Mobile */
    [data-testid="stToolbarActions"] {
        display: none !important;
    }
    .stAppDeployButton {
        display: none !important;
    }
    #MainMenu {
        visibility: hidden !important;
    }
    footer {
        visibility: hidden !important;
    }
    [data-testid="stStatusWidget"] {
        display: none !important;
    }

    /* Main Banner Styling */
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
        font-size: 2.1rem;
    }
    .main-banner p {
        color: #f0f8ff;
        font-size: 1.05rem;
        margin-top: 8px;
    }

    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: rgba(0, 180, 216, 0.08);
        border: 1px solid rgba(0, 180, 216, 0.25);
        padding: 15px;
        border-radius: 12px;
    }

    /* Button Styling */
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


# Version-safe preprocessing function
def preprocess_data(X):
    X_clean = np.array(X, dtype=float, copy=True)
    if hasattr(imputer, "statistics_"):
        nan_mask = np.isnan(X_clean)
        if nan_mask.any():
            X_clean[nan_mask] = np.take(
                imputer.statistics_, np.where(nan_mask)[1]
            )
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
    st.markdown("### 📱 About AquaAI")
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

# Mode Selection Tabs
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

        r1, r2 = st.columns([1.4, 1])
        with r1:
            if is_potable:
                st.success("### ✅ POTABLE (Safe for Drinking)")
                st.write(
                    "The AI model confirms this water sample aligns with safe"
                    " drinking water standards."
                )
            else:
                st.error("### ❌ NOT POTABLE (Unsafe to Drink)")
                st.write(
                    "Warning: This water sample is predicted unsafe. Filtration"
                    " or purification is required."
                )

            m1, m2 = st.columns(2)
            m1.metric("AI Confidence", f"{confidence:.1f}%")
            m2.metric("Potability Score", f"{safety_score} / 100")

        with r2:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=safety_score,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Potability Index", "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0077b6" if is_potable else "#e63946"},
                        "steps": [
                            {"range": [0, 50], "color": "rgba(230, 57, 70, 0.2)"},
                            {"range": [50, 100], "color": "rgba(42, 157, 143, 0.2)"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": 50,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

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

        # Comparison Table & Visual Charts
        comparison_df = pd.DataFrame({
            "Parameter": [
                "pH",
                "Hardness",
                "Solids (TDS)",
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
                solids,
                chloramines,
                sulfate,
                conductivity,
                organic_carbon,
                trihalomethanes,
                turbidity,
            ],
            "Dataset Avg": [
                7.08,
                196.37,
                20927.83,
                7.12,
                333.78,
                426.21,
                14.28,
                66.40,
                3.97,
            ],
            "WHO Guideline": [
                "6.5 - 8.5",
                "< 200 mg/L",
                "< 1000 ppm",
                "< 4.0 ppm",
                "< 250 mg/L",
                "< 400 μS/cm",
                "< 4.0 ppm",
                "< 80 μg/L",
                "< 5.0 NTU",
            ],
        })

        comparison_df["Sample (% of Avg)"] = (
            comparison_df["Your Sample"] / comparison_df["Dataset Avg"]
        ) * 100

        t1, t2, t3 = st.tabs([
            "📊 Normalized Comparison Chart",
            "🕸️ Radar Profile",
            "📋 Full Comparison Table",
        ])

        with t1:
            fig_bar = px.bar(
                comparison_df,
                x="Parameter",
                y="Sample (% of Avg)",
                color="Sample (% of Avg)",
                color_continuous_scale=["#00b4d8", "#0077b6", "#e63946"],
                text=comparison_df["Your Sample"].round(2),
                title="Your Sample Relative to Dataset Average (100% = Dataset Mean)",
            )
            fig_bar.add_hline(
                y=100,
                line_dash="dash",
                line_color="green",
                annotation_text="Dataset Average (100%)",
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        with t2:
            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=comparison_df["Sample (% of Avg)"],
                    theta=comparison_df["Parameter"],
                    fill="toself",
                    name="Your Sample (%)",
                    line_color="#0077b6",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=[100] * len(comparison_df),
                    theta=comparison_df["Parameter"],
                    fill="toself",
                    name="Dataset Baseline (100%)",
                    line_color="#90e0ef",
                )
            )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True)),
                showlegend=True,
                height=420,
                title="Water Quality Fingerprint vs. Standard Baseline",
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with t3:
            st.dataframe(
                comparison_df.drop(columns=["Sample (% of Avg)"]),
                use_container_width=True,
                hide_index=True,
            )

        # Downloadable Report
        status_label = (
            "POTABLE (SAFE TO DRINK)"
            if is_potable
            else "NOT POTABLE (UNSAFE)"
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

                summary_counts = (
                    df_batch["Potability_Prediction"].value_counts().reset_index()
                )
                summary_counts.columns = ["Status", "Count"]
                fig_pie = px.pie(
                    summary_counts,
                    values="Count",
                    names="Status",
                    color="Status",
                    color_discrete_map={
                        "✅ Potable": "#2a9d8f",
                        "❌ Not Potable": "#e63946",
                    },
                    title="Batch Analysis Summary",
                )
                fig_pie.update_layout(height=320)
                st.plotly_chart(fig_pie, use_container_width=True)

                st.dataframe(df_batch, use_container_width=True)
                st.download_button(
                    label="📥 Download Batch Predictions (.csv)",
                    data=df_batch.to_csv(index=False),
                    file_name="Batch_Water_Predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.error(f"CSV must contain these exact columns: {required_cols}")
        except Exception as e:
            st.error(f"Error reading file: {e}")

