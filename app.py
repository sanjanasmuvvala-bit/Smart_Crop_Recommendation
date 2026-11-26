from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Exact feature order expected by models/crop_recommendation_model.pkl
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
MODEL_PATH = Path(__file__).resolve().parent / "models" / "crop_recommendation_model.pkl"
EVALUATED_TEST_ACCURACY = "99.77%"

st.set_page_config(
    page_title="Smart Agriculture – Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_styles() -> None:
    """Apply a clean green-and-white agricultural dashboard theme."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F7FBF7;
            }
            .hero-banner {
                background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 55%, #43A047 100%);
                color: #FFFFFF;
                padding: 2rem 2.25rem;
                border-radius: 16px;
                margin-bottom: 1.5rem;
                box-shadow: 0 8px 24px rgba(27, 94, 32, 0.14);
            }
            .hero-badge {
                display: inline-block;
                background-color: rgba(255, 255, 255, 0.18);
                color: #FFFFFF;
                font-size: 0.82rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                padding: 0.3rem 0.75rem;
                border-radius: 999px;
                margin-bottom: 0.75rem;
                text-transform: uppercase;
            }
            .hero-title {
                font-size: 2.1rem;
                font-weight: 700;
                margin: 0 0 0.5rem 0;
                line-height: 1.2;
                color: #FFFFFF;
            }
            .hero-subtitle {
                font-size: 1.02rem;
                margin: 0;
                color: #E8F5E9;
                max-width: 780px;
                line-height: 1.55;
            }
            .section-card {
                background-color: #FFFFFF;
                border: 1px solid #D5E8D7;
                border-radius: 14px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1.25rem;
                box-shadow: 0 2px 10px rgba(27, 94, 32, 0.05);
            }
            .section-heading {
                color: #1B5E20;
                font-size: 1.15rem;
                font-weight: 700;
                margin: 0 0 0.45rem 0;
            }
            .section-subtext {
                color: #4A6650;
                font-size: 0.92rem;
                margin-bottom: 0;
            }
            .result-card {
                background: linear-gradient(180deg, #FFFFFF 0%, #F1F8F2 100%);
                border: 2px solid #2E7D32;
                border-radius: 16px;
                padding: 1.75rem 1.5rem;
                text-align: center;
                box-shadow: 0 8px 20px rgba(46, 125, 50, 0.12);
                margin-top: 0.5rem;
            }
            .result-label {
                font-size: 0.85rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: #2E7D32;
                margin-bottom: 0.35rem;
            }
            .result-crop {
                font-size: 2.35rem;
                font-weight: 800;
                color: #1B5E20;
                margin: 0.15rem 0 0.5rem 0;
            }
            .result-meta {
                font-size: 0.96rem;
                color: #35583C;
                margin: 0;
            }
            .info-pill {
                background-color: #EBF5EC;
                border: 1px solid #C8E6C9;
                border-radius: 10px;
                padding: 0.85rem 1rem;
                height: 100%;
            }
            .info-pill-title {
                color: #1B5E20;
                font-weight: 700;
                font-size: 0.95rem;
                margin-bottom: 0.3rem;
            }
            .info-pill-text {
                color: #35583C;
                font-size: 0.88rem;
                margin: 0;
                line-height: 1.45;
            }
            .footer-box {
                background-color: #FFFFFF;
                border-top: 3px solid #2E7D32;
                border-radius: 12px;
                padding: 1.15rem 1.5rem;
                margin-top: 1.5rem;
                color: #35583C;
                font-size: 0.9rem;
                border-left: 1px solid #D5E8D7;
                border-right: 1px solid #D5E8D7;
                border-bottom: 1px solid #D5E8D7;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(model_path: Path) -> Any:
    """Load the pre-trained crop recommendation model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Please ensure 'models/crop_recommendation_model.pkl' exists."
        )
    return joblib.load(model_path)


def validate_inputs(values: dict[str, float | None]) -> tuple[list[str], list[str]]:
    """Validate user inputs and return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    for col in FEATURE_COLUMNS:
        val = values.get(col)
        if val is None or not np.isfinite(val):
            errors.append(f"'{col}' must be a valid finite number.")

    if errors:
        return errors, warnings

    n = float(values["N"])  # type: ignore[arg-type]
    p = float(values["P"])  # type: ignore[arg-type]
    k = float(values["K"])  # type: ignore[arg-type]
    temperature = float(values["temperature"])  # type: ignore[arg-type]
    humidity = float(values["humidity"])  # type: ignore[arg-type]
    ph = float(values["ph"])  # type: ignore[arg-type]
    rainfall = float(values["rainfall"])  # type: ignore[arg-type]

    if n < 0 or n > 300:
        errors.append("Nitrogen (N) must be between 0 and 300 kg/ha.")
    if p < 0 or p > 300:
        errors.append("Phosphorus (P) must be between 0 and 300 kg/ha.")
    if k < 0 or k > 300:
        errors.append("Potassium (K) must be between 0 and 300 kg/ha.")
    if temperature < -10 or temperature > 60:
        errors.append("Temperature must be between -10 °C and 60 °C.")
    if humidity < 0 or humidity > 100:
        errors.append("Humidity must be between 0% and 100%.")
    if ph < 0 or ph > 14:
        errors.append("Soil pH must be on the standard 0.0 to 14.0 scale.")
    if rainfall < 0 or rainfall > 2000:
        errors.append("Rainfall must be between 0 and 2000 mm.")

    if not errors:
        if n == 0 and p == 0 and k == 0:
            warnings.append(
                "All three primary nutrients (N, P, K) are set to 0. "
                "Verify soil test values for a realistic recommendation."
            )
        if ph < 3.5 or ph > 9.5:
            warnings.append(
                "The entered Soil pH is unusually extreme (< 3.5 or > 9.5) for most agricultural soils."
            )

    return errors, warnings


def build_feature_dataframe(values: dict[str, float]) -> pd.DataFrame:
    """Create a single-row DataFrame with exact feature names and order."""
    ordered_row = {col: [float(values[col])] for col in FEATURE_COLUMNS}
    return pd.DataFrame(ordered_row, columns=FEATURE_COLUMNS)


def format_crop_name(crop_label: Any) -> str:
    """Format predicted class labels cleanly for display."""
    return str(crop_label).replace("_", " ").strip().title()


def main() -> None:
    inject_custom_styles()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">College Machine Learning Project</div>
            <h1 class="hero-title">🌱 Smart Agriculture – Crop Recommendation System</h1>
            <p class="hero-subtitle">
                Enter soil nutrient levels and local climate measurements to get a data-driven crop
                recommendation powered by a trained Random Forest classifier.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Unable to load the trained model: {exc}")
        st.stop()

    # Main input section
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">1. Soil &amp; Climate Input Parameters</div>
            <p class="section-subtext">
                Provide the 7 agricultural parameters below. Inputs are passed directly to the trained
                model using the exact feature order: <code>N, P, K, temperature, humidity, ph, rainfall</code>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### Soil Macronutrients (kg/ha)")
    col_n, col_p, col_k = st.columns(3)
    with col_n:
        nitrogen = st.number_input(
            "Nitrogen (N)",
            value=90.0,
            step=1.0,
            format="%.2f",
            help="Ratio of Nitrogen content in soil (kg/ha). Typical range: 0–140.",
        )
    with col_p:
        phosphorus = st.number_input(
            "Phosphorus (P)",
            value=42.0,
            step=1.0,
            format="%.2f",
            help="Ratio of Phosphorus content in soil (kg/ha). Typical range: 5–145.",
        )
    with col_k:
        potassium = st.number_input(
            "Potassium (K)",
            value=43.0,
            step=1.0,
            format="%.2f",
            help="Ratio of Potassium content in soil (kg/ha). Typical range: 5–205.",
        )

    st.markdown("##### Environmental & Soil Conditions")
    col_temp, col_hum, col_ph, col_rain = st.columns(4)
    with col_temp:
        temperature = st.number_input(
            "Temperature (°C)",
            value=20.88,
            step=0.5,
            format="%.2f",
            help="Ambient temperature in degrees Celsius (°C).",
        )
    with col_hum:
        humidity = st.number_input(
            "Humidity (%)",
            value=82.00,
            step=1.0,
            format="%.2f",
            help="Relative humidity percentage (0%–100%).",
        )
    with col_ph:
        ph = st.number_input(
            "Soil pH",
            value=6.50,
            step=0.1,
            format="%.2f",
            help="Soil pH level on the 0–14 scale.",
        )
    with col_rain:
        rainfall = st.number_input(
            "Rainfall (mm)",
            value=202.94,
            step=1.0,
            format="%.2f",
            help="Rainfall measurement in millimetres (mm).",
        )

    st.markdown("")
    btn_col_left, btn_col_center, btn_col_right = st.columns([1, 2, 1])
    with btn_col_center:
        recommend_clicked = st.button(
            "🌾 Recommend Crop",
            type="primary",
            width="stretch",
        )

    if recommend_clicked:
        raw_inputs: dict[str, float | None] = {
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall,
        }
        errors, warnings = validate_inputs(raw_inputs)

        if errors:
            for err in errors:
                st.error(err)
        else:
            for warn in warnings:
                st.warning(warn)

            validated_values = {col: float(raw_inputs[col]) for col in FEATURE_COLUMNS}  # type: ignore[arg-type]
            input_df = build_feature_dataframe(validated_values)

            try:
                prediction = model.predict(input_df)[0]
                predicted_crop = format_crop_name(prediction)

                top_confidence_text = ""
                proba_df: pd.DataFrame | None = None

                if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
                    probabilities = model.predict_proba(input_df)[0]
                    proba_df = pd.DataFrame(
                        {
                            "Crop": [format_crop_name(c) for c in model.classes_],
                            "Probability (%)": np.round(probabilities * 100.0, 2),
                        }
                    ).sort_values(by="Probability (%)", ascending=False, ignore_index=True)
                    top_prob = float(proba_df.iloc[0]["Probability (%)"])
                    top_confidence_text = f"Model Confidence: <strong>{top_prob:.2f}%</strong>"

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Recommended Crop</div>
                        <div class="result-crop">🌿 {predicted_crop}</div>
                        <p class="result-meta">{top_confidence_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if proba_df is not None:
                    st.markdown("")
                    prob_col_chart, prob_col_table = st.columns([1.35, 1])
                    top_candidates = proba_df.head(5)

                    with prob_col_chart:
                        st.markdown("##### Top 5 Crop Prediction Probabilities")
                        chart_df = top_candidates.set_index("Crop")[["Probability (%)"]]
                        st.bar_chart(chart_df, color="#2E7D32")

                    with prob_col_table:
                        st.markdown("##### Top Candidate Breakdown")
                        st.dataframe(
                            top_candidates,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "Probability (%)": st.column_config.ProgressColumn(
                                    "Probability (%)",
                                    format="%.2f%%",
                                    min_value=0.0,
                                    max_value=100.0,
                                )
                            },
                        )

                with st.expander("View Submitted Feature Vector"):
                    st.dataframe(input_df, width="stretch", hide_index=True)

            except Exception as exc:
                st.error(f"An error occurred while running the prediction: {exc}")

    st.divider()

    # How the system works & Model Performance
    col_how, col_perf = st.columns([1.15, 1])

    with col_how:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">2. How the System Works</div>
                <p class="section-subtext">
                    This application performs live inference using the pre-trained Random Forest model
                    saved from Google Colab without retraining inside the web app.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        step_cols = st.columns(3)
        with step_cols[0]:
            st.markdown(
                """
                <div class="info-pill">
                    <div class="info-pill-title">Step 1: Input</div>
                    <p class="info-pill-text">
                        Collects 7 soil and climate measurements (N, P, K, temperature, humidity, pH, rainfall).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with step_cols[1]:
            st.markdown(
                """
                <div class="info-pill">
                    <div class="info-pill-title">Step 2: Inference</div>
                    <p class="info-pill-text">
                        Validates inputs and passes them in exact feature order to the loaded Random Forest ensemble.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with step_cols[2]:
            st.markdown(
                """
                <div class="info-pill">
                    <div class="info-pill-title">Step 3: Output</div>
                    <p class="info-pill-text">
                        Displays the predicted crop from <code>predict()</code> and class probabilities from <code>predict_proba()</code>.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_perf:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">3. Model Performance &amp; Evaluation</div>
                <p class="section-subtext">
                    Three supervised classification algorithms were trained and evaluated in Google Colab:
                    <strong>K-Nearest Neighbors (KNN)</strong>, <strong>Random Forest</strong>, and <strong>Extra Trees</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Selected Model", "Random Forest")
        metric_col2.metric("Test Accuracy (Evaluation)", EVALUATED_TEST_ACCURACY)
        metric_col3.metric("Supported Crops", str(len(getattr(model, "classes_", []))))

        st.info(
            "Random Forest was the best-performing model among the three evaluated models "
            "(KNN, Random Forest, and Extra Trees), achieving **99.77%** test accuracy in project evaluation."
        )

    # Footer
    st.markdown(
        """
        <div class="footer-box">
            <strong>Educational Machine Learning Project:</strong> Smart Agriculture – Crop Recommendation System.
            <br />
            <em>Disclaimer:</em> Predictions are generated solely by a machine learning model trained on historical
            agricultural data for educational demonstration. They do not constitute guaranteed agricultural or
            agronomic advice; always consult local soil specialists and agricultural experts before making
            farming decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
