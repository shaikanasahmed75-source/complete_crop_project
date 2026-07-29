import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Crop Recommendation", page_icon="\U0001F33E", layout="centered")

bundle = joblib.load("crop_model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]
label_encoder = bundle["label_encoder"]
feature_names = bundle["feature_names"]
model_name = bundle["model_name"]

st.title("\U0001F33E Crop Recommendation System")
st.write(f"Predicting the best crop to grow using a **{model_name}** model trained on soil & climate data.")
st.divider()

st.subheader("Enter Soil Nutrients")
col1, col2, col3 = st.columns(3)
with col1:
    N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=90)
with col2:
    P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=42)
with col3:
    K = st.number_input("Potassium (K)", min_value=0, max_value=250, value=43)

st.subheader("Enter Climate Conditions")
col4, col5 = st.columns(2)
with col4:
    temperature = st.number_input("Temperature (\u00b0C)", min_value=0.0, max_value=55.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)
with col5:
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

st.divider()

if st.button("Predict Best Crop"):
    input_df = pd.DataFrame([{
        "N": N, "P": P, "K": K,
        "temperature": temperature, "humidity": humidity,
        "ph": ph, "rainfall": rainfall,
    }])[feature_names]

    input_scaled = scaler.transform(input_df)
    pred_encoded = model.predict(input_scaled)[0]
    pred_crop = label_encoder.inverse_transform([pred_encoded])[0]

    st.success(f"Recommended Crop: **{pred_crop.upper()}**")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_scaled)[0]
        proba_df = pd.DataFrame({
            "Crop": label_encoder.classes_,
            "Probability": proba
        }).sort_values("Probability", ascending=False).head(5)
        st.subheader("Top 5 Likely Crops")
        st.bar_chart(proba_df.set_index("Crop"))

st.divider()
st.caption("Model trained with scikit-learn — Random Forest / KNN / Decision Tree comparison. See the accompanying notebook for full EDA and model comparison.")
