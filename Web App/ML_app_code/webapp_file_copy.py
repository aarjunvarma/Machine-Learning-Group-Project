import pandas as pd
import streamlit as st
from predict import load_model, predict

st.set_page_config(page_title="Mental Illness Prediction App", layout="centered")

st.title("Mental Illness Prediction App")
st.write(
    "Upload survey rows as a semicolon-separated CSV file. A random forest predicts the "
    "\"Mental Illness\" answer without using any diagnosis column."
)
st.caption("A school project. It is not a medical tool and must not be used to assess a person.")

uploaded_file = st.sidebar.file_uploader("Upload your input CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to start.")
else:
    try:
        data = pd.read_csv(uploaded_file, sep=";", dtype=str)
        prediction = predict(st.cache_resource(load_model)(), data)
    except ValueError as error:
        st.error(str(error))
    else:
        st.subheader("Predictions")
        st.dataframe(prediction.to_frame())
