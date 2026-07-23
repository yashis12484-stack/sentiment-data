import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vect.pkl")

# Title
st.title("Sentiment Analysis App")
st.write("Enter any sentence below.")

# Input
text = st.text_area("Enter Text")

# Prediction
if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        text_vector = vectorizer.transform([text])
        prediction = model.predict(text_vector)

        if prediction[0] == "Positive":
            st.success("Positive 😊")
        elif prediction[0] == "Negative":
            st.error("Negative 😞")
        else:
            st.info("Neutral 😐")