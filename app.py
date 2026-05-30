import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("adaboost_classifier.pkl")
model_columns = joblib.load("model_columns.pkl")

# Page settings
st.set_page_config(
    page_title="AI Exam Predictor",
    page_icon="🧠",
    layout="centered"
)

# Top Banner
st.markdown("""
# 🧠 AI Student Exam Analyzer
### AdaBoost Classification Model
""")

st.markdown("---")

# Small Cards
c1, c2, c3 = st.columns(3)

c1.metric("Algorithm", "AdaBoost")
c2.metric("Model Type", "Classifier")
c3.metric("Dataset", "Students")

st.markdown("---")

# Student Details
st.subheader("📘 Student Academic Details")

math = st.number_input(
    "Math Score",
    min_value=0,
    max_value=100,
    value=60
)

reading = st.number_input(
    "Reading Score",
    min_value=0,
    max_value=100,
    value=70
)

writing = st.number_input(
    "Writing Score",
    min_value=0,
    max_value=100,
    value=65
)

attendance = st.slider(
    "Attendance Percentage",
    0,
    100,
    75
)

study_hours = st.slider(
    "Daily Study Hours",
    0,
    12,
    4
)

# Profile Inputs
st.subheader("👤 Student Background")

gender = st.selectbox(
    "Gender",
    ["male", "female"]
)

prep = st.radio(
    "Test Preparation",
    ["completed", "none"]
)

lunch = st.selectbox(
    "Lunch Type",
    ["standard", "free/reduced"]
)

# Input dictionary
input_data = {
    'math score': math,
    'reading score': reading,
    'writing score': writing,
    'gender_male': 1 if gender == 'male' else 0,
    'lunch_standard': 1 if lunch == 'standard' else 0,
    'test preparation course_none':
        1 if prep == 'none' else 0
}

# Dataframe
input_df = pd.DataFrame([input_data])

# Add missing columns
for col in model_columns:
    if col not in input_df.columns:
        input_df[col] = 0

input_df = input_df[model_columns]

st.markdown("---")

# Prediction
if st.button("🔍 Analyze Student Performance"):

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0]

    pass_prob = round(probability[1] * 100)

    # Circular Style Result
    st.subheader("🎯 Prediction Result")

    if prediction == 1:
        st.success("PASS Prediction ✅")
    else:
        st.error("FAIL Prediction ❌")

    # Confidence Meter
    st.subheader("📈 Confidence Meter")

    st.progress(pass_prob)

    st.write(f"Prediction Confidence: {pass_prob}%")

    # Score Analysis
    st.subheader("📊 Subject Comparison")

    fig, ax = plt.subplots()

    subjects = ['Math', 'Reading', 'Writing']
    scores = [math, reading, writing]

    ax.bar(subjects, scores)

    ax.set_ylim(0, 100)

    ax.set_title("Academic Score Analysis")

    st.pyplot(fig)

    # AI Evaluation
    st.subheader("🧠 AI Evaluation")

    avg_score = (math + reading + writing) / 3

    if avg_score > 80:
        st.success("Excellent Student Performance")

    elif avg_score > 50:
        st.info("Average Student Performance")

    else:
        st.warning("Needs Academic Improvement")

    # Study Recommendation
    st.subheader("📚 Study Recommendation")

    if study_hours < 2:
        st.warning("Increase study hours daily.")

    if attendance < 60:
        st.error("Low attendance detected.")

    if prep == "completed":
        st.success("Preparation course completed.")