import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="👔", layout="centered")

st.title("👔 Employee Attrition Prediction")
st.markdown("### Quickly predict if an employee is likely to leave or stay.")

# Load model and preprocessing files
@st.cache_resource
def load_all():
    model = joblib.load('attrition_model.pkl')
    scaler = joblib.load('scaler.pkl')
    label_encoders = joblib.load('label_encoders.pkl')
    features = joblib.load('feature_names.pkl')
    return model, scaler, label_encoders, features

model, scaler, label_encoders, feature_names = load_all()

st.markdown("---")
st.subheader("🧾 Employee Information")

# Simplified Input Section
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    job_level = st.slider("Job Level", 1, 5, 2)
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    jobrole = st.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician", 
        "Manager", "Human Resources"
    ])
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000)


with col2:
    overtime = st.selectbox("OverTime", ["No", "Yes"])
    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
                                    format_func=lambda x: {1:"Low",2:"Medium",3:"High",4:"Very High"}[x])
    env_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4],
                                    format_func=lambda x: {1:"Low",2:"Medium",3:"High",4:"Very High"}[x])
    work_life = st.selectbox("Work-Life Balance", [1,2,3,4],
                             format_func=lambda x: {1:"Bad",2:"Good",3:"Better",4:"Best"}[x])
    years_at_company = st.slider("Years at Company", 0, 40, 5)
    total_working_years = st.slider("Total Working Years", 0, 40, 10)
    distance = st.slider("Distance From Home (km)", 1, 30, 10)

# Create DataFrame for prediction
user_data = {
    "Age": age,
    "Gender": gender,
    "Department": department,
    "JobRole": jobrole,
    "MonthlyIncome": monthly_income,
    "OverTime": overtime,
    "JobSatisfaction": job_satisfaction,
    "EnvironmentSatisfaction": env_satisfaction,
    "WorkLifeBalance": work_life,
    "YearsAtCompany": years_at_company,
    "DistanceFromHome": distance,
    "MaritalStatus": marital_status,
    "JobLevel": job_level,
    "TotalWorkingYears": total_working_years
}


# Convert to DataFrame
input_df = pd.DataFrame([user_data])

# Encode categorical variables
for col in input_df.select_dtypes(include=['object']).columns:
    if col in label_encoders:
        input_df[col] = label_encoders[col].transform(input_df[col])

# Add missing columns (for compatibility)
for feature in feature_names:
    if feature not in input_df.columns:
        input_df[feature] = 0

input_df = input_df[feature_names]

# Predict button
if st.button("🔮 Predict Attrition"):
    scaled = scaler.transform(input_df)
    prediction = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0][1]

    st.markdown("---")
    if prediction == 1:
        st.error(f"⚠️ High Risk of Leaving ({proba*100:.1f}%)")
    else:
        st.success(f"✅ Likely to Stay ({(1-proba)*100:.1f}%)")

st.markdown("---")
st.caption("Trained on HR dataset with  Random Forest Model (~87% accuracy)")
