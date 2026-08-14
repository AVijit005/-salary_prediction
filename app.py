# ABC Technologies - Salary Prediction Web Dashboard
# Streamlit Interactive Web Application (Part E)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page setup
st.set_page_config(
    page_title="ABC Technologies - Salary Predictor",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App UI styling
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.05rem; color: #4B5563; margin-bottom: 1.8rem; }
    .metric-card { background-color: #F3F4F6; border-radius: 10px; padding: 18px; border-left: 5px solid #2563EB; }
    .result-salary { font-size: 2.1rem; font-weight: 800; color: #059669; }
    .badge-fresher { background-color: #D1FAE5; color: #065F46; padding: 5px 12px; border-radius: 16px; font-weight: 600; }
    .badge-junior  { background-color: #DBEAFE; color: #1E40AF; padding: 5px 12px; border-radius: 16px; font-weight: 600; }
    .badge-mid     { background-color: #EDE9FE; color: #5B21B6; padding: 5px 12px; border-radius: 16px; font-weight: 600; }
    .badge-senior  { background-color: #FFEDD5; color: #9A3412; padding: 5px 12px; border-radius: 16px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# Title headers
st.markdown('<div class="main-header">🏢 ABC Technologies – Salary Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Automated HR Candidate Salary Estimator powered by Machine Learning</div>', unsafe_allow_html=True)

# Load model weights and encoders with RAM caching
@st.cache_resource
def load_ml_assets():
    model_path = "best_model.pkl"
    encoder_path = "encoders.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        return None, None
        
    model = joblib.load(model_path)
    encoders = joblib.load(encoder_path)
    return model, encoders

model, encoders = load_ml_assets()

if model is None or encoders is None:
    st.error("⚠️ Model or Encoder files missing! Please run 'python train_model.py' first to train and export the model.")
    st.stop()

# Extract categorical values from fitted encoders
job_titles = list(encoders["job_title"].classes_)
education_levels = list(encoders["education_level"].classes_)
genders = list(encoders["gender"].classes_)
industries = list(encoders["industry"].classes_)
company_sizes = list(encoders["company_size"].classes_)
locations = list(encoders["location"].classes_)
remote_options = list(encoders["remote_work"].classes_)

# Sidebar Candidate Inputs (Part E Requirements)
st.sidebar.header("📋 Candidate Profile Inputs")

st.sidebar.subheader("1. Demographics & Education")
age = st.sidebar.slider("Age", min_value=22, max_value=60, value=28)
gender = st.sidebar.selectbox("Gender", options=genders)
education_level = st.sidebar.selectbox("Education Level", options=education_levels, index=education_levels.index("Bachelor") if "Bachelor" in education_levels else 0)

st.sidebar.subheader("2. Professional Background")
experience_years = st.sidebar.slider("Years of Experience", min_value=0, max_value=25, value=5)
job_title = st.sidebar.selectbox("Job Title / Role", options=job_titles)
skills_count = st.sidebar.slider("Number of Verified Skills", min_value=1, max_value=20, value=8)
certifications = st.sidebar.slider("Certifications Count", min_value=0, max_value=5, value=2)

st.sidebar.subheader("3. Company Context")
industry = st.sidebar.selectbox("Industry", options=industries)
company_size = st.sidebar.selectbox("Company Size", options=company_sizes)
location = st.sidebar.selectbox("Target Location", options=locations)
remote_work = st.sidebar.selectbox("Remote Work Option", options=remote_options)

# Layout columns
col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown("### 🔍 Candidate Profile Summary")
    
    profile_df = pd.DataFrame({
        "Attribute": ["Job Title", "Experience", "Age", "Gender", "Education Level", "Skills Count", "Certifications", "Location"],
        "Details": [
            job_title,
            f"{experience_years} Years",
            f"{age} Years Old",
            gender,
            education_level,
            f"{skills_count} Skills",
            f"{certifications} Certs",
            location
        ]
    })
    st.table(profile_df)

with col2:
    st.markdown("### 📊 Salary Prediction & HR Decision")
    
    predict_btn = st.button("🚀 Estimate Salary Package", type="primary", use_container_width=True)
    
    if predict_btn:
        # Build feature vector
        input_data = pd.DataFrame([{
            "job_title": job_title,
            "experience_years": experience_years,
            "education_level": education_level,
            "skills_count": skills_count,
            "industry": industry,
            "company_size": company_size,
            "location": location,
            "remote_work": remote_work,
            "certifications": certifications,
            "age": age,
            "gender": gender
        }])
        
        # Transform categories to numbers
        encoded_input = input_data.copy()
        for col, le in encoders.items():
            if col in encoded_input.columns:
                encoded_input[col] = le.transform(encoded_input[col])
                
        # Predict salary value
        predicted_val = model.predict(encoded_input)[0]
        
        # Categorize experience tier
        if experience_years <= 2:
            exp_category = "Fresher / Entry Level"
            badge_class = "badge-fresher"
        elif 3 <= experience_years <= 5:
            exp_category = "Junior Professional"
            badge_class = "badge-junior"
        elif 6 <= experience_years <= 10:
            exp_category = "Mid-Level Professional"
            badge_class = "badge-mid"
        else:
            exp_category = "Senior / Executive Lead"
            badge_class = "badge-senior"
            
        # HR decision logic
        if predicted_val < 105000:
            hr_rec = "🟢 **Standard Entry Package**: Recommended salary is within entry tier band. Proceed with standard offer."
        elif 105000 <= predicted_val < 165000:
            hr_rec = "🔵 **Competitive Market Package**: Compensation aligns with market median for experienced candidates."
        else:
            hr_rec = "🟧 **High-Tier Package**: Premium compensation tier. Requires approval from Senior HR Directorate."
            
        # Render outputs
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.95rem; color: #4B5563; font-weight: 600;">ESTIMATED ANNUAL SALARY</div>
            <div class="result-salary">{predicted_val:,.2f}</div>
            <div style="margin-top: 10px; margin-bottom: 15px;">
                <span class="label">Experience Level: </span>
                <span class="{badge_class}">{exp_category}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### 📝 HR Recommendation Notice")
        st.info(hr_rec)
    else:
        st.info("👈 Adjust candidate parameters on the sidebar and click **'Estimate Salary Package'** to view AI-generated predictions.")

st.markdown("---")
st.caption("ABC Technologies © 2026 | Machine Learning Engineer Assessment Project")
