import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")

st.set_page_config(page_title="Academic Success Predictor", page_icon="🎓", layout="wide")


# ── KagglePro: Competition Banner
st.html(
    """<div style="background:linear-gradient(90deg,#0f3460,#16213e);border-left:4px solid #4fc3f7;color:#e0e0e0;padding:0.4rem 1rem;border-radius:4px;margin-bottom:0.6rem;font-size:0.85rem;">
    🏆 <a href="https://www.kaggle.com/competitions/playground-series-s4e6" target="_blank" style="color:#4fc3f7;text-decoration:none;">Classification with an Academic Success Dataset</a>
    &nbsp;|&nbsp; 📊 Multi-Class Classification
    &nbsp;|&nbsp; Metric: <b>Accuracy</b>
    </div>"""
)

st.title("Academic Success Predictor")
# ── KagglePro: About Expander
with st.expander("ℹ️ About this Competition"):
    st.markdown(
        """
        **Competition:** [Classification with an Academic Success Dataset](https://www.kaggle.com/competitions/playground-series-s4e6)  \n
        **Type:** Multi-Class Classification &nbsp;|&nbsp; **Metric:** Accuracy  \n
        Öğrencilerin mezun, terk veya kayıtlı kalacağını çoklu sınıflandırma ile tahmin ediyoruz.
        > *Submission bu uygulama üzerinden değil; `outputs/` klasöründeki CSV dosyasıyla yapılmaktadır.*
        """
    )

st.markdown("Predict whether a student will **Dropout**, remain **Enrolled**, or **Graduate**.")

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

artifact = load_model()

if artifact is None:
    st.error(f"Model not found at `{MODEL_PATH}`. Please run the notebook first.")
    st.stop()

pipeline      = artifact['pipeline']
le            = artifact['label_encoder']
feature_cols  = artifact['feature_cols']
cat_cols      = artifact['cat_cols']
num_cols      = artifact['num_cols']
approved_1st  = artifact.get('approved_1st', None)
approved_2nd  = artifact.get('approved_2nd', None)
enrolled_1st  = artifact.get('enrolled_1st', None)
enrolled_2nd  = artifact.get('enrolled_2nd', None)

st.sidebar.header("Student Information")

# Key inputs the user can provide
marital_status   = st.sidebar.selectbox("Marital Status", [1, 2, 3, 4, 5, 6],
                                         format_func=lambda x: {1:'Single',2:'Married',3:'Widower',4:'Divorced',5:'Facto union',6:'Legally separated'}[x])
application_mode = st.sidebar.selectbox("Application Mode", list(range(1, 20)), index=0)
course           = st.sidebar.selectbox("Course Code", [33, 171, 8014, 9003, 9070, 9085, 9119, 9130, 9147, 9238, 9254, 9500, 9556, 9670, 9773, 9853, 9991], index=0)
daytime_evening  = st.sidebar.selectbox("Attendance", [1, 0], format_func=lambda x: "Daytime" if x == 1 else "Evening")
prev_qualification = st.sidebar.slider("Previous Qualification Grade", 0, 200, 130)
admission_grade  = st.sidebar.slider("Admission Grade", 0, 200, 130)
age_enrollment   = st.sidebar.slider("Age at Enrollment", 17, 70, 22)
displaced        = st.sidebar.selectbox("Displaced", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
tuition_up_to_date = st.sidebar.selectbox("Tuition Up to Date", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
scholarship      = st.sidebar.selectbox("Scholarship Holder", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")

st.sidebar.markdown("---")
st.sidebar.subheader("Semester Performance")
sem1_enrolled  = st.sidebar.slider("1st Sem Units Enrolled", 0, 26, 6)
sem1_approved  = st.sidebar.slider("1st Sem Units Approved", 0, 26, 5)
sem1_grade     = st.sidebar.slider("1st Sem Grade", 0.0, 20.0, 13.0, step=0.1)
sem2_enrolled  = st.sidebar.slider("2nd Sem Units Enrolled", 0, 26, 6)
sem2_approved  = st.sidebar.slider("2nd Sem Units Approved", 0, 26, 5)
sem2_grade     = st.sidebar.slider("2nd Sem Grade", 0.0, 20.0, 13.0, step=0.1)

if st.button("Predict Academic Outcome", type="primary"):
    # Build engineered features
    total_approved1 = sem1_approved
    total_approved2 = sem2_approved
    total_approved  = total_approved1 + total_approved2
    approval_rate1  = sem1_approved / (sem1_enrolled + 1)
    approval_rate2  = sem2_approved / (sem2_enrolled + 1)
    delta_approval  = approval_rate2 - approval_rate1

    # Build a row with all expected feature columns
    # Use 0/default for columns not in sidebar
    row = {c: 0 for c in feature_cols}

    # Fill known values by looking up column names (flexible matching)
    def set_by_keyword(row, keywords, value):
        for col in feature_cols:
            col_lower = col.lower()
            if all(kw.lower() in col_lower for kw in keywords):
                row[col] = value
                return

    set_by_keyword(row, ['marital'], marital_status)
    set_by_keyword(row, ['application', 'mode'], application_mode)
    set_by_keyword(row, ['course'], course)
    set_by_keyword(row, ['daytime'], daytime_evening)
    set_by_keyword(row, ['previous', 'qualification', 'grade'], prev_qualification)
    set_by_keyword(row, ['admission', 'grade'], admission_grade)
    set_by_keyword(row, ['age'], age_enrollment)
    set_by_keyword(row, ['displaced'], displaced)
    set_by_keyword(row, ['tuition'], tuition_up_to_date)
    set_by_keyword(row, ['scholarship'], scholarship)
    set_by_keyword(row, ['1st', 'enrolled'], sem1_enrolled)
    set_by_keyword(row, ['1st', 'approved'], sem1_approved)
    set_by_keyword(row, ['1st', 'grade'], sem1_grade)
    set_by_keyword(row, ['2nd', 'enrolled'], sem2_enrolled)
    set_by_keyword(row, ['2nd', 'approved'], sem2_approved)
    set_by_keyword(row, ['2nd', 'grade'], sem2_grade)

    # Engineered features
    row['TotalApproved1'] = total_approved1
    row['TotalApproved2'] = total_approved2
    row['TotalApproved']  = total_approved
    row['ApprovalRate1']  = approval_rate1
    row['ApprovalRate2']  = approval_rate2
    row['DeltaApproval']  = delta_approval

    # Convert cat cols to str
    for c in cat_cols:
        if c in row:
            row[c] = str(row[c])

    input_df = pd.DataFrame([row])[feature_cols]

    pred_enc  = pipeline.predict(input_df)[0]
    pred_str  = le.inverse_transform([pred_enc])[0]
    pred_prob = pipeline.predict_proba(input_df)[0]

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if pred_str == 'Graduate':
            st.success(f"Predicted Outcome: **{pred_str}**")
        elif pred_str == 'Enrolled':
            st.warning(f"Predicted Outcome: **{pred_str}**")
        else:
            st.error(f"Predicted Outcome: **{pred_str}**")

    with col2:
        prob_df = pd.DataFrame({
            'Class': le.classes_,
            'Probability': [f"{p:.1%}" for p in pred_prob]
        })
        st.table(prob_df)

    st.markdown("---")
    st.subheader("Academic Trajectory")
    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("1st Sem Approval Rate", f"{approval_rate1:.2f}")
    with col4:
        st.metric("2nd Sem Approval Rate", f"{approval_rate2:.2f}")
    with col5:
        direction = "Improving" if delta_approval > 0 else ("Declining" if delta_approval < 0 else "Stable")
        st.metric("Trajectory (Delta)", f"{delta_approval:+.2f}", direction)
    st.metric("Total Units Approved", total_approved)

st.markdown("---")
st.markdown("**Model**: Best of LogReg / XGBoost / LightGBM | **Metric**: Accuracy | **Target**: Dropout / Enrolled / Graduate")

# ── KagglePro: Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.75rem;padding:0.3rem;'>"
    "📁 <code>09_AcademicSuccess_CLS</code> &nbsp;|&nbsp; "
    "<a href='https://www.kaggle.com/competitions/playground-series-s4e6' target='_blank' style='color:#4fc3f7;'>"
    "Kaggle Competition</a> &nbsp;|&nbsp; "
    "Metric: Accuracy"
    "</div>",
    unsafe_allow_html=True,
)
