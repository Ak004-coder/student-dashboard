import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# ----------------------
# Page Config
# ----------------------
st.set_page_config(page_title="Student Dashboard", layout="wide", page_icon="📊")

# ----------------------
# Custom Styling (Improved UI)
# ----------------------
st.markdown("""
<style>
body {background-color: #f1f5f9;}
h1, h2, h3 {color: #0f172a;}
.stMetric {background-color: white; padding: 15px; border-radius: 10px; box-shadow: 0px 3px 8px rgba(0,0,0,0.1);} 
</style>
""", unsafe_allow_html=True)

# ----------------------
# Load Data
# ----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("preprocessed_student_data.csv")
    df = df.drop_duplicates()
    return df


df = load_data()

# ----------------------
# Sidebar Filters (FIXED)
# ----------------------
st.sidebar.header("🔎 Filters")

filtered_df = df.copy()

# Gender filter
if 'sex' in df.columns:
    gender = st.sidebar.multiselect("Select Gender", options=df['sex'].unique(), default=df['sex'].unique())
    if gender:
        filtered_df = filtered_df[filtered_df['sex'].isin(gender)]

# Study time filter
if 'studytime' in df.columns:
    study = st.sidebar.multiselect("Study Time", options=sorted(df['studytime'].unique()), default=sorted(df['studytime'].unique()))
    if study:
        filtered_df = filtered_df[filtered_df['studytime'].isin(study)]

# Absences filter (NEW)
if 'absences' in df.columns:
    min_abs, max_abs = st.sidebar.slider("Absences Range", int(df['absences'].min()), int(df['absences'].max()), (int(df['absences'].min()), int(df['absences'].max())))
    filtered_df = filtered_df[(filtered_df['absences'] >= min_abs) & (filtered_df['absences'] <= max_abs)]

# ----------------------
# Title
# ----------------------
st.title("📊 Student Performance Dashboard")
st.caption("Interactive dashboard for analyzing and predicting student performance")

# Show active filters
st.subheader("Active Filters Applied")
st.write(f"Students after filtering: {len(filtered_df)}")

# ----------------------
# Tabs
# ----------------------
tab1, tab2, tab3 = st.tabs(["📈 Overview", "📊 Analysis", "🤖 Prediction"])

# ----------------------
# TAB 1: Overview
# ----------------------
with tab1:
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(filtered_df))
    col2.metric("Avg G1", round(filtered_df['G1'].mean(), 2))
    col3.metric("Avg G2", round(filtered_df['G2'].mean(), 2))
    col4.metric("Avg G3", round(filtered_df['G3'].mean(), 2))

    st.markdown("---")
    st.dataframe(filtered_df, use_container_width=True)

# ----------------------
# TAB 2: Analysis
# ----------------------
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots()
        ax1.scatter(filtered_df['G1'], filtered_df['G3'])
        ax1.set_title("G1 vs G3")
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots()
        ax2.scatter(filtered_df['G2'], filtered_df['G3'])
        ax2.set_title("G2 vs G3")
        st.pyplot(fig2)

    st.markdown("---")

    col3, col4 = st.columns(2)

    if 'studytime' in filtered_df.columns:
        with col3:
            fig3, ax3 = plt.subplots()
            ax3.scatter(filtered_df['studytime'], filtered_df['G3'])
            ax3.set_title("Study Time vs G3")
            st.pyplot(fig3)

    if 'absences' in filtered_df.columns:
        with col4:
            fig4, ax4 = plt.subplots()
            ax4.scatter(filtered_df['absences'], filtered_df['G3'])
            ax4.set_title("Absences vs G3")
            st.pyplot(fig4)

# ----------------------
# TAB 3: Prediction
# ----------------------
with tab3:
    st.subheader("Predict Final Grade")

    if len(filtered_df) > 0:
        model = LinearRegression()
        model.fit(filtered_df[['G1', 'G2']], filtered_df['G3'])

        col1, col2 = st.columns(2)
        g1 = col1.slider("G1", 0, 20, 10)
        g2 = col2.slider("G2", 0, 20, 10)

        if st.button("Predict"):
            result = model.predict([[g1, g2]])
            st.success(f"Predicted G3: {result[0]:.2f}")
    else:
        st.warning("No data available after applying filters")

# ----------------------
# Footer
# ----------------------
st.markdown("---")
st.caption("ML-based Student Performance Analysis System")

