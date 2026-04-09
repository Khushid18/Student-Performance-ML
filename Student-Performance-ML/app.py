import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Student Performance ML", layout="wide")

st.title("🎓 Student Performance Prediction System")

# Sidebar inputs
st.sidebar.header("📥 Enter Student Details")

study_hours = st.sidebar.slider("Study Hours", 0, 10)
attendance = st.sidebar.slider("Attendance (%)", 0, 100)
previous_score = st.sidebar.slider("Previous Score", 0, 100)
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 10)
internet_usage = st.sidebar.slider("Internet Usage (hrs/day)", 0, 10)
assignments = st.sidebar.slider("Assignments Completed", 0, 10)

# Simple logic (can connect ML later)
if st.sidebar.button("Predict"):
    score = (study_hours*2 + attendance*0.3 + previous_score*0.5 + assignments*2 - internet_usage)

    if score > 50:
        result = "✅ PASS"
        st.success(result)
    else:
        result = "❌ FAIL"
        st.error(result)

# Load dataset
df = pd.read_csv("student_data.csv")

st.subheader("📊 Data Visualization")

col1, col2 = st.columns(2)

# Histogram
with col1:
    st.write("### Score Distribution")
    fig1, ax1 = plt.subplots()
    df['previous_score'].hist(ax=ax1)
    st.pyplot(fig1)

# Attendance vs Result
with col2:
    st.write("### Attendance vs Result")
    fig2, ax2 = plt.subplots()
    sns.barplot(x='result', y='attendance', data=df, ax=ax2)
    st.pyplot(fig2)

# Heatmap
st.write("### 🔥 Correlation Heatmap")
fig3, ax3 = plt.subplots()
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax3)
st.pyplot(fig3)