import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Telecom Pro Dashboard", layout="wide")

# -------------------------
# THEME TOGGLE
# -------------------------
theme = st.sidebar.radio("Theme", ["Light", "Dark"])

if theme == "Dark":
    st.markdown(
        """
        <style>
        body {background-color: #0E1117; color: white;}
        </style>
        """,
        unsafe_allow_html=True
    )

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    return pd.read_excel("C:\\Users\\Dell\\OneDrive\\Desktop\\project\\telcom_data (2).xlsx")

df = load_data()

df = df.fillna(df.mean(numeric_only=True))

# -------------------------
# SIDEBAR FILTERS
# -------------------------
st.sidebar.title("🎛️ Filters")

if 'Handset Type' in df.columns:
    handset = st.sidebar.multiselect(
        "Select Handset",
        df['Handset Type'].dropna().unique()
    )
    if handset:
        df = df[df['Handset Type'].isin(handset)]

# -------------------------
# NAVIGATION
# -------------------------
page = st.sidebar.radio("📂 Pages", ["Overview", "Engagement", "Experience", "Prediction"])

# =========================
# OVERVIEW
# =========================
if page == "Overview":
    st.title("📊 Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Users", df['MSISDN/Number'].nunique())
    col2.metric("Download", int(df['Total DL (Bytes)'].sum()))
    col3.metric("Upload", int(df['Total UL (Bytes)'].sum()))

    st.subheader("Top Handsets")

    top_handsets = df['Handset Type'].value_counts().head(10)

    fig, ax = plt.subplots()
    ax.bar(top_handsets.index, top_handsets.values)
    plt.xticks(rotation=90)
    st.pyplot(fig)

# =========================
# ENGAGEMENT
# =========================
elif page == "Engagement":
    st.title("🤖 Engagement Analysis")

    user_df = df.groupby('MSISDN/Number').agg({
        'Dur. (ms)': 'sum',
        'Total DL (Bytes)': 'sum',
        'Total UL (Bytes)': 'sum'
    }).reset_index()

    user_df['Sessions'] = df.groupby('MSISDN/Number').size().values

    features = user_df[['Sessions', 'Dur. (ms)', 'Total DL (Bytes)']]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=3, random_state=42)
    user_df['Cluster'] = kmeans.fit_predict(scaled)

    st.bar_chart(user_df['Cluster'].value_counts())

    # PCA
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled)

    fig, ax = plt.subplots()
    ax.scatter(pca_data[:,0], pca_data[:,1], c=user_df['Cluster'])
    st.pyplot(fig)

# =========================
# EXPERIENCE
# =========================
elif page == "Experience":
    st.title("📡 Experience Analysis")

    apps = [
        'Social Media DL (Bytes)', 'Google DL (Bytes)',
        'Email DL (Bytes)', 'YouTube DL (Bytes)',
        'Netflix DL (Bytes)', 'Gaming DL (Bytes)', 'Other DL (Bytes)'
    ]

    apps = [col for col in apps if col in df.columns]

    if apps:
        app_usage = df[apps].sum().sort_values(ascending=False)

        st.bar_chart(app_usage)

        fig, ax = plt.subplots()
        ax.pie(app_usage.values, labels=app_usage.index, autopct='%1.1f%%')
        st.pyplot(fig)

        st.success(f"Top App: {app_usage.index[0]}")

# =========================
# PREDICTION (REAL MODEL)
# =========================
elif page == "Prediction":
    st.title("🔮 Satisfaction Prediction")

    # Create dataset
    final_df = df[['Total DL (Bytes)', 'Total UL (Bytes)']].copy()
    final_df['Satisfaction'] = final_df.mean(axis=1)

    X = final_df[['Total DL (Bytes)', 'Total UL (Bytes)']]
    y = final_df['Satisfaction']

    model = LinearRegression()
    model.fit(X, y)

    dl = st.number_input("Download (Bytes)", value=1000.0)
    ul = st.number_input("Upload (Bytes)", value=500.0)

    if st.button("Predict"):
        pred = model.predict([[dl, ul]])

        st.success(f"Satisfaction Score: {round(pred[0],2)}")

        if pred > 3:
            st.info("High Satisfaction")
        elif pred > 2:
            st.warning("Medium Satisfaction")
        else:
            st.error("Low Satisfaction")

# -------------------------
# DOWNLOAD FILTERED DATA
# -------------------------
st.sidebar.download_button(
    "📥 Download Filtered Data",
    df.to_csv(index=False),
    "filtered_data.csv"
)
### to run the dashboard please use this code in new terminal ---(streamlit run app.py)
#### Local URL: http://localhost:8501
### Network URL: http://192.168.29.249:8501