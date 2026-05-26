import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("🌸 Iris Flower Classification")

st.markdown("---")

# ---------------- LOAD DATA ----------------

data = load_iris()

X = data.data
y = data.target

features = data.feature_names

df = pd.DataFrame(X, columns=features)

df['Target'] = y

# ---------------- DATA PREVIEW ----------------

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# ---------------- OUTLIER REMOVAL ----------------

cleaned_df = df.copy()

for i in cleaned_df.columns[:-1]:

    Q1 = cleaned_df[i].quantile(0.25)
    Q3 = cleaned_df[i].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    cleaned_df = cleaned_df[
        (cleaned_df[i] >= lower_limit) &
        (cleaned_df[i] <= upper_limit)
    ]

# ---------------- SIDE BY SIDE PLOTS ----------------

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- BOX PLOT --------

with col1:

    selected_column = st.selectbox(
        "Select Feature",
        cleaned_df.columns[:-1]
    )

    fig1, ax1 = plt.subplots(figsize=(4,3))

    ax1.boxplot(cleaned_df[selected_column])

    ax1.set_title(f"{selected_column} Boxplot")

    st.pyplot(fig1)

# -------- SCATTER PLOT --------

with col2:

    fig2, ax2 = plt.subplots(figsize=(4,3))

    ax2.scatter(
        cleaned_df['sepal length (cm)'],
        cleaned_df['petal length (cm)'],
        c=cleaned_df['Target'],
        alpha=0.7
    )

    ax2.set_xlabel("Sepal Length")

    ax2.set_ylabel("Petal Length")

    ax2.set_title("Sepal Length vs Petal Length")

    st.pyplot(fig2)

# ---------------- FEATURES AND TARGET ----------------

X = cleaned_df.drop('Target', axis=1)

y = cleaned_df['Target']

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- FEATURE SCALING ----------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ---------------- MODEL ----------------

model = LogisticRegression()

model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------

y_pred = model.predict(X_test)

# ---------------- METRICS ----------------

accuracy = accuracy_score(y_test, y_pred)

# ---------------- PERFORMANCE ----------------

st.subheader("📊 Model Performance")

m1, m2 = st.columns(2)

with m1:
    st.metric("Accuracy", round(accuracy, 4))

with m2:
    st.metric(
        "Correct Predictions",
        int((y_test == y_pred).sum())
    )

# ---------------- CONFUSION MATRIX ----------------

st.subheader("📉 Confusion Matrix")

st.write(confusion_matrix(y_test, y_pred))

# ---------------- ACTUAL VS PREDICTED ----------------

st.subheader("📉 Actual vs Predicted")

fig3, ax3 = plt.subplots(figsize=(6,4))

ax3.scatter(
    y_test,
    y_pred,
    alpha=0.6
)

ax3.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r'
)

ax3.set_xlabel("Actual Classes")

ax3.set_ylabel("Predicted Classes")

ax3.set_title("Logistic Regression Predictions")

st.pyplot(fig3)

# ---------------- USER INPUT SECTION ----------------

st.markdown("---")

st.subheader("🌸 Predict Iris Flower")

c1, c2 = st.columns(2)

with c1:

    sepal_length = st.slider(
        "Sepal Length",
        4.0,
        8.0,
        5.5
    )

    sepal_width = st.slider(
        "Sepal Width",
        2.0,
        5.0,
        3.0
    )

with c2:

    petal_length = st.slider(
        "Petal Length",
        1.0,
        7.0,
        4.0
    )

    petal_width = st.slider(
        "Petal Width",
        0.1,
        3.0,
        1.0
    )

# ---------------- PREDICTION ----------------

input_data = np.array([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]])

input_data = scaler.transform(input_data)

prediction = model.predict(input_data)

flower_name = data.target_names[prediction[0]]

# ---------------- BUTTON ----------------

if st.button("Predict Flower"):

    st.success(
        f"🌸 Predicted Flower: {flower_name}"
    )

# ---------------- CLASSIFICATION REPORT ----------------

st.subheader("📄 Classification Report")

st.text(classification_report(y_test, y_pred))
