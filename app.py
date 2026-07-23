import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="MovieIQ",
    page_icon="🎬",
    layout="centered"
)

# ---------------------------------
# Load Model
# ---------------------------------

model = joblib.load("movie_model.pkl")

# ---------------------------------
# Header
# ---------------------------------

st.title("🎬 MovieIQ")

st.markdown("## Predictive Analytics on Film Success")

st.write(
    "Predict whether a movie is likely to be successful using Machine Learning."
)

st.divider()

# ---------------------------------
# Inputs
# ---------------------------------

st.subheader("🎥 Enter Movie Details")

budget = st.number_input(
    "💰 Budget (USD)",
    min_value=0.0,
    value=50000000.0,
    step=1000000.0
)

popularity = st.slider(
    "⭐ Popularity",
    0.0,
    500.0,
    50.0
)

runtime = st.slider(
    "🎬 Runtime (Minutes)",
    60,
    240,
    120
)

vote_average = st.slider(
    "🌟 Vote Average",
    0.0,
    10.0,
    7.0
)

st.divider()

# ---------------------------------
# Prediction
# ---------------------------------

if st.button("🚀 Predict Success", use_container_width=True):

    movie = pd.DataFrame({
        "budget":[budget],
        "popularity":[popularity],
        "runtime":[runtime],
        "vote_average":[vote_average]
    })

    prediction = model.predict(movie)

    probability = model.predict_proba(movie)

    success_probability = probability[0][1] * 100

    failure_probability = probability[0][0] * 100

    confidence = probability.max() * 100

    st.subheader("🎯 Prediction Result")

    if prediction[0] == 1:

        st.success("🎉 Movie is likely to be SUCCESSFUL!")

    else:

        st.error("❌ Movie is likely to be UNSUCCESSFUL!")

    col1, col2 = st.columns(2)

    col1.metric(
        "✅ Success Probability",
        f"{success_probability:.2f}%"
    )

    col2.metric(
        "❌ Failure Probability",
        f"{failure_probability:.2f}%"
    )

    st.metric(
        "🤖 Model Confidence",
        f"{confidence:.2f}%"
    )

    st.divider()

    st.subheader("📋 Movie Details")

    c1, c2 = st.columns(2)

    c1.metric("Budget", f"${budget:,.0f}")

    c2.metric("Popularity", f"{popularity}")

    c1.metric("Runtime", f"{runtime} mins")

    c2.metric("Vote Average", f"{vote_average}/10")

    st.divider()

    st.info("""
### 🤖 Model Information

**Algorithm**
- Random Forest Classifier

**Features Used**
- Budget
- Popularity
- Runtime
- Vote Average

**Purpose**
Predict whether a movie is likely to be commercially successful.
""")