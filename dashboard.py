import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/twitter_data.csv")
    df = df[["processed_text", "sentiment"]]

    # Map sentiment labels
    label_map = {
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    }
    if df["sentiment"].dtype != int:
        df["sentiment"] = df["sentiment"].map(label_map)

    return df

# -----------------------------
# Train Model
# -----------------------------
@st.cache_resource
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["processed_text"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test_vec))

    return vectorizer, model, accuracy, df

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Brand Monitoring Dashboard", layout="wide")

st.title("📊 Real-Time Brand Monitoring System")
st.subheader("Sentiment Analysis on Twitter Data (Zomato)")

df = load_data()
vectorizer, model, accuracy, df = train_model(df)

# -----------------------------
# Accuracy Display
# -----------------------------
st.metric("📈 Model Accuracy", f"{accuracy * 100:.2f}%")

# -----------------------------
# User Input
# -----------------------------
st.markdown("## 📝 Analyze a Tweet / Review")

user_input = st.text_area("Enter text:")

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        vec = vectorizer.transform([user_input])
        probs = model.predict_proba(vec)[0]

        # Neutral logic for mixed opinions
        if abs(probs[2] - probs[0]) < 0.15:
            sentiment = "😐 Neutral"
        else:
            sentiment = ["😞 Negative", "😐 Neutral", "😊 Positive"][probs.argmax()]

        st.success(f"Predicted Sentiment: **{sentiment}**")

# -----------------------------
# Visualizations
# -----------------------------
st.markdown("## 📊 Sentiment Insights")

sentiment_counts = df["sentiment"].value_counts().sort_index()
labels = ["Negative", "Neutral", "Positive"]

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🔹 Sentiment Distribution (Bar Chart)")
    fig, ax = plt.subplots()
    ax.bar(labels, sentiment_counts.values)
    ax.set_ylabel("Number of Tweets")
    st.pyplot(fig)

with col2:
    st.markdown("### 🔹 Sentiment Distribution (Pie Chart)")
    fig, ax = plt.subplots()
    ax.pie(
        sentiment_counts.values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90
    )
    ax.axis("equal")
    st.pyplot(fig)

# -----------------------------
# Dataset Preview
# -----------------------------
st.markdown("## 📄 Sample Data")
st.dataframe(df.sample(10))
