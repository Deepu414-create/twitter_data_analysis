import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def train_and_test_model():
    print("📥 Loading dataset...")
    df = pd.read_csv("data/twitter_data.csv")

    # 🔁 Convert binary → multi-class
    def map_sentiment(x):
        if x == 0:
            return 0      # Negative
        elif x == 1:
            return 2      # Positive
        else:
            return 1      # Neutral (fallback)

    df["sentiment"] = df["sentiment"].apply(map_sentiment)

    X = df["processed_text"]
    y = df["sentiment"]

    print("✂️ Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🔢 Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("🤖 Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    print("🧪 Testing model...")
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)

    print(f"\n✅ Model Accuracy: {acc * 100:.2f}%")
    print("\n📊 Classification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Neutral", "Positive"]
    ))

if __name__ == "__main__":
    train_and_test_model()
