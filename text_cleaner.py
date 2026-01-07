import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Load required resources
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)       # remove URLs
    text = re.sub(r"@\w+", "", text)                 # remove mentions
    text = re.sub(r"#\w+", "", text)                 # remove hashtags
    text = re.sub(r"[^a-z\s]", "", text)             # remove special chars
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

def preprocess_data():
    print("📥 Loading dataset...")
    df = pd.read_csv("data/twitter_data.csv")

    print("🧹 Cleaning text using NLP steps...")
    df["processed_text"] = df["text"].astype(str).apply(clean_text)

    # Keep only required rows
    df = df[df["processed_text"].str.strip() != ""]

    df.to_csv("data/twitter_data.csv", index=False)

    print("✅ Preprocessing completed successfully")
    print("📊 Final shape:", df.shape)
    print("\nSample processed text:")
    print(df[["text", "processed_text"]].head())

if __name__ == "__main__":
    preprocess_data()
