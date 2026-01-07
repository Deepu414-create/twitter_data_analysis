import pandas as pd
import random
from datetime import datetime, timedelta

def generate_synthetic_zomato_data(n=15000):
    texts = {
        0: [
            "food was cold and disappointing",
            "worst experience with zomato",
            "delivery was very late",
            "bad food quality",
            "zomato service is terrible"
        ],
        1: [
            "food was okay",
            "average experience",
            "delivery was fine",
            "nothing special about zomato",
            "service was acceptable"
        ],
        2: [
            "excellent food quality",
            "fast delivery and tasty food",
            "very satisfied with zomato service",
            "amazing experience",
            "loved the food from zomato"
        ]
    }

    data = []
    start_time = datetime.now()

    for i in range(n):
        sentiment = random.choice([0, 1, 2])
        text = random.choice(texts[sentiment])

        hashtags = random.randint(0, 3)
        mentions = random.randint(0, 2)

        row = {
            "tweet_id": i + 1,
            "text": text,
            "clean_text": "",
            "user": f"user_{random.randint(1, 5000)}",
            "followers_count": random.randint(10, 50000),
            "friends_count": random.randint(5, 3000),
            "likes": random.randint(0, 500),
            "retweets": random.randint(0, 200),
            "replies": random.randint(0, 100),
            "timestamp": start_time - timedelta(minutes=random.randint(0, 500000)),
            "tweet_length": len(text),
            "word_count": len(text.split()),
            "hashtag_count": hashtags,
            "mention_count": mentions,
            "contains_url": random.choice([0, 1]),
            "contains_emoji": random.choice([0, 1]),
            "platform": random.choice(["Android", "iOS", "Web"]),
            "language": "en",
            "brand": "Zomato",
            "sentiment": sentiment
        }

        data.append(row)

    df = pd.DataFrame(data)
    df.to_csv("data/twitter_data.csv", index=False)

    print("✅ Synthetic Zomato Twitter dataset created")
    print("📊 Total records:", len(df))
    print("📁 Saved to: data/twitter_data.csv")

if __name__ == "__main__":
    generate_synthetic_zomato_data()
