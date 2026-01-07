import pandas as pd
from datetime import datetime

def collect_dummy_data():
    data = [
        ["I love this brand!", "user1", 12, 3, datetime.now()],
        ["Worst experience ever", "user2", 2, 5, datetime.now()],
        ["Product is okay", "user3", 5, 1, datetime.now()]
    ]

    df = pd.DataFrame(
        data,
        columns=["text", "user", "likes", "retweets", "timestamp"]
    )

    df.to_csv("data/tweets.csv", index=False)
    print("Dummy data saved successfully!")

if __name__ == "__main__":
    collect_dummy_data()
