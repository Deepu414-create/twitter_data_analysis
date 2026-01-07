import pandas as pd
from datetime import datetime

# -----------------------------
# Alert Configuration
# -----------------------------
NEGATIVE_THRESHOLD = 0.40  # 40%

# -----------------------------
# Load Data
# -----------------------------
def load_data():
    df = pd.read_csv("data/twitter_data.csv")
    return df

# -----------------------------
# Check Alerts
# -----------------------------
def check_negative_alert():
    df = load_data()

    total = len(df)
    negative_count = len(df[df["sentiment"] == "Negative"])

    negative_ratio = negative_count / total

    print(f"\n📊 Total Tweets: {total}")
    print(f"😞 Negative Tweets: {negative_count}")
    print(f"⚠️ Negative Rate: {negative_ratio*100:.2f}%")

    if negative_ratio >= NEGATIVE_THRESHOLD:
        send_alert(negative_ratio)
    else:
        print("✅ Brand sentiment is stable. No alert triggered.")

# -----------------------------
# Alert Action
# -----------------------------
def send_alert(rate):
    alert_message = f"""
🚨 BRAND ALERT 🚨
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Negative sentiment has crossed the safe limit!

📉 Negative Rate: {rate*100:.2f}%
⚠️ Immediate attention required.
"""

    # Console alert (for demo)
    print(alert_message)

    # Save alert log
    with open("alerts/alert_log.txt", "a") as f:
        f.write(alert_message + "\n")

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    check_negative_alert()
