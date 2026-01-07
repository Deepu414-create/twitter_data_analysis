import os

print("🚀 Starting Brand Monitoring Pipeline...\n")

print("1️⃣ Collecting data...")
os.system("python ingestion/twitter_stream.py")

print("\n2️⃣ Preprocessing text...")
os.system("python preprocessing/text_cleaner.py")

print("\n3️⃣ Running sentiment analysis...")
os.system("python models/sentiment_model.py")

print("\n4️⃣ Checking alerts...")
os.system("python alerts/alert_system.py")

print("\n✅ Pipeline execution completed successfully!")
print("👉 Run dashboard separately using:")
print("python -m streamlit run dashboard/dashboard.py")
