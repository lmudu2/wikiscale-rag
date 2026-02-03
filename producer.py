import json
import time
import os
import requests
from kafka import KafkaProducer
from dotenv import load_dotenv

# 1. Load Secrets
load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

if not NEWS_API_KEY:
    print("❌ Error: NEWS_API_KEY not found in .env file.")
    exit()

# 2. Connect to Redpanda
producer = KafkaProducer(
    bootstrap_servers=['localhost:19092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

print("📡 Connecting to Global News Stream...")

# 3. Fetch Real Data (The "Firehose")
# We ask for the Top Headlines in the US
url = f"https://newsapi.org/v2/top-headlines?country=us&apiKey={NEWS_API_KEY}&pageSize=20"
response = requests.get(url)
data = response.json()

if data.get("status") != "ok":
    print(f"❌ API Error: {data.get('message')}")
    exit()

articles = data.get("articles", [])
print(f"🔥 Fetched {len(articles)} live articles from the web.")

# 4. Stream to Queue
for i, article in enumerate(articles):
    # Filter out removed content
    if article['title'] == "[Removed]":
        continue

    # Create a clean payload
    payload = {
        "id": f"news_{i}",
        "text": f"{article['title']} - {article['description']}", # Combine title + summary
        "source": article['url'],
        "published_at": article['publishedAt']
    }

    print(f"📤 Sending: {article['title'][:50]}...")
    producer.send('ingest_topic', payload)
    
    # Simulate a "stream" (don't dump all at once)
    time.sleep(0.5) 

producer.flush()
print("✅ All live news sent to the system.")