import json
from kafka import KafkaConsumer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

print("⚙️ Worker Starting Up...")

# 1. Connect to Infrastructure
# Connect to Redpanda
consumer = KafkaConsumer(
    'ingest_topic',
    bootstrap_servers=['localhost:19092'],
    auto_offset_reset='earliest', # Read from the start if we missed anything
    group_id='worker_group_1',
    value_deserializer=lambda x: json.loads(x.decode('utf-8'))
)

# Connect to Qdrant
qdrant = QdrantClient("localhost", port=6333)

# Load the Embedding Model (Runs locally on your CPU)
print("🧠 Loading Embedding Model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2') 

# 2. Initialize the Database Collection
collection_name = "wiki_data"

# We check if collection exists, if not, we create it.
if not qdrant.collection_exists(collection_name):
    qdrant.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    print(f"✅ Created collection '{collection_name}'")

# 3. The Processing Loop
print("👂 Worker is Listening for new documents...")

for message in consumer:
    doc = message.value
    text = doc['text']
    doc_id = doc['id']
    
    print(f"⚡ Processing {doc_id}...")

    # A. Create Vector (Embedding)
    vector = model.encode(text).tolist()

    # B. Save to Qdrant (Upsert)
    qdrant.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=hash(doc_id) % 1000000, # Create a numeric ID from the string
                vector=vector,
                payload={"text": text, "source": doc['source']} # Store the text too
            )
        ]
    )
    print(f"💾 Saved to Vector DB!")