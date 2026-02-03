import os
from dotenv import load_dotenv
from groq import Groq
import redis
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder

# 1. Load Secrets & Models
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

print("🧠 Loading AI Models... (This handles the 'Read Path')")
# Connect to Groq (The Brain)
groq_client = Groq(api_key=GROQ_API_KEY)

cache = redis.Redis(host='localhost', port=6379, decode_responses=True)

# Connect to Qdrant (The Memory)
qdrant = QdrantClient("localhost", port=6333)

# Load the EXACT same embedding model used in the Worker
# Consistency is key: If you change this, search fails.
embed_model = SentenceTransformer('all-MiniLM-L6-v2') 
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
def search_news(user_query):
    cached_answer = cache.get(user_query)
    if cached_answer:
        print(f"⚡ CACHE HIT: Returning instant answer for '{user_query}'")
        return cached_answer
    
    print(f"\n🔎 Searching Memory for: '{user_query}'...")
    
    # Step A: Vectorize the User's Question
    query_vector = embed_model.encode(user_query).tolist()

    # Step B: Search Qdrant (NEW SYNTAX for v1.10+)
    # We use 'query_points' instead of 'search'
    search_result = qdrant.query_points(
        collection_name="wiki_data", 
        query=query_vector, # Note: param name is 'query', not 'query_vector'
        limit=10
    )
    
    # The new API returns an object, so we access the list via .points
    hits = search_result.points

    if not hits:
        return "No relevant news found."
    print(f"⚖️  Reranking {len(hits)} candidates...")

    passages = []
    for hit in hits:
        passages.append([user_query, hit.payload['text']])

    # 2. Score the pairs
    scores = reranker.predict(passages)

    # 3. Combine Hits with Scores
    scored_hits = []
    for i in range(len(hits)):
        scored_hits.append({
            "score": scores[i],
            "payload": hits[i].payload
        })

    # 4. Sort by Score (High to Low) and keep Top 3
    # This filters out the "Apple Pie" articles and keeps "Apple Stock"
    scored_hits = sorted(scored_hits, key=lambda x: x['score'], reverse=True)
    top_hits = scored_hits[:3]

    # Step C: Construct the "Context"
    context_text = ""
    for hit in hits:
        # Access payload data
        article_text = hit.payload['text']
        source_url = hit.payload['source']
        
        print(f"   found: {article_text[:60]}...") # Debug print
        context_text += f"- {article_text} (Source: {source_url})\n"

    # Step D: The "Augmented" Prompt
    system_prompt = f"""
    You are a Breaking News AI Reporter. 
    Use ONLY the context below to answer the user's question. 
    If the answer is not in the context, say "I don't have that information."
    
    Context:
    {context_text}
    """

    # Step E: Generate Answer with Groq
    print("🤖 Synthesizing Answer with Llama 3...")
    completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        model="llama-3.3-70b-versatile",
        temperature=0.0
    )

    return completion.choices[0].message.content

# 2. Interactive Loop
if __name__ == "__main__":
    print("\n📰 Real-Time News RAG is Ready! (Type 'exit' to quit)")
    
    while True:
        user_input = input("\n❓ Ask a question about the news: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        answer = search_news(user_input)
        print(f"\n🗣️ AI: {answer}")
        print("-" * 50)