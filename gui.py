import gradio as gr
import os
import redis
import time
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder

# --- 1. SETUP ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

print("🔌 Initializing connections...")
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)
qdrant_client = QdrantClient("localhost", port=6333)
groq_client = Groq(api_key=GROQ_API_KEY)

embed_model = SentenceTransformer('all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# --- 2. CORE LOGIC ---
def rag_chat(message, history):
    # We return TWO things: 
    # 1. The Chat Response (Streamed)
    # 2. The Debug/Reasoning Text (To update the side panel)
    
    start_time = time.time()
    
    # Default Debug Message
    debug_status = "🔵 Processing query..."
    
    # A. Cache Check
    cached_answer = redis_client.get(message)
    if cached_answer:
        debug_status = "⚡ **CACHE HIT** (0ms)\n\nRetrieved from Redis memory."
        yield cached_answer, debug_status
        return

    # B. Retrieval
    query_vector = embed_model.encode(message).tolist()
    search_result = qdrant_client.query_points(
        collection_name="wiki_data", query=query_vector, limit=10
    )
    hits = search_result.points
    
    if not hits:
        yield "❌ No relevant news found.", "❌ Search Failed."
        return

    # C. Reranking
    passages = [[message, hit.payload['text']] for hit in hits]
    scores = reranker.predict(passages)
    
    scored_hits = [{"score": scores[i], "payload": hits[i].payload} for i in range(len(hits))]
    scored_hits = sorted(scored_hits, key=lambda x: x['score'], reverse=True)
    top_hits = scored_hits[:3]

    # Build Debug Info
    debug_status = "### 🧠 AI Reasoning\n\n"
    context_text = ""
    for hit in top_hits:
        score = hit['score']
        text = hit['payload']['text']
        source = hit['payload']['source']
        emoji = "🟢" if score > 0.5 else "🟡"
        
        debug_status += f"{emoji} **Score: {score:.2f}**\n> {text[:100]}...\n\n"
        context_text += f"- {text} (Source: {source})\n"

    # D. Generation
    system_prompt = f"You are a News Analyst. Answer using ONLY: {context_text}"
    
    stream = groq_client.chat.completions.create(
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": message}],
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        stream=True
    )

    partial_response = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            partial_response += chunk.choices[0].delta.content
            # Yield Response AND the Debug Panel content
            yield partial_response, debug_status

    # Final Save
    redis_client.setex(message, 3600, partial_response)
    
    elapsed = time.time() - start_time
    final_debug = debug_status + f"\n\n---\n✅ **Done in {elapsed:.2f}s**"
    yield partial_response, final_debug

# --- 3. UI DASHBOARD ---
# Dark Theme CSS
custom_css = """
body { background-color: #0b0f19; color: #ffffff; }
.gradio-container { font-family: 'Roboto Mono', monospace; }
"""

with gr.Blocks(theme=gr.themes.Soft(primary_hue="cyan"), css=custom_css) as demo:
    
    gr.Markdown("# ⚡ **WIKISCALE** | `LIVE_NEWS_RAG`")
    
    with gr.Row():
        # LEFT: Chat Interface
        with gr.Column(scale=2):
            # We use ChatInterface to handle the history format automatically
            chat_interface = gr.ChatInterface(
                rag_chat, 
                additional_outputs=[gr.Markdown(label="Internal Reasoning", value="waiting...")],
                examples=["What is the latest news about stock market?", "What is happening with Bitcoin?"],
            )
            
if __name__ == "__main__":
    demo.queue().launch()