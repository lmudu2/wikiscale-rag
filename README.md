# Real-Time News (RAG) 

**WikiScale** is an end-to-end Retrieval-Augmented Generation (RAG) system capable of ingesting real-time news, indexing it continuously, and serving instant answers with sub-second latency.

It demonstrates a modern "LLM Ops" architecture using **Kafka** for streaming, **Qdrant** for vector storage, **Redis** for semantic caching, and **Llama 3** (via Groq) for generation.

---

## 🏗️ Architecture

The system is built on four scalable layers:

1.  **Ingestion Layer (Kafka):** Fetches live articles from NewsAPI and buffers them via Redpanda (Kafka compatible).
2.  **Memory Layer (Qdrant):** A background worker consumes streams, generates embeddings (MiniLM-L6), and indexes them in Qdrant.
3.  **Speed Layer (Redis):** Caches high-frequency queries to provide 0ms latency responses for repeated questions.
4.  **Intelligence Layer (Llama 3 + Reranker):** * **Hybrid Search:** Retrieves top 10 candidates via Vector Search.
    * **Cross-Encoder Reranking:** Re-scores candidates (MS-Marco) to filter noise.
    * **Generation:** Synthesizes the final answer using Llama 3-8b.

---

## 🚀 Tech Stack

* **LLM:** Llama 3-8b (via Groq API)
* **Vector DB:** Qdrant
* **Streaming:** Redpanda (Kafka)
* **Cache:** Redis
* **Frameworks:** Gradio (UI), Sentence-Transformers (Embeddings)
* **Evaluation:** Automated "Faithfulness" Judge (LLM-as-a-Judge)

---

## 🛠️ Setup & Installation

### 1. Prerequisites
*   **Docker Desktop** (for running Qdrant, Redis, Redpanda)
*   **Python 3.10+**

### 2. Installation
Clone the repository and install dependencies:

```bash
git clone https://github.com/lmudu2/wikiscale-rag.git
cd wikiscale-rag
pip install -r requirements.txt
```

### 3. Environment Setup
Create a `.env` file in the root directory and add your API keys:

```bash
# .env
NEWS_API_KEY="your_news_api_key_here"  # Get from https://newsapi.org
GROQ_API_KEY="your_groq_api_key_here"  # Get from https://groq.com
```

### 4. Start Infrastructure
Run the following command to start Qdrant, Redis, and Redpanda (Kafka):

```bash
docker-compose up -d
```
*Wait a few seconds for all services to initialize.*

---

## 🏃‍♂️ Running the Pipeline

The system consists of three parts that must be run in separate terminals:

### Step 1: Start the Ingestion (Producer)
Fetches live news from NewsAPI and pushes it to the Kafka stream.

```bash
python producer.py
```
*You should see logs indicating articles are being sent.*

### Step 2: Start the Processor (Worker)
Consumes the stream, generates embeddings, and saves them to Qdrant (Vector DB).

```bash
python worker.py
```
*You should see "Saved to Vector DB!" messages.*

### Step 3: Run the Chat UI
You have two options for the user interface:

**Option A: Gradio UI (Simple)**
```bash
python gui.py
```
*Open http://localhost:7860 in your browser.*

**Option B: Chainlit UI (Advanced)**
```bash
chainlit run chat.py -w
```
*Open http://localhost:8000 in your browser.*