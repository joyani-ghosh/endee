# 🔍 Semantic Search using Endee Vector Database

A Python-based semantic search application built on top of [Endee](https://github.com/endee-io/endee) — a high-performance open-source vector database capable of handling up to 1 billion vectors on a single node.

---

## 📌 Project Overview

This project demonstrates how to use Endee as the backend vector store for a **semantic search** system. Unlike traditional keyword search, semantic search finds results based on **meaning and context** using sentence embeddings.

### Key Features
- **Semantic Search** — find documents by meaning, not exact keywords
- **Endee Vector DB** — fast HNSW indexing with cosine similarity
- **Sentence Transformers** — `all-MiniLM-L6-v2` for generating 384-dim embeddings
- **Docker-based setup** — spin up Endee in seconds

---

## 🏗️ System Design

```
User Query
    │
    ▼
Sentence Transformer (all-MiniLM-L6-v2)
    │  (generates 384-dim embedding)
    ▼
Endee Vector DB  ──── HNSW Index (cosine similarity)
    │  (ANN search over stored document vectors)
    ▼
Top-K Most Similar Documents
```

### How It Works
1. **Indexing** — Each document is encoded into a 384-dimensional vector using a pre-trained sentence transformer model
2. **Storage** — Vectors are stored in Endee's HNSW index with cosine similarity metric
3. **Search** — A user query is encoded the same way, then Endee finds the top-K nearest vectors using ANN (Approximate Nearest Neighbor) search
4. **Results** — Matched documents are returned with similarity scores

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Docker & Docker Compose

### Step 1: Clone this repository
```bash
git clone https://github.com/<your-username>/endee
cd endee
```

### Step 2: Start the Endee server
```bash
docker compose up -d
```
This pulls the official Endee Docker image and starts the server on `http://localhost:8080`.

### Step 3: Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the semantic search demo
```bash
python semantic_search.py
```

---

## 📊 Example Output

```
============================================================
  Semantic Search Demo using Endee Vector Database
============================================================
✅ Endee server is running!
📦 Loading sentence-transformer model...
✅ Model loaded.
✅ Index 'semantic_search_demo' created.
📥 Encoding documents and inserting into Endee...
✅ Inserted 10 vectors successfully.

============================================================
  Running Semantic Searches
============================================================

🔍 Query: 'How do neural networks learn?'
   Top 3 results:
   1. [Score: 0.8821] Machine learning enables computers to learn from data...
   2. [Score: 0.8134] Deep learning models use neural networks with many layers...
   3. [Score: 0.7423] Natural language processing allows machines to understand...

🔍 Query: 'What is similarity search in AI?'
   Top 3 results:
   1. [Score: 0.9102] Vector databases store high-dimensional embeddings for similarity search.
   2. [Score: 0.8754] Semantic search finds results based on meaning, not just keyword matching.
   3. [Score: 0.7891] RAG combines search with language model generation.
```

---

## 🧠 Use Cases

This pattern can be extended to power:
- **Document/FAQ search** — find relevant answers from a knowledge base
- **Product recommendation** — match users to products by semantic similarity
- **RAG pipelines** — retrieve context for LLM generation
- **Code search** — find similar code snippets by description
- **Resume screening** — match job descriptions to candidate profiles

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Vector Database | [Endee (nD)](https://github.com/endee-io/endee) |
| Embedding Model | `all-MiniLM-L6-v2` (Sentence Transformers) |
| Language | Python 3.9+ |
| Containerization | Docker / Docker Compose |
| Index Type | HNSW (Hierarchical Navigable Small World) |
| Similarity Metric | Cosine Similarity |

---

## 📁 Project Structure

```
endee/
├── semantic_search.py   # Main application script
├── requirements.txt     # Python dependencies
├── docker-compose.yml   # Endee server setup
└── README.md            # This file
```

---

## 🤝 Acknowledgements

- [Endee.io](https://endee.io) — for the blazing fast open-source vector database
- [Sentence Transformers](https://www.sbert.net/) — for pre-trained embedding models
- Uttaranchal University CRC — for this opportunity

---

## 📄 License

This project is open source under the MIT License.
