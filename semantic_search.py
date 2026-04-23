"""
Semantic Search using Endee Vector Database
==========================================
This project demonstrates semantic search using Endee (nD) vector database.
We use sentence-transformers to generate embeddings and store/query them in Endee.
"""

import requests
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────────────────────────
ENDEE_BASE_URL = "http://localhost:8080"
INDEX_NAME = "semantic_search_demo"
VECTOR_DIM = 384  # all-MiniLM-L6-v2 output dimension

# ── Sample dataset (you can replace with your own) ───────────────────────────
DOCUMENTS = [
    {"id": 1, "text": "Python is a versatile programming language used for AI and web development."},
    {"id": 2, "text": "Machine learning enables computers to learn from data without being explicitly programmed."},
    {"id": 3, "text": "Vector databases store high-dimensional embeddings for similarity search."},
    {"id": 4, "text": "Natural language processing allows machines to understand and generate human language."},
    {"id": 5, "text": "Deep learning models use neural networks with many layers to extract features."},
    {"id": 6, "text": "RAG (Retrieval Augmented Generation) combines search with language model generation."},
    {"id": 7, "text": "Semantic search finds results based on meaning, not just keyword matching."},
    {"id": 8, "text": "Transformers are attention-based models that revolutionized NLP tasks."},
    {"id": 9, "text": "Docker containers package applications with their dependencies for consistent deployment."},
    {"id": 10, "text": "APIs allow different software applications to communicate with each other."},
]


def check_endee_running():
    """Check if Endee server is up."""
    try:
        r = requests.get(f"{ENDEE_BASE_URL}/api/v1/index/list", timeout=5)
        print("✅ Endee server is running!")
        return True
    except Exception as e:
        print(f"❌ Endee server not reachable: {e}")
        print("   Make sure Docker is running: docker compose up -d")
        return False


def create_index():
    """Create a vector index in Endee."""
    payload = {
        "name": INDEX_NAME,
        "dimension": VECTOR_DIM,
        "metric": "cosine",          # cosine similarity for semantic search
        "index_type": "hnsw",        # HNSW for fast approximate nearest neighbor
    }
    r = requests.post(f"{ENDEE_BASE_URL}/api/v1/index/create", json=payload)
    if r.status_code in (200, 201):
        print(f"✅ Index '{INDEX_NAME}' created.")
    else:
        print(f"ℹ️  Index response: {r.status_code} - {r.text}")


def insert_vectors(model):
    """Generate embeddings and insert into Endee."""
    print("\n📥 Encoding documents and inserting into Endee...")
    texts = [doc["text"] for doc in DOCUMENTS]
    embeddings = model.encode(texts, show_progress_bar=True)

    vectors = []
    for doc, emb in zip(DOCUMENTS, embeddings):
        vectors.append({
            "id": doc["id"],
            "vector": emb.tolist(),
            "metadata": {"text": doc["text"]}
        })

    payload = {"index_name": INDEX_NAME, "vectors": vectors}
    r = requests.post(f"{ENDEE_BASE_URL}/api/v1/vector/insert", json=payload)
    if r.status_code in (200, 201):
        print(f"✅ Inserted {len(vectors)} vectors successfully.")
    else:
        print(f"⚠️  Insert response: {r.status_code} - {r.text}")


def semantic_search(query: str, model, top_k: int = 3):
    """Encode query and find most similar documents."""
    print(f"\n🔍 Query: '{query}'")
    query_vector = model.encode([query])[0].tolist()

    payload = {
        "index_name": INDEX_NAME,
        "vector": query_vector,
        "top_k": top_k,
        "include_metadata": True
    }
    r = requests.post(f"{ENDEE_BASE_URL}/api/v1/vector/search", json=payload)

    if r.status_code == 200:
        results = r.json().get("results", [])
        print(f"   Top {top_k} results:")
        for i, res in enumerate(results, 1):
            score = res.get("score", 0)
            text = res.get("metadata", {}).get("text", "N/A")
            print(f"   {i}. [Score: {score:.4f}] {text}")
    else:
        print(f"⚠️  Search failed: {r.status_code} - {r.text}")


def main():
    print("=" * 60)
    print("  Semantic Search Demo using Endee Vector Database")
    print("=" * 60)

    if not check_endee_running():
        return

    # Load embedding model
    print("\n📦 Loading sentence-transformer model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ Model loaded.")

    # Setup index and insert data
    create_index()
    insert_vectors(model)

    # Run example queries
    print("\n" + "=" * 60)
    print("  Running Semantic Searches")
    print("=" * 60)

    queries = [
        "How do neural networks learn?",
        "What is similarity search in AI?",
        "How to deploy applications consistently?",
        "Understanding language models and text generation",
    ]

    for query in queries:
        semantic_search(query, model, top_k=3)

    print("\n✅ Demo complete!")


if __name__ == "__main__":
    main()
