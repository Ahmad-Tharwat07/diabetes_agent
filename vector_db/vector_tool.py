"""
Vector Database Tool: retrieve diabetes information passages relevant to a question.

Needs:
  - Chroma server running (Docker) on localhost:8000
  - Ollama running with the embedding model:  ollama pull nomic-embed-text
  - The collection built once:  python vector_db/build_vector_db.py

Usage:
    from vector_db.vector_tool import retrieve_passages
    retrieve_passages("What are the symptoms of diabetes?", k=3)
"""
import chromadb
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

CHROMA_HOST = "localhost"
CHROMA_PORT = 8000
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
COLLECTION_NAME = "diabetes_docs"

_collection = None  # opened once, on first use


def get_client():
    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)


def get_embedding_function():
    return OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)


def _get_collection():
    global _collection
    if _collection is None:
        client = get_client()
        if COLLECTION_NAME not in [c.name for c in client.list_collections()]:
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' not found. Run `python vector_db/build_vector_db.py` first."
            )
        _collection = client.get_collection(
            name=COLLECTION_NAME, embedding_function=get_embedding_function()
        )
    return _collection


def retrieve_passages(query: str, k: int = 3) -> list[dict]:
    """
    Find the k passages most relevant to the query.

    Args:
        query: a natural-language question or topic
        k: number of passages to return

    Returns:
        A list (best match first) of
        {"text": str, "source": str, "title": str, "score": float}
        where score is the cosine similarity (higher = more relevant).
    """
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    results = _get_collection().query(query_texts=[query], n_results=k)

    passages = []
    for text, meta, dist in zip(results["documents"][0],
                                results["metadatas"][0],
                                results["distances"][0]):
        passages.append({
            "text": text,
            "source": meta["source"],
            "title": meta["title"],
            "score": round(1 - dist, 3),
        })
    return passages


if __name__ == "__main__":
    # Quick standalone demo
    for q in ["What are the early symptoms of diabetes?",
              "How can I lower my risk of type 2 diabetes?",
              "What is prediabetes?"]:
        print(f"\nQ: {q}")
        for p in retrieve_passages(q, k=2):
            print(f"  [{p['score']}] {p['source']}: {p['text'][:120].replace(chr(10), ' ')}...")
