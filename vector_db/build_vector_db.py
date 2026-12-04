"""
Build the ChromaDB vector database from the diabetes documents.

Steps:
  1. Collect the .txt documents in data/docs/docs/
  2. Split each document into overlapping chunks
  3. Generate embeddings (Ollama: nomic-embed-text) and store them in the
     Chroma server running in Docker (localhost:8000)

Run:  python vector_db/build_vector_db.py
"""
from pathlib import Path

from vector_tool import COLLECTION_NAME, get_client, get_embedding_function

DOCS_DIR = Path(__file__).parent.parent / "data" / "docs" / "docs"

CHUNK_SIZE = 500     # max characters per chunk
CHUNK_OVERLAP = 100  # characters repeated between consecutive chunks


# 1. Collect documents
def load_documents(docs_dir: Path) -> list[dict]:
    docs = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            docs.append({"source": path.name, "text": text})
    return docs


# 2. Split into chunks (paragraph-aware, with overlap)
def split_into_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""

    for para in paragraphs:
        # A paragraph that is too long on its own is cut into pieces
        pieces = [para[i:i + size] for i in range(0, len(para), size - overlap)] if len(para) > size else [para]
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > size:
                chunks.append(current)
                tail = current[-overlap:]
                tail = tail[tail.find(" ") + 1:]  # start the overlap at a whole word
                current = tail + "\n\n" + piece   # carry overlap forward
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


# 3. Embed and store
def build_vector_db() -> None:
    docs = load_documents(DOCS_DIR)
    if not docs:
        raise FileNotFoundError(f"No .txt documents found in {DOCS_DIR}")
    print(f"Loaded {len(docs)} documents from {DOCS_DIR}")

    ids, texts, metadatas = [], [], []
    for doc in docs:
        title = doc["text"].splitlines()[0].strip()  # first line of each file is its title
        for i, chunk in enumerate(split_into_chunks(doc["text"])):
            ids.append(f"{doc['source']}::chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"], "title": title, "chunk": i})
    print(f"Created {len(texts)} chunks")

    client = get_client()
    # Start fresh each time so re-running doesn't duplicate chunks
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(ids=ids, documents=texts, metadatas=metadatas)  # embeddings computed here
    print(f"Stored {collection.count()} chunks with embeddings in collection '{COLLECTION_NAME}'")


if __name__ == "__main__":
    build_vector_db()
