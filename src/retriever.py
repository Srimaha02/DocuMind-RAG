
import chromadb


DB_PATH = "chroma_db"
COLLECTION_NAME = "llm_knowledge_gemini"


def get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def store_chunks(chunks, embeddings):
    collection = get_collection()

    collection.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[chunk["metadata"] for chunk in chunks]
    )

    return collection


def search_chunks(query_embedding, top_k=3):
    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k
    )

    return results

