from src.retriever import search_chunks
from src.generator import generate_answer
from src.embeddings import generate_query_embedding


def main():
    print("\n=== DocuMind RAG ===")

    question = input("\nAsk a question about your documents: ")

    if not question.strip():
        print("Please enter a question.")
        return

    print("\nGenerating Gemini query embedding...")

    query_embedding = generate_query_embedding(question)

    print("Retrieving relevant document chunks...")

    retrieved_chunks = search_chunks(query_embedding, top_k=5)

    print("\n--- RETRIEVED CHUNKS ---")

    for i, (document, metadata, distance) in enumerate(
        zip(
            retrieved_chunks["documents"][0],
            retrieved_chunks["metadatas"][0],
            retrieved_chunks["distances"][0]
        ),
        start=1
    ):
        print(f"\nChunk {i}")
        print(f"Source: {metadata['source']}")
        print(f"Pages: {metadata['page_start']}-{metadata['page_end']}")
        print(f"Distance: {distance:.4f}")
        print(f"Text: {document[:500]}")

    print("\nGenerating answer using Gemini...\n")

    answer = generate_answer(question, retrieved_chunks)

    print("=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()
