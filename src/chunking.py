import tiktoken


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

tokenizer = tiktoken.get_encoding("cl100k_base")


def chunk_documents(documents):
    chunks = []
    documents_by_source = {}

    for document in documents:
        source = document["metadata"]["source"]
        documents_by_source.setdefault(source, []).append(document)

    for source, pages in documents_by_source.items():
        pages.sort(key=lambda item: item["metadata"]["page"])

        tokens = []
        token_pages = []

        for page in pages:
            page_tokens = tokenizer.encode(page["text"])
            tokens.extend(page_tokens)
            token_pages.extend(
                [page["metadata"]["page"]] * len(page_tokens)
            )

        start = 0

        while start < len(tokens):
            end = min(start + CHUNK_SIZE, len(tokens))

            chunk_tokens = tokens[start:end]
            chunk_text = tokenizer.decode(chunk_tokens)

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": source,
                    "chunk_id": len(chunks),
                    "page_start": token_pages[start],
                    "page_end": token_pages[end - 1],
                    "token_count": len(chunk_tokens)
                }
            })

            if end == len(tokens):
                break

            start = end - CHUNK_OVERLAP

    return chunks