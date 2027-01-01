import re
import math
from collections import Counter

from src.retriever import get_collection


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "how", "many", "does", "do", "of",
    "in", "on", "for", "to", "and", "or", "have",
    "has", "with", "by", "from", "this", "that"
}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOPWORDS]


def hybrid_search(query_embedding, question, top_k=5):
    collection = get_collection()

    semantic_results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(20, collection.count())
    )

    all_chunks = collection.get(
        include=["documents", "metadatas"]
    )

    documents = all_chunks["documents"]
    metadatas = all_chunks["metadatas"]
    ids = all_chunks["ids"]

    query_terms = set(tokenize(question))

    if not query_terms:
        return semantic_results

    document_frequency = Counter()

    for document in documents:
        document_frequency.update(set(tokenize(document)))

    total_documents = len(documents)
    lexical_scores = {}

    for chunk_id, document in zip(ids, documents):
        document_terms = set(tokenize(document))
        matched_terms = query_terms & document_terms

        score = sum(
            math.log(1 + total_documents / (1 + document_frequency[term]))
            for term in matched_terms
        )

        lexical_scores[chunk_id] = score

    lexical_ranked = sorted(
        lexical_scores,
        key=lambda chunk_id: lexical_scores[chunk_id],
        reverse=True
    )

    semantic_ids = semantic_results["ids"][0]
    semantic_distances = semantic_results["distances"][0]

    semantic_rank = {
        chunk_id: rank
        for rank, chunk_id in enumerate(semantic_ids, start=1)
    }

    semantic_distance = dict(zip(semantic_ids, semantic_distances))

    lexical_rank = {
        chunk_id: rank
        for rank, chunk_id in enumerate(lexical_ranked, start=1)
    }

    candidates = set(semantic_ids)

    candidates.update(
        chunk_id for chunk_id in lexical_ranked
        if lexical_scores[chunk_id] > 0
    )

    rrf_scores = {}

    for chunk_id in candidates:
        score = 0

        if chunk_id in semantic_rank:
            score += 1 / (60 + semantic_rank[chunk_id])

        if lexical_scores[chunk_id] > 0:
            score += 1 / (60 + lexical_rank[chunk_id])

        rrf_scores[chunk_id] = score

    ranked_ids = sorted(
        candidates,
        key=lambda chunk_id: rrf_scores[chunk_id],
        reverse=True
    )[:top_k]

    chunk_lookup = {
        chunk_id: (document, metadata)
        for chunk_id, document, metadata
        in zip(ids, documents, metadatas)
    }

    return {
        "ids": [ranked_ids],
        "documents": [[chunk_lookup[i][0] for i in ranked_ids]],
        "metadatas": [[chunk_lookup[i][1] for i in ranked_ids]],
        "distances": [[semantic_distance.get(i, 1.0) for i in ranked_ids]]
    }
