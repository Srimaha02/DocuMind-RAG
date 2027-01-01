
import os
import time
import numpy as np
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types


MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
BATCH_SIZE = 16


def get_embedding_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing.")

    return genai.Client(api_key=api_key)


def normalize_embeddings(embeddings):
    embeddings = np.asarray(embeddings, dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    return embeddings / np.maximum(norms, 1e-12)


def generate_embeddings(chunks):
    if not chunks:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)

    client = get_embedding_client()
    texts = [chunk["text"] for chunk in chunks]

    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        result = client.models.embed_content(
            model=MODEL_NAME,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        batch_embeddings = [
            item.values for item in result.embeddings
        ]

        all_embeddings.extend(batch_embeddings)

        if start + BATCH_SIZE < len(texts):
            print('Waiting 20 seconds to respect Gemini API rate limits...')
            time.sleep(20)

    return normalize_embeddings(all_embeddings)


def generate_query_embedding(question):
    client = get_embedding_client()

    result = client.models.embed_content(
        model=MODEL_NAME,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIMENSION
        )
    )

    embedding = np.asarray(
        result.embeddings[0].values,
        dtype=np.float32
    ).reshape(1, -1)

    return normalize_embeddings(embedding)[0]


