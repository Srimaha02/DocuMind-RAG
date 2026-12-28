import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def generate_answer(question, retrieved_chunks):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY missing in .env file")

    client = genai.Client(api_key=api_key)

    context_parts = []

    for i, (document, metadata) in enumerate(
        zip(
            retrieved_chunks["documents"][0],
            retrieved_chunks["metadatas"][0]
        ),
        start=1
    ):
        page_start = metadata["page_start"]
        page_end = metadata["page_end"]

        page_label = (
            str(page_start)
            if page_start == page_end
            else f"{page_start}-{page_end}"
        )

        context_parts.append(
            f"[Source {i}: {metadata['source']}, pages {page_label}]\n"
            f"{document}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a document-based question answering assistant.

Answer using ONLY the information in the provided context.
Do not use outside knowledge.
If the answer is unavailable, clearly say:
"The provided documents do not contain enough information to answer this question."

Cite the source filename and page number for your answer.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text