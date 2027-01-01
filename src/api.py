
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.embeddings import MODEL_NAME
from src.ingest import load_documents
from src.chunking import chunk_documents
from src.retriever import get_collection, store_chunks
from src.hybrid_retriever import hybrid_search
from src.generator import generate_answer


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

embedding_model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedding_model

    try:
        logger.info("Loading embedding model...")
        embedding_model = SentenceTransformer(MODEL_NAME)
        logger.info("Embedding model loaded successfully!")

        collection = get_collection()

        if collection.count() == 0:
            logger.info("Vector database is empty. Starting ingestion...")

            documents = load_documents()

            if not documents:
                raise RuntimeError("No PDF documents found in data/raw.")

            chunks = chunk_documents(documents)

            if not chunks:
                raise RuntimeError("No document chunks were created.")

            logger.info("Loaded %d pages.", len(documents))
            logger.info("Created %d chunks.", len(chunks))

            texts = [chunk["text"] for chunk in chunks]

            embeddings = embedding_model.encode(
                texts,
                show_progress_bar=True,
                convert_to_numpy=True
            )

            store_chunks(chunks, embeddings)

            logger.info(
                "Successfully indexed %d chunks.",
                collection.count()
            )

        else:
            logger.info(
                "Existing database found with %d chunks.",
                collection.count()
            )

        yield

    except Exception:
        logger.exception("Application startup failed.")
        raise

    finally:
        embedding_model = None
        logger.info("Embedding model unloaded.")


app = FastAPI(
    title="DocuMind RAG API",
    description="Document-grounded question answering over research papers",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/")
def home():
    return {
        "message": "DocuMind RAG API is running",
        "status": "healthy"
    }


@app.get("/health")
def health():
    collection = get_collection()

    return {
        "status": "healthy" if embedding_model is not None else "starting",
        "embedding_model_loaded": embedding_model is not None,
        "stored_chunks": collection.count()
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    if embedding_model is None:
        raise HTTPException(
            status_code=503,
            detail="The application is still starting. Please try again."
        )

    question = request.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=400,
            detail="Please enter a meaningful question."
        )

    try:
        query_embedding = embedding_model.encode(
            question,
            convert_to_numpy=True
        )

        retrieved_chunks = hybrid_search(
            query_embedding,
            question,
            top_k=5
        )

        documents = retrieved_chunks["documents"][0]
        metadatas = retrieved_chunks["metadatas"][0]
        distances = retrieved_chunks["distances"][0]

        if not documents:
            raise HTTPException(
                status_code=404,
                detail="No relevant document chunks were found."
            )

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        sources = []

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):
            sources.append({
                "filename": metadata["source"],
                "page_start": metadata["page_start"],
                "page_end": metadata["page_end"],
                "distance": round(distance, 4),
                "content": document[:800]
            })

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Error while processing question.")

        raise HTTPException(
            status_code=500,
            detail="Something went wrong while processing your question."
        )
