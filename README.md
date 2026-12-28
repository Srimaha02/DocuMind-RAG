# DocuMind-RAG

A Python-based Retrieval-Augmented Generation (RAG) application that answers questions using information retrieved from research papers.

## Features

- PDF document ingestion using pypdf
- Token-based chunking with overlap
- Semantic embeddings using Sentence Transformers
- Vector storage and retrieval using ChromaDB
- Grounded answer generation using Google Gemini
- Source document and page citations
- Fallback response when relevant information is unavailable

## Tech Stack

Python | Sentence Transformers | ChromaDB | Google Gemini | pypdf | tiktoken

## Document Corpus

Three research papers containing 38 pages:

1. Attention Is All You Need
2. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
3. Sentence-BERT

## RAG Architecture

PDF Documents → Text Extraction → Chunking → Embeddings → ChromaDB → Semantic Retrieval → Gemini → Grounded Answer

## Configuration

| Component | Configuration |
|---|---|
| Chunk size | 500 tokens |
| Chunk overlap | 50 tokens |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Retrieved chunks | Top 5 |
| LLM | Google Gemini |

## Setup and Execution

1. Clone the repository:

   git clone https://github.com/Srimaha02/DocuMind-RAG.git

2. Navigate to the project:

   cd DocuMind-RAG

3. Create and activate virtual environment:

   python -m venv venv
   .\venv\Scripts\Activate.ps1

4. Install dependencies:

   pip install -r requirements.txt

5. Create a `.env` file:

   GEMINI_API_KEY=your_api_key
   GEMINI_MODEL=your_supported_model

6. Run the application:

   python -m src.main

## Evaluation: With RAG vs Without RAG

### Example 1: Successful Grounded RAG Answer

**Question:**

According to the RAG paper, what is the BART-large generator's parameter count?

**With RAG (DocuMind-RAG):**

BART-large has 400M parameters.

**Retrieved source:**
- Document: rag_original_paper.pdf
- Pages: 3–4

**Result:** The system retrieved relevant document content and generated the correct answer with a source citation.

### Example 2: Plain LLM vs RAG

**Question:**

According to the Sentence-BERT paper, how many sentence pairs are in the SNLI and MultiNLI datasets?

**Without RAG (Plain Gemini):**
- SNLI: 570,000 sentence pairs
- MultiNLI: 430,000 sentence pairs

**With RAG (DocuMind-RAG):**
- The relevant chunk was not retrieved within the top 5 results.
- The system returned its fallback response.

**Observation:** The information existed in the vector database, but retrieval did not rank the relevant chunk highly enough. This demonstrates that RAG answer quality depends on retrieval relevance.

**Note:** This test did not show RAG outperforming the plain LLM. The BART example demonstrates a successful grounded answer with source citation.

See [evaluation/results.md](evaluation/results.md) for additional evaluation details.

## Limitations and Future Improvements

- Improve retrieval accuracy.
- Explore hybrid search and reranking.
- Evaluate retrieval quality with more questions.

## AI Usage Declaration

I used an AI tool, but I can confidently explain and defend this code in an interview.
