# DocuMind-RAG

A Python-based Retrieval-Augmented Generation (RAG) application that answers questions using information retrieved from research papers.

## Features
- PDF document ingestion using pypdf
- Token-based chunking with overlap
- Semantic embeddings using Sentence Transformers
- Vector storage and retrieval using ChromaDB
- Grounded answer generation using Google Gemini
- Source and page-range citations

## Tech Stack
Python | Sentence Transformers | ChromaDB | Gemini | pypdf | tiktoken

## Document Corpus
Three research papers containing 38 pages:
1. Attention Is All You Need
2. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
3. Sentence-BERT

## RAG Pipeline
PDFs → Text Extraction → Chunking → Embeddings → ChromaDB → Retrieval → Gemini → Grounded Answer

## Configuration
- Chunk size: 500 tokens
- Chunk overlap: 50 tokens
- Embedding model: all-MiniLM-L6-v2
- Retrieval: Top 3 chunks

## Setup

1. Clone the repository:
   git clone https://github.com/Srimaha02/DocuMind-RAG.git

2. Navigate to the project:
   cd DocuMind-RAG

3. Create and activate a virtual environment:
   python -m venv venv
   .\venv\Scripts\Activate.ps1

4. Install dependencies:
   pip install -r requirements.txt

5. Create a .env file with:
   GEMINI_API_KEY=your_api_key
   GEMINI_MODEL=your_supported_model

6. Run the application:
   python -m src.main

## Sample Evaluation

Question: According to the RAG paper, what is the BART-large generator's parameter count?

Answer: BART-large has 400M parameters.

Source: rag_original_paper.pdf, pages 3-4.

Result: Correct answer generated with source citation.

See evaluation/results.md for evaluation details.

## AI Usage Declaration

I used an AI tool, but I can confidently explain and defend this code in an interview.
