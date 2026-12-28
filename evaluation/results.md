# Evaluation Results

## 1. Retrieval and Grounded Answer Test

**Question:**

According to the RAG paper, what is the BART-large generator's parameter count?

**Retrieved Results:**

| Rank | Source | Pages | Distance |
|---|---|---|---|
| 1 | rag_original_paper.pdf | 3 | 0.6006 |
| 2 | rag_original_paper.pdf | 6 | 0.6076 |
| 3 | rag_original_paper.pdf | 7 | 0.6127 |
| 4 | rag_original_paper.pdf | 6-7 | 0.6392 |
| 5 | rag_original_paper.pdf | 3-4 | 0.6673 |

**Relevant Retrieved Evidence:**

The fifth retrieved chunk contains the statement:

"BART-large, a pre-trained seq2seq transformer, with 400M parameters."

**Generated Answer:**

According to the RAG paper, BART-large has 400M parameters.

**Ground Truth:** 400 million parameters.

**Result:** PASS

The system retrieved the relevant document chunk and generated the correct answer with a source citation.

## 2. Evaluation Notes

- Corpus: 3 research papers, 38 pages.
- Chunk size: 500 tokens.
- Chunk overlap: 50 tokens.
- Embedding model: sentence-transformers/all-MiniLM-L6-v2.
- Vector database: ChromaDB.
- Generator: Gemini (configured through environment variables).
- Retrieved chunks: Top 3 for the final generation.

The retrieved chunk list displayed by the application contains five entries in this test output. The relevant evidence appeared in the fifth entry.

## 3. Plain LLM vs RAG Comparison

Pending: A separate comparison using the same document-specific question with and without retrieved document context.

## 4. Plain LLM vs RAG Comparison

**Question:**

According to the original RAG paper, what optimizer, learning rate, and batch size were used to fine-tune the BART generator?

**Ground Truth (Paper, Section 2.4):**
- Optimizer: Adam.
- Learning rate: Not specified in the paper section.
- Batch size: Not specified in the paper section.
- Fine-tuned components: Query encoder and BART generator.
- Fixed components: Document encoder and document index.

**Plain LLM (Google Gemini):**

Correctly identified Adam and stated that the learning rate and batch size were not specified.

**DocuMind-RAG:**

Returned the fallback response because the relevant training section was not present in the retrieved top 3 chunks.

**Result:** Retrieval failure. The plain LLM answered this question more completely than the current RAG pipeline.

**Observation:** Retrieval relevance is a key factor in RAG performance. Relevant information must be retrieved before the generator can produce a grounded answer.

