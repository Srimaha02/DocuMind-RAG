# DocuMind-RAG – Evaluation Results

## 1. Document Ingestion

- Documents: 3 research papers
- Total pages: 38
- Total chunks: 84
- Chunk size: 500 tokens
- Chunk overlap: 50 tokens
- Embedding model: all-MiniLM-L6-v2
- Vector database: ChromaDB

## 2. Retrieval Evaluation

Tested semantic retrieval using questions from the ingested research papers.

**Successful retrieval:**
- Query: How does self-attention work in transformers?
- Retrieved relevant content from Attention Is All You Need.

**Retrieval limitation:**
- A question about SNLI and MultiNLI dataset sizes did not retrieve the exact relevant chunk within the top 5 results.
- The relevant information existed in the database, but semantic retrieval ranked other chunks higher.

## 3. Grounded Answer Generation

**Question:** According to the RAG paper, what is the BART-large generator's parameter count?

**Generated Answer:** BART-large has 400M parameters.

**Source:** rag_original_paper.pdf, pages 3-4.

**Result:** Correct answer generated with source citation.

## 4. Plain LLM vs RAG Comparison

Tested document-specific questions using plain Gemini and DocuMind-RAG.

**Question:** According to the original RAG paper, what optimizer, learning rate, and batch size were used to fine-tune the BART generator?

- Plain Gemini correctly identified Adam and stated that the learning rate and batch size were not specified.
- DocuMind-RAG returned its fallback response because the relevant passage was not retrieved.

**Result:** Retrieval failure. Plain Gemini answered this question more completely.

Another test using the Sentence-BERT paper showed that plain Gemini correctly identified the SNLI and MultiNLI dataset sizes, while DocuMind-RAG failed to retrieve the exact passage.

## 5. Conclusion

DocuMind-RAG successfully demonstrates document ingestion, token-based chunking, semantic embeddings, vector storage, retrieval, and grounded answer generation with source citations.

The evaluation also revealed that retrieval relevance directly affects answer quality. Although the system generated correct grounded answers for some questions, it did not consistently retrieve the most relevant chunks.

**Overall:** The core RAG pipeline is implemented and tested. Retrieval accuracy remains an area for improvement.
