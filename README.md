# Production-Grade RAG Pipeline from Scratch (CONCPT Labs - Track A)

This repository contains a complete, production-grade, and **100% offline/local** Retrieval-Augmented Generation (RAG) pipeline implemented in Python. The project demonstrates how to build all core RAG components from scratch—including synthetic data generation, sentence-aware chunking, dense vector embeddings, an in-memory vector database, and context management—without relying on external cloud APIs (like OpenAI or Gemini).

---

## Project Overview
The pipeline programmatically generates a dataset of 500 rich product profiles, chunks them using an intelligent sentence-aware algorithm, embeds them locally using a pre-trained sentence-transformer model, and indexes them in a custom NumPy-based vector store. When a query is submitted, the system retrieves the most relevant chunks, deduplicates and ranks them, enforces context character limits, and compiles a structured final prompt. This prompt can be copied or streamed directly to any local, offline LLM (like LLaMA, Mistral, or Phi-3 running via Ollama/Llama.cpp) for private, zero-latency response generation.

---

## Pipeline Architecture

```text
  +------------------+
  |  500 Synthetic   |  <-- Programmatic Generator
  | Product Profiles |
  +--------+---------+
           |
           v
  +------------------+
  | Sentence-Aware   |  <-- Groups complete sentences without splitting
  |    Chunker       |
  +--------+---------+
           |
           v
  +------------------+      +--------------------------+
  |  Local Embedding |  <-- | sentence-transformers    | (all-MiniLM-L6-v2)
  |     Wrapper      |      | (with mathematical unit- |
  +--------+---------+      +  vector local fallback)  +
           |
           v
  +------------------+
  |   Custom NumPy   |  <-- Exact Cosine Similarity (Dot Product)
  |   Vector Store   |  <-- Deletion & Metadata Filtering
  +--------+---------+
           |
           v
  +------------------+
  | Context Manager  |  <-- Deduplication, Sorting, & Character Truncation
  +--------+---------+
           |
           v
  +------------------+
  | Compiled Prompt  |  --> Feed directly into any local offline LLM
  +------------------+
```

---

## Key Features
1.  **Synthetic Product Dataset**: Deterministic generation of 500 rich, diverse product entries across 5 categories with unique names, features, specifications, and descriptions.
2.  **Sentence-Aware Chunking**: Groups complete sentences into chunks not exceeding a target length, preserving semantic boundaries and maximizing embedding quality.
3.  **L2-Normalized Local Embeddings**: Encodes text chunks into dense vectors using `sentence-transformers`. The wrapper features batch processing, L2 normalization, and a robust local fallback that generates deterministic unit-vectors if offline.
4.  **NumPy-Based Vector Store**: Built from scratch using Python and NumPy, supporting:
    *   `add()`: Appends chunks and pre-computed embeddings, with strict validation for empty chunks and prevention of duplicate additions.
    *   `delete()`: Slices out all chunks for a document ID, with safe resets to prevent NumPy indexing errors when the last remaining document is deleted.
    *   `search()`: Performs exact cosine similarity search (using dot products of pre-normalized vectors) with support for metadata filtering (e.g., `category="Electronics"`) and invalid `top_k` safety (values <= 0 return `[]`).
5.  **Context Manager**: Cleans retrieved results by deduplicating texts, sorting by relevance, trimming text to fit within character limits, and formatting a structured prompt template.
6.  **Defensive Edge-Case Handling**: Includes robust verification cells for empty search queries, duplicate chunk additions, empty chunk additions, invalid search parameters, and index deletion resets.

---

## Technologies Used
*   **Python 3** (Core logic, type hints, docstrings)
*   **NumPy** (Vector store manipulations, distance computations, slicing)
*   **Pandas** (DataFrame structure, optional verification data views)
*   **Scikit-Learn** (Optional distance/metrics validation)
*   **Sentence-Transformers** (Local dense embedding generation)
*   **Jupyter Notebook** (Interactive execution, markdown documentation)

---

## Pipeline Flow
1.  **Ingestion**: 500 synthetic documents are formatted into unified text blocks.
2.  **Chunking**: Documents are split using **Sentence-Aware Chunking** into coherent segments.
3.  **Embedding**: Chunks are processed in batches by the `RAGEmbeddingWrapper` to generate 384-dimensional dense vectors.
4.  **Indexing**: Chunks and vectors are indexed in the `SimpleVectorStore`.
5.  **Querying**: A query is entered (with optional category filters). The query is embedded, and the vector store performs a cosine similarity search, filtering by metadata.
6.  **Compilation**: The `ContextManager` deduplicates, prioritizes, and limits the context before formatting the final prompt.

---

## How to Run

### 1. Clone the Repository and Navigate to the Folder
```bash
git clone <repository-url>
cd CONCPT_Track_A_RAG
```

### 2. Install Dependencies
Ensure you have Python 3.8+ installed. Install the required local libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

### 3. Start Jupyter Notebook
Launch the Jupyter server and open `rag_pipeline.ipynb`:
```bash
jupyter notebook
```
Double-click on `rag_pipeline.ipynb` and run all cells (Kernel -> Restart & Run All).

---

## Demonstration Results Summary

The pipeline is demonstrated across multiple query scenarios and formal tests in the notebook:
*   **Scenario 1 (Metadata Filtering)**: Querying for "high-capacity power bank" with `category="Electronics"` successfully retrieves only electronic charging profiles, filtering out household items.
*   **Scenario 2 (Conceptual Search)**: Querying for "ergonomic mesh office chair" without filters retrieves relevant office and seating components based on semantic similarity.
*   **Scenario 3 (Empty Query Safety)**: Submitting an empty query (`"   "`) triggers a warning and returns a clean, structured error prompt instead of crashing.
*   **Boundary Tests**: Verifies that adding empty chunks throws a `ValueError`, adding duplicate chunks is ignored, and deleting the last remaining document resets the NumPy array shapes without indexing errors.

---

## Design Question Answers Summary

### 1. Default Chunking Choice
**Sentence-Aware Chunking** is recommended as the default. Unlike Fixed-Size chunking, which blindly cuts words and sentences in half, Sentence-Aware chunking respects linguistic boundaries. This preserves the semantic structure of complete thoughts, generating higher-quality embeddings and more coherent contexts for LLM generation.

### 2. Scaling to 500,000 Documents
To scale from 500 to 500,000 documents, the main bottlenecks are RAM consumption and $O(N)$ linear search scan latency. The architecture should be adapted by:
*   Transitioning to a **Dedicated Vector Database** (e.g., Qdrant, Milvus, or pgvector).
*   Building an **Approximate Nearest Neighbor (ANN) Index** like **HNSW (Hierarchical Navigable Small World)**, reducing search time from $O(N)$ to $O(\log N)$ or $O(1)$.
*   Using distributed task queues (e.g., Celery/Ray) and GPU instances for batch embedding.
*   Implementing **Database-Level Pre-filtering** for metadata.

### 3. Hybrid Retrieval Limitations
Hybrid retrieval combines dense (semantic) and sparse (keyword) search. Its primary limitations are:
*   *Score Normalization*: Combining scores from different distributions (sparse BM25 $[0, \infty)$ vs. dense cosine $[0, 1]$) is difficult.
*   *Infrastructure Overhead*: Maintaining two separate indexes (Elasticsearch and a Vector DB) doubles operational complexity.
*   *Parameter Tuning*: Finding the optimal blending weight is highly dataset-dependent.
*   *Solution*: These are addressed using **Reciprocal Rank Fusion (RRF)**, which blends results based on rank rather than raw scores, or by applying a **Cross-Encoder re-ranker** on the top merged candidates.

### 4. Re-ranking Tradeoffs
Adding a **Cross-Encoder re-ranker** improves accuracy significantly by evaluating query-document token interactions together. However, it introduces a **high latency penalty** (50ms to 200ms per query), requires **GPU infrastructure** for acceptable production speeds, and its recall is capped by the first-stage retriever.

---

## AI Use Disclosure
This project was developed in a collaborative workflow between the human developer and AI assistants. **ChatGPT** assisted in the initial conceptual brainstorming and architectural outlines, while **Antigravity (IDE Agent)** generated the modular code, structured the notebook cells, and compiled verification scripts. The human developer independently reviewed and tested all edge cases—including empty queries, duplicate additions, and index deletion boundaries—guaranteeing code correctness and verification.
