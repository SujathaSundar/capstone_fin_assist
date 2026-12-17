# PDF chunking and vector index

This pipeline extracts the project's synthetic PDF documents, creates provenance-aware chunks, embeds each chunk with Sentence Transformers, and stores the vectors in a persistent local ChromaDB collection.

## Install

From the repository root, install the RAG dependencies in your active Python environment:

    pip install -r Source_Code/rag/requirements.txt

## Build or rebuild the index

Run from the repository root (or another working directory):

    python Source_Code/rag/build_vector_store.py

The command regenerates `chunks.jsonl` at the repository root, validates that every discovered PDF produced chunks, embeds the chunk text with `sentence-transformers/all-MiniLM-L6-v2`, and rebuilds the `financial_documents` collection. The first run downloads the embedding model if it is not cached. The persistent Chroma database is written to `Source_Code/rag/vector_store/` and is ignored by Git.

The index contains PDFs in `Dataset/Synthetic_Documents/` (annual reports, balance sheets, quarterly results, and earnings calls). Chunk metadata includes the relative source path, company, document period, section, content type, page numbers, and transcript speakers when available. It does not index the ground-truth QA files, which would leak evaluation answers.

## Search the saved index

After building, run:

    python Source_Code/rag/build_vector_store.py --query "What drove the FY2024 gross margin improvement?"

Use `--top-k 8` to change the number of retrieved chunks. The search output includes source paths and page numbers for citations. You can also set `--device cuda` on a machine with a supported NVIDIA GPU; CPU is the default.

## Chunking notes

Chunks retain section context and are targeted at 60–400 tokens for narrative text. Tables remain self-contained to preserve row labels and values, so some large tables may exceed that target. CSV financial data and ground-truth files are not embedded; use the structured CSVs for exact numerical lookups and calculations rather than relying on semantic similarity alone.
